"""Modal app for TA-DQN on MinAtar (arXiv 2603.29501): one 1-core CPU container per (game, arm, seed).

  modal run modal_app.py --games asterix --arms dqn,dqn2m,tadqn --seeds 0 --steps 100000 --exp dryrun
  modal run modal_app.py --exp main      # 4 games x 3 arms x 5 seeds x 2M steps
Results land in the Volume `tadqn-2603-29501` (/vol/<exp>/<game>_<arm>_s<seed>/) and are copied to logs/<exp>/runs/.
"""
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = modal.Volume.from_name("tadqn-2603-29501", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("minatar==1.0.15", "numpy==2.4.6", "torch==2.15.0", extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_file(str(HERE / "ta_dqn.py"), "/root/ta_dqn.py")
)
app = modal.App("neurips26-tadqn-2603.29501", image=image)


@app.function(volumes={"/vol": VOL}, cpu=1.0, memory=1024, timeout=4 * 3600, retries=0)
def run_one(game: str, arm: str, seed: int, steps: int, exp: str, extra: str = ""):
    import os
    out = Path(f"/vol/{exp}/{game}_{arm}_s{seed}")
    t0 = time.time()
    p = subprocess.run(["python", "/root/ta_dqn.py", "--game", game, "--arm", arm, "--seed", str(seed),
                        "--steps", str(steps), "--out", str(out)] + extra.split(), capture_output=True, text=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stdout.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    VOL.commit()
    files = {f.name: f.read_text() for f in out.iterdir() if f.is_file()}
    return {"game": game, "arm": arm, "seed": seed, "returncode": p.returncode, "seconds": time.time() - t0,
            "modal_task_id": os.environ.get("MODAL_TASK_ID"), "files": files}


@app.local_entrypoint()
def main(games: str = "asterix,breakout,freeway,space_invaders", arms: str = "dqn,dqn2m,tadqn",
         seeds: str = "0,1,2,3,4", steps: int = 2_000_000, exp: str = "main", jobs: str = "", extra: str = ""):
    import json
    if jobs:  # explicit list, e.g. "asterix:dqn2m:2,breakout:tadqn:4" (used to rerun interrupted runs)
        jobs = [(j.split(":")[0], j.split(":")[1], int(j.split(":")[2]), steps, exp, extra) for j in jobs.split(",")]
    else:
        jobs = [(g, a, int(s), steps, exp, extra) for g in games.split(",") for a in arms.split(",") for s in seeds.split(",")]
    print(f"Launching {len(jobs)} CPU containers, {steps} steps each", flush=True)
    tot = 0.0
    for res in run_one.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print("EXCEPTION:", repr(res), flush=True)
            continue
        d = HERE / "logs" / exp / "runs" / f"{res['game']}_{res['arm']}_s{res['seed']}"
        d.mkdir(parents=True, exist_ok=True)
        for name, text in res["files"].items():
            (d / name).write_text(text)
        (d / "modal_meta.json").write_text(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
        tot += res["seconds"]
        print(f"{res['game']}_{res['arm']}_s{res['seed']}: rc={res['returncode']} {res['seconds']/60:.1f} min", flush=True)
    print(f"TOTAL container-minutes: {tot/60:.1f}", flush=True)
