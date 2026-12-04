"""Modal app for the WAV MiniGrid acquisition experiment (arXiv 2604.01985), CPU containers.

  modal run modal_app.py --seeds 52,53                    # all 6 strategies x given seeds, 5 rounds, one container each
  modal run modal_app.py --seeds 52 --strategies Random --rounds 1

Each container runs wav_worker.py (authors' worker path + selection trace). Outputs land in the Volume
`wav-2604-01985` under /vol/<exp>/runs/<Strategy>_seed<seed>/ and are copied back to logs/main/runs/.
"""
import json
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = modal.Volume.from_name("wav-2604-01985", create_if_missing=True)
STRATEGIES = ["Random", "Hard-Oracle", "Uncertainty", "Progress", "RLIR", "WAV"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.2.6", "torch==2.14.1", "tqdm==4.70.1", "scipy==1.15.3",
                 extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0"})
    .add_local_dir(str(HERE / "third_party" / "wav_minigrid"), "/root/proj/third_party/wav_minigrid",
                   ignore=lambda p: p.name.startswith("._") or ".git" in p.parts or "__pycache__" in p.parts
                   or "outputs" in p.parts or p.suffix in {".gif", ".png"})
    .add_local_file(str(HERE / "wav_worker.py"), "/root/proj/wav_worker.py")
)
app = modal.App("neurips26-wav-2604.01985", image=image)


@app.function(volumes={"/vol": VOL}, cpu=1.0, memory=2048, timeout=2 * 3600)
def run_one(strategy: str, seed: int, rounds: int, exp: str):
    import os
    out = Path(f"/vol/{exp}/runs/{strategy}_seed{seed}")
    t0 = time.time()
    p = subprocess.run(["python", "/root/proj/wav_worker.py", "--repo", "/root/proj/third_party/wav_minigrid",
                        "--strategy", strategy, "--seed", str(seed), "--rounds", str(rounds), "--out", str(out)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "worker.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    VOL.commit()
    files = {f.name: f.read_text() for f in out.iterdir() if f.is_file()}
    return {"strategy": strategy, "seed": seed, "returncode": p.returncode, "seconds": time.time() - t0,
            "modal_task_id": os.environ.get("MODAL_TASK_ID"), "files": files}


@app.local_entrypoint()
def main(seeds: str = "52,53", strategies: str = ",".join(STRATEGIES), rounds: int = 5, exp: str = "main"):
    seed_list = [int(s) for s in seeds.split(",")]
    strat_list = strategies.split(",")
    jobs = [(m, s, rounds, exp) for s in seed_list for m in strat_list]
    local_root = HERE / "logs" / exp
    print(f"Launching {len(jobs)} CPU containers: {strat_list} x seeds {seed_list}, {rounds} rounds", flush=True)
    total_s = 0.0
    for res in run_one.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print("EXCEPTION:", repr(res), flush=True)
            continue
        d = local_root / "runs" / f"{res['strategy']}_seed{res['seed']}"
        d.mkdir(parents=True, exist_ok=True)
        for name, text in res["files"].items():
            (d / name).write_text(text)
        meta = {k: v for k, v in res.items() if k != "files"}
        (d / "modal_meta.json").write_text(json.dumps(meta, indent=1))
        total_s += res["seconds"]
        print(f"{res['strategy']}_seed{res['seed']}: rc={res['returncode']} {res['seconds']/60:.1f} min "
              f"task={res['modal_task_id']}", flush=True)
    print(f"TOTAL container-minutes: {total_s/60:.1f}", flush=True)
