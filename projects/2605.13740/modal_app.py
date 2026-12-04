"""Modal app for Pinductor vs POMDP Coder (arXiv 2605.13740), one CPU container per (env, condition, seed) atom.

  source ~/.neurips26.env   # provides OPENROUTER_API_KEY (never written to disk or logs)
  modal run modal_app.py --seeds 0                 # dry run: 4 atoms
  modal run modal_app.py --seeds 1,2,3,4,5,6,7,8,9

Each container runs the authors' runner unchanged:
  python scripts/paper/paper_runner.py run E1 --envs <env> --conditions <cond> --seeds <seed>
and returns result.json + stdout/stderr logs, copied to logs/main/runs/<env>__<cond>__s<seed>/ (also kept in Volume `pinductor-2605-13740`).
"""
import os
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE / "third_party" / "pinductor"
VOL = modal.Volume.from_name("pinductor-2605-13740", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .add_local_dir(str(REPO), "/root/pinductor", copy=True,
                   ignore=lambda p: p.name.startswith("._") or ".git" in p.parts or "outputs" in p.parts
                   or "__pycache__" in p.parts or p.parts[:1] == ("baselines",))
    .run_commands("cd /root/pinductor && pip install -e .")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"})
)
app = modal.App("neurips26-pinductor-2605.13740", image=image)
_secret = modal.Secret.from_dict({"OPEN_ROUTER_KEY": os.environ.get("OPENROUTER_API_KEY", "")})


@app.function(volumes={"/vol": VOL}, secrets=[_secret], cpu=1.0, memory=1536, timeout=4 * 3600)
def run_atom(env: str, cond: str, seed: int, exp: str):
    import shutil
    assert os.environ.get("OPEN_ROUTER_KEY"), "OPEN_ROUTER_KEY missing"
    t0 = time.time()
    p = subprocess.run(["python", "scripts/paper/paper_runner.py", "run", "E1", "--envs", env, "--conditions", cond,
                        "--seeds", str(seed)], cwd="/root/pinductor", capture_output=True, text=True)
    files = {"runner_stdout.log": p.stdout, "runner_stderr.log": p.stderr}
    runs = list(Path("/root/pinductor/outputs/paper_runs/runs").glob(f"E1__{env}__{cond}__s{seed}__*"))
    dst = Path(f"/vol/{exp}/{env}__{cond}__s{seed}")
    dst.mkdir(parents=True, exist_ok=True)
    for r in runs:
        for f in r.rglob("*"):
            if f.is_file() and f.stat().st_size < 20_000_000:
                rel = f.relative_to(r)
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / rel)
                if f.suffix in {".json", ".log", ".txt", ".yaml", ".csv"}:
                    try:
                        files[str(rel)] = f.read_text()
                    except UnicodeDecodeError:
                        pass
    for name, text in [("runner_stdout.log", p.stdout), ("runner_stderr.log", p.stderr)]:
        (dst / name).write_text(text)
    VOL.commit()
    return {"env": env, "cond": cond, "seed": seed, "returncode": p.returncode, "seconds": time.time() - t0,
            "modal_task_id": os.environ.get("MODAL_TASK_ID"), "files": files}


@app.local_entrypoint()
def main(envs: str = "four_rooms,unlock", conds: str = "ours,curtis_their", seeds: str = "0", exp: str = "main"):
    import json
    assert os.environ.get("OPENROUTER_API_KEY"), "source ~/.neurips26.env first"
    jobs = [(e, c, int(s), exp) for s in seeds.split(",") for e in envs.split(",") for c in conds.split(",")]
    print(f"Launching {len(jobs)} atoms", flush=True)
    tot = 0.0
    for res in run_atom.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print("EXCEPTION:", repr(res), flush=True)
            continue
        d = HERE / "logs" / exp / "runs" / f"{res['env']}__{res['cond']}__s{res['seed']}"
        d.mkdir(parents=True, exist_ok=True)
        for name, text in res["files"].items():
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            (d / name).write_text(text)
        (d / "modal_meta.json").write_text(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
        tot += res["seconds"]
        r = json.loads(res["files"].get("result.json", "{}") or "{}")
        print(f"{res['env']}__{res['cond']}__s{res['seed']}: rc={res['returncode']} {res['seconds']/60:.1f} min "
              f"avg_reward={r.get('avg_reward')} calls={r.get('llm_calls')} tok={r.get('prompt_tokens')}+{r.get('completion_tokens')}",
              flush=True)
    print(f"TOTAL container-minutes: {tot/60:.1f}", flush=True)
