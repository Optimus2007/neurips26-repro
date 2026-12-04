"""End-to-end reproduction of TA-DQN Table 6 (top block) on MinAtar (arXiv 2603.29501).

  pip install -r requirements.txt
  python run_all.py --modal         # 60 runs as parallel Modal CPU containers (~2.5 h wall, ~$7)
  python run_all.py --workers 4     # local: 60 runs x ~0.5-1 h each on one core

Steps: random-policy baseline (R_min) -> 3 arms x 4 games x 5 seeds x 2M steps (ta_dqn.py) -> analyze.py (nAUC + verdict rule).
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMES = ["asterix", "breakout", "freeway", "space_invaders"]
ARMS = ["dqn", "dqn2m", "tadqn"]


def sh(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    if not (HERE / "results" / "random_baseline.json").exists():
        sh(sys.executable, HERE / "random_baseline.py")
    if args.modal:
        sh("modal", "run", HERE / "modal_app.py", "--seeds", args.seeds, "--steps", args.steps, "--exp", "main")
    else:
        jobs = [(g, a, s) for g in GAMES for a in ARMS for s in args.seeds.split(",")]

        def one(job):
            g, a, s = job
            out = HERE / "logs" / "main" / "runs" / f"{g}_{a}_s{s}"
            if (out / "done.json").exists():
                return
            sh(sys.executable, HERE / "ta_dqn.py", "--game", g, "--arm", a, "--seed", s, "--steps", args.steps, "--out", out)

        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(one, jobs))
    sh(sys.executable, HERE / "analyze.py", "--exp", "main", "--seeds", args.seeds)


if __name__ == "__main__":
    main()
