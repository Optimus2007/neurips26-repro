"""End-to-end reproduction of TA-DQN Table 6 (top block) on MinAtar (arXiv 2603.29501), plus the two labeled checks.

  pip install -r requirements.txt && modal setup          # Python 3.11
  python run_all.py --quick                # smoke test on Modal: Asterix, 3 arms x 1 seed x 100k steps (~10 min, a few cents)
  python run_all.py --modal                # main experiment: 3 arms x 4 games x 5 seeds x 2M steps (~3 h wall, ~$8-9)
  python run_all.py --modal --checks       # + loop cross-check (15 runs) and random-subset control (5 runs) on Asterix (~$1.5)
  python run_all.py --analyze-only         # recompute every table, figure and verdict from the committed logs (seconds)
  python run_all.py --workers 4            # main experiment locally instead of Modal (slow on CPU)

Steps: random-policy baseline (R_min) -> runs (ta_dqn.py) -> analyze.py (nAUC + pre-declared verdict rule)
       -> analyze_checks.py (cross-check + random-subset control, readings pre-declared in PLAN.md).
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMES = ["asterix", "breakout", "freeway", "space_invaders"]
ARMS = ["dqn", "dqn2m", "tadqn"]
SB3_LOOP = "--train-freq 4 --loss huber --max-grad-norm 10"


def sh(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def modal_run(**kw):
    args = ["modal", "run", HERE / "modal_app.py"]
    for k, v in kw.items():
        args += [f"--{k}", v]
    sh(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", action="store_true")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()

    if args.quick:
        modal_run(games="asterix", arms="dqn,dqn2m,tadqn", seeds="0", steps="100000", exp="quick")
        print("quick run done: curves in logs/quick/runs/")
        return
    if not args.analyze_only:
        if not (HERE / "results" / "random_baseline.json").exists():
            sh(sys.executable, HERE / "random_baseline.py")
        if args.modal:
            modal_run(seeds=args.seeds, steps=str(args.steps), exp="main")
            if args.checks:
                modal_run(games="asterix", arms="dqn,dqn2m,tadqn", seeds=args.seeds, exp="xchk_sb3loop", extra=SB3_LOOP)
                modal_run(games="asterix", arms="randsub", seeds=args.seeds, exp="diag_randsub")
        else:
            jobs = [(g, a, s, "main", "") for g in GAMES for a in ARMS for s in args.seeds.split(",")]
            if args.checks:
                jobs += [("asterix", a, s, "xchk_sb3loop", SB3_LOOP) for a in ARMS for s in args.seeds.split(",")]
                jobs += [("asterix", "randsub", s, "diag_randsub", "") for s in args.seeds.split(",")]

            def one(job):
                g, a, s, exp, extra = job
                out = HERE / "logs" / exp / "runs" / f"{g}_{a}_s{s}"
                if (out / "done.json").exists():
                    return
                sh(sys.executable, HERE / "ta_dqn.py", "--game", g, "--arm", a, "--seed", s, "--steps", args.steps,
                   "--out", out, *extra.split())

            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(one, jobs))
    sh(sys.executable, HERE / "analyze.py", "--exp", "main", "--seeds", args.seeds)
    sh(sys.executable, HERE / "analyze_checks.py")


if __name__ == "__main__":
    main()
