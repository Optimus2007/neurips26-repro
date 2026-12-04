"""End-to-end reproduction of WAV Fig. 4 (middle), MiniGrid acquisition strategies (arXiv 2604.01985).

  pip install -r requirements.txt
  python run_all.py                 # local, sequential: 6 strategies x 5 seeds, ~3 h on one CPU core
  python run_all.py --modal         # same jobs as parallel Modal CPU containers (~10 min wall, ~$0.20)

Steps: clone the authors' code at the pinned commit (checkpoints and data are inside it) -> run every (strategy, seed)
with wav_worker.py (authors' worker + selection trace) -> analyze.py (both analyses + the pre-declared verdict rule).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_URL, CODE_COMMIT = "https://github.com/world-action-verifier/wav_minigrid.git", "3c8c16ba14a4afbbdfb44fb8f9908b12973e9fa3"
STRATS = ["Random", "Hard-Oracle", "Uncertainty", "Progress", "RLIR", "WAV"]


def sh(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="52,53,54,55,56")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--modal", action="store_true")
    args = ap.parse_args()
    repo = HERE / "third_party" / "wav_minigrid"
    if not repo.exists():
        sh("git", "clone", CODE_URL, repo)
        sh("git", "-C", repo, "checkout", CODE_COMMIT)
    if args.modal:
        sh("modal", "run", HERE / "modal_app.py", "--seeds", args.seeds, "--rounds", args.rounds, "--exp", "main")
    else:
        for seed in args.seeds.split(","):
            for s in STRATS:
                out = HERE / "logs" / "main" / "runs" / f"{s}_seed{seed}"
                if (out / "timing.json").exists():
                    continue
                sh(sys.executable, HERE / "wav_worker.py", "--repo", repo, "--strategy", s, "--seed", seed,
                   "--rounds", args.rounds, "--out", out)
    sh(sys.executable, HERE / "analyze.py", "--seeds", args.seeds)


if __name__ == "__main__":
    main()
