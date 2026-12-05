"""Replay every completed run's evaluation curve into a local Trackio project (stored in logs/trackio/, committed with the logs).

  pip install trackio==0.46.0 && python log_trackio.py
  TRACKIO_DIR=logs/trackio trackio show --project neurips26-repro-2603.29501     # browse locally
The runs were not logged live (they ran in Modal containers); the values are exactly those in each run's eval.csv.
"""
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["TRACKIO_DIR"] = str(HERE / "logs" / "trackio")
import trackio  # noqa: E402  (reads TRACKIO_DIR at import)

PROJECT = "neurips26-repro-2603.29501"
EXPS = ["main", "xchk_sb3loop", "diag_randsub"]


def main():
    n = 0
    for exp in EXPS:
        for d in sorted((HERE / "logs" / exp / "runs").glob("*_s[0-9]")):
            if not (d / "done.json").exists():
                continue
            cfg = json.loads((d / "config.json").read_text())
            run = trackio.init(project=PROJECT, name=f"{exp}/{d.name}", group=f"{exp}/{cfg['game']}_{cfg['arm']}",
                               config={**cfg, "experiment": exp}, auto_log_cpu=False, auto_log_gpu=False)
            for r in csv.DictReader(open(d / "eval.csv")):
                trackio.log({"eval_mean_return": float(r["eval_mean_return"])}, step=int(r["step"]))
            trackio.finish()
            n += 1
    summary = json.loads((HERE / "results" / "summary.json").read_text())
    trackio.init(project=PROJECT, name="summary/table6_nauc", config={"source": "results/summary.json"}, auto_log_cpu=False, auto_log_gpu=False)
    trackio.log({f"nauc_mean/{a}": v for a, v in summary["nauc_4game_mean"].items()})
    trackio.finish()
    print(f"logged {n} runs + 1 summary to {os.environ['TRACKIO_DIR']} (project {PROJECT})")


if __name__ == "__main__":
    main()
