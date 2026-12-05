"""Replay every run's per-round held-out loss into a local Trackio project (logs/trackio/, committed with the logs).
  pip install trackio==0.46.0 && python log_trackio.py
Values are exactly those in each run's active_learning_results.csv (runs executed in Modal containers, not logged live)."""
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["TRACKIO_DIR"] = str(HERE / "logs" / "trackio")
import trackio  # noqa: E402

n = 0
for d in sorted(p for p in (HERE / "logs" / "main" / "runs").glob("*_seed*") if p.is_dir() and not p.name.startswith("._")):
    strat, seed = d.name.rsplit("_seed", 1)
    trackio.init(project="neurips26-repro-2604.01985", name=d.name, group=strat, config={"strategy": strat, "seed": int(seed)},
                 auto_log_cpu=False, auto_log_gpu=False)
    for i, r in enumerate(csv.DictReader(open(d / "active_learning_results.csv"))):
        trackio.log({"heldout_loss_Test_MSE_field": float(r["Test_MSE"])}, step=i)
    trackio.finish()
    n += 1
print(f"logged {n} runs to {os.environ['TRACKIO_DIR']}")
