"""Replay every validation/test group run into a local Trackio project (logs/trackio/, committed with the logs).
  pip install trackio==0.46.0 && python log_trackio.py
Values are exactly those in logs/runs/<tag>.json."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["TRACKIO_DIR"] = str(HERE / "logs" / "trackio")
import trackio  # noqa: E402

n = 0
for f in sorted(p for p in (HERE / "logs" / "runs").glob("*.json") if not p.name.startswith("._")):
    r = json.loads(f.read_text())
    tag = f.stem
    arm = "off" if tag.endswith("_off") else tag.split("_on_")[-1]
    trackio.init(project="neurips26-repro-2605.07278", name=tag, group=("val/" if tag.startswith("val") else "test/") + arm,
                 config={"tag": tag, "arm": arm}, auto_log_cpu=False, auto_log_gpu=False)
    trackio.log({"success_rate_pct": float(r["success_rate"]), "n_episodes": len(r["episode_successes"])})
    trackio.finish()
    n += 1
print(f"logged {n} group runs to {os.environ['TRACKIO_DIR']}")
