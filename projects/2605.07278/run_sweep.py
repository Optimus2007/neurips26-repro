"""Run the PLAN.md sequence locally: validation -> freeze lambda -> test off / on(selected) / on(other lambda).

Resumable: a run whose JSON already exists in logs/runs/ is skipped. Every run's stdout/stderr goes to logs/runs/<tag>.log.
Usage: python run_sweep.py [--device mps]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "logs" / "runs"
LAMS = [0.35, 0.85]


def run(rows, gating, lam, tag, device):
    out = RUNS / f"{tag}.json"
    if out.exists():
        print(f"skip {tag} (exists)", flush=True)
        return json.loads(out.read_text())
    cmd = [sys.executable, str(HERE / "rcaux_eval.py"), "--rows", str(HERE / "groups" / rows), "--gating", gating,
           "--lam", str(lam), "--device", device, "--out", str(out)]
    with (RUNS / f"{tag}.log").open("w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        (RUNS / f"{tag}.FAILED").write_text(f"returncode {p.returncode}\n")
        print(f"FAILED {tag} rc={p.returncode}", flush=True)
        return None
    res = json.loads(out.read_text())
    print(f"{tag}: {res['success_rate']:.1f}% ({res['eval_seconds']:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    # 1. validation
    val = {0.0: [], 0.35: [], 0.85: []}
    for g in ["val_00", "val_01"]:
        r = run(f"val/{g}.json", "off", 0.0, f"{g}_off", args.device)
        val[0.0].append(r)
        for lam in LAMS:
            val[lam].append(run(f"val/{g}.json", "on", lam, f"{g}_on_lam{lam}", args.device))
    if any(r is None for rs in val.values() for r in rs):
        raise SystemExit("validation incomplete; stopping before test")
    scores = {lam: sum(sum(r["episode_successes"]) for r in rs) / sum(len(r["episode_successes"]) for r in rs) * 100
              for lam, rs in val.items()}
    best = max(scores.values())
    selected = min(lam for lam, s in scores.items() if s == best)  # ties -> smaller lambda (pre-declared)
    sel = {"validation_success_pct": scores, "selected_lambda": selected, "rule": "max validation success; ties -> smaller lambda"}
    (HERE / "logs" / "lambda_selection.json").write_text(json.dumps(sel, indent=1))
    print("lambda selection:", sel, flush=True)

    # 2-4. test
    tests = [f"test/group_{i:02d}.json" for i in range(5)]
    for i, rows in enumerate(tests):
        run(rows, "off", 0.0, f"test_g{i:02d}_off", args.device)
    on_lams = ([selected] if selected > 0 else []) + [l for l in LAMS if l != selected]
    for lam in on_lams:
        for i, rows in enumerate(tests):
            run(rows, "on", lam, f"test_g{i:02d}_on_lam{lam}", args.device)
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
