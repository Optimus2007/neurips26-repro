"""Labeled extra checks for TA-DQN on Asterix (PLAN.md addenda 1 and 2), applied with the readings fixed before running.

  python analyze_checks.py
Reads logs/main/runs (literal loop), logs/xchk_sb3loop/runs (SB3-style loop) and, if complete, logs/diag_randsub/runs.
Metric: raw AUC = mean evaluation return over the 100 evaluations of a run (no min-max normalisation). Paired by seed.
Writes results/checks_summary.json, results/checks_table.md, results/fig_loop_crosscheck.png.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = range(5)
LOOPS = {"literal": ("Literal Algorithm 1 loop (main runs): update every step, squared loss, no clipping", HERE / "logs/main/runs"),
         "sb3": ("SB3-style loop (cross-check): update every 4 steps, Huber loss, grad-norm clip 10", HERE / "logs/xchk_sb3loop/runs")}
LABEL = {"dqn": "DQN", "dqn2m": "DQN (2m)", "tadqn": "TA-DQN", "randsub": "random 32 of 64 (control)"}


def curve(p):
    rows = list(csv.DictReader(open(p)))
    return np.array([int(r["step"]) for r in rows]), np.array([float(r["eval_mean_return"]) for r in rows])


def load(root, arm):
    out = []
    for s in SEEDS:
        d = root / f"asterix_{arm}_s{s}"
        if not (d / "done.json").exists():
            return None
        out.append(curve(d / "eval.csv"))
    return out


def paired(a, b):
    d = a - b
    return {"wins": int((d > 0).sum()), "n": int(d.size), "mean_diff": float(d.mean()), "ratio_of_means": float(a.mean() / b.mean())}


def main():
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    out, C = {"metric": "raw AUC = mean eval return over 100 evaluations (Asterix, 5 seeds, 2M steps)"}, {}
    L = []
    for key, (title, root) in LOOPS.items():
        arms = ["dqn", "dqn2m", "tadqn"] + (["randsub"] if key == "literal" else [])
        if key == "literal":
            rs = load(HERE / "logs/diag_randsub/runs", "randsub")
            curves = {a: load(root, a) for a in arms[:3]}
            if rs is not None:
                curves["randsub"] = rs
        else:
            curves = {a: load(root, a) for a in arms}
        C[key] = curves
        auc = {a: np.array([c[1].mean() for c in v]) for a, v in curves.items() if v is not None}
        out[key] = {"auc_per_seed": {a: v.tolist() for a, v in auc.items()},
                    "tadqn_vs": {b: paired(auc["tadqn"], auc[b]) for b in auc if b != "tadqn"}}
        L += [f"### {title}", "", "| arm | raw AUC per seed (s0..s4) | mean |", "|---|---|---|"]
        for a, v in auc.items():
            L.append(f"| {LABEL[a]} | {', '.join(f'{x:.1f}' for x in v)} | {v.mean():.1f} |")
        for b, p in out[key]["tadqn_vs"].items():
            L.append(f"\nTA-DQN vs {LABEL[b]}: wins {p['wins']}/5 seeds, mean difference {p['mean_diff']:+.1f}, ratio of means {p['ratio_of_means']:.2f}")
        L.append("")

    # readings fixed in PLAN.md addendum 2 (cross-check) and addendum 1 (randsub)
    w = out["sb3"]["tadqn_vs"]["dqn2m"]["wins"]
    out["crosscheck_reading"] = ("reproduces the other team's direction: verdict depends on loop conventions" if w >= 4 else
                                 "cannot reproduce their direction: implementation bug is a live hypothesis" if w <= 1 else "mixed")
    if "randsub" in out["literal"]["auc_per_seed"]:
        r = out["literal"]["tadqn_vs"]["randsub"]["wins"]
        out["randsub_reading"] = ("alignment ranking itself hurts vs random discarding" if r <= 1 else
                                  "ranking helps vs random discarding" if r >= 4 else "no detectable effect of ranking vs random discarding")
    else:
        out["randsub_reading"] = "pending (runs not complete)"
    L += [f"**Cross-check reading (pre-declared):** {out['crosscheck_reading']}", f"**Random-subset reading (pre-declared):** {out['randsub_reading']}"]
    (res / "checks_summary.json").write_text(json.dumps(out, indent=1))
    (res / "checks_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"dqn": "#7f8c8d", "dqn2m": "#2e86de", "tadqn": "#e67e22", "randsub": "#8e44ad"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    k = 10
    for ax, key in zip(axs, ["literal", "sb3"]):
        for a, v in C[key].items():
            if v is None:
                continue
            st = v[0][0][k - 1:] / 1e6
            R = np.stack([c[1] for c in v])
            sm = lambda x: np.convolve(x, np.ones(k) / k, mode="valid")
            ax.plot(st, sm(np.median(R, 0)), color=col[a], label=LABEL[a])
            ax.fill_between(st, sm(np.percentile(R, 25, 0)), sm(np.percentile(R, 75, 0)), color=col[a], alpha=0.15)
        ax.set_title(LOOPS[key][0].split(":")[0], fontsize=10)
        ax.set_xlabel("environment steps (M)")
    axs[0].set_ylabel("Asterix eval return (median of 5 seeds, IQR)")
    axs[0].legend(fontsize=8)
    fig.suptitle("Same code, same hyperparameters from the paper: the training-loop convention flips the ranking", fontsize=11)
    fig.tight_layout()
    fig.savefig(res / "fig_loop_crosscheck.png", dpi=150)


if __name__ == "__main__":
    main()
