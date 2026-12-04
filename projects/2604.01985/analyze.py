"""Analysis for WAV Fig. 4 (middle): paper-faithful (round 2) and release-default (rounds 1-5), PLAN.md verdict rule.

Reads logs/main/runs/<Strategy>_seed<seed>/active_learning_results.csv. Writes results/{summary.json, table.md, fig4_mid.png}.
Usage: python analyze.py [--seeds 52,53,54,55,56]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
STRATS = ["Random", "Uncertainty", "Progress", "Hard-Oracle", "RLIR", "WAV"]
BASELINES = ["Random", "Uncertainty", "Progress"]


def load(strategy, seed):
    rows = list(csv.DictReader(open(HERE / "logs/main/runs" / f"{strategy}_seed{seed}" / "active_learning_results.csv")))
    return np.array([float(r["Test_MSE"]) for r in rows])  # rounds 0..5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="52,53,54,55,56")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    L = {s: np.stack([load(s, sd) for sd in seeds]) for s in STRATS}  # [n_seeds, 6]
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    out = {"seeds": seeds, "metric": "release Test_MSE field = grid CE (obj+col+state, mean over cells) + 10 x carried MSE",
           "analyses": {}}
    analyses = {"a_paper_round2": {s: L[s][:, 2] for s in STRATS},
                "b_release_mean_rounds1to5": {s: L[s][:, 1:6].mean(1) for s in STRATS}}
    n = len(seeds)
    for name, v in analyses.items():
        a = {"mean": {s: float(v[s].mean()) for s in STRATS},
             "sd": {s: float(v[s].std(ddof=1)) if n > 1 else None for s in STRATS},
             "per_seed": {s: v[s].tolist() for s in STRATS}, "wav_vs": {}}
        for b in BASELINES + ["Hard-Oracle", "RLIR"]:
            d = v[b] - v["WAV"]  # > 0 means WAV lower loss (better)
            wins = int((d > 0).sum())
            entry = {"wav_wins": wins, "n": n, "mean_diff_b_minus_wav": float(d.mean()),
                     "sign_test_p_one_sided": float(stats.binomtest(wins, n, 0.5, alternative="greater").pvalue)}
            if n > 1:
                se = d.std(ddof=1) / np.sqrt(n)
                t = stats.t.ppf(0.975, n - 1)
                entry["ci95"] = [float(d.mean() - t * se), float(d.mean() + t * se)]
            a["wav_vs"][b] = entry
        out["analyses"][name] = a

    # ---- PLAN.md verdict rule on (a) ----
    a = out["analyses"]["a_paper_round2"]
    m = a["mean"]
    ver = all(m["WAV"] < m[b] and a["wav_vs"][b]["wav_wins"] >= 4 for b in BASELINES)
    fal = any(m[b] <= m["WAV"] and (n - a["wav_vs"][b]["wav_wins"]) >= 3 for b in BASELINES)
    if n < 5:
        verdict, reason = "pending", f"only {n} of 5 seeds; rule needs 5"
    elif ver:
        verdict, reason = "verified", "WAV mean round-2 loss below each baseline and wins >= 4/5 paired seeds vs each"
    elif fal:
        verdict, reason = "falsified", "a baseline has mean loss <= WAV and beats WAV in >= 3/5 seeds"
    else:
        verdict, reason = "inconclusive", "WAV not consistently ahead of every baseline"
    out["verdict"] = {"verdict": verdict, "rule_reason": reason}
    (res / "summary.json").write_text(json.dumps(out, indent=1))

    lines = []
    for name, title in [("a_paper_round2", "(a) Paper-faithful: loss after round 2"),
                        ("b_release_mean_rounds1to5", "(b) Release-default: mean loss over rounds 1–5")]:
        a = out["analyses"][name]
        lines += [f"### {title} ({n} seeds; lower is better)", "",
                  "| strategy | mean ± SD | per seed | WAV wins (paired) |", "|---|---|---|---|"]
        for s in STRATS:
            sd = f" ± {a['sd'][s]:.3f}" if a["sd"][s] is not None else ""
            w = f"{a['wav_vs'][s]['wav_wins']}/{n}" if s != "WAV" else "—"
            lines.append(f"| {s} | {a['mean'][s]:.3f}{sd} | {', '.join(f'{x:.3f}' for x in a['per_seed'][s])} | {w} |")
        lines.append("")
    lines.append(f"**Verdict: {verdict}** ({reason})")
    (res / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"Random": "#95a5a6", "Uncertainty": "#8e44ad", "Progress": "#27ae60", "Hard-Oracle": "#2c3e50",
           "RLIR": "#c0392b", "WAV": "#e67e22"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    r = np.arange(6)
    for s in STRATS:
        mu, sd = L[s].mean(0), (L[s].std(0, ddof=1) if n > 1 else np.zeros(6))
        ls = "--" if s in ("Hard-Oracle", "RLIR") else "-"
        axs[0].plot(r * 100, mu, ls, marker="o", ms=3, color=col[s], label=s)
        axs[0].fill_between(r * 100, mu - sd, mu + sd, color=col[s], alpha=0.12)
    axs[0].axvline(200, color="k", lw=0.6, ls=":")
    axs[0].set_xlabel("acquired transitions (200 base not counted)")
    axs[0].set_ylabel("held-out prediction loss")
    axs[0].set_title("Loss per round (mean ± SD over seeds); dotted = round 2")
    axs[0].legend(fontsize=7)
    a = out["analyses"]["a_paper_round2"]
    order = ["Random", "Uncertainty", "Progress", "WAV", "Hard-Oracle", "RLIR"]
    axs[1].bar(range(6), [a["mean"][s] for s in order], color=[col[s] for s in order],
               yerr=[a["sd"][s] or 0 for s in order], capsize=3)
    for i, s in enumerate(order):
        axs[1].scatter(np.full(n, i), a["per_seed"][s], s=8, color="k", zorder=3)
    axs[1].set_xticks(range(6), order, rotation=20, fontsize=8)
    axs[1].set_title("Re-plot of Fig. 4 (middle): round 2, lower is better")
    fig.tight_layout()
    fig.savefig(res / "fig4_mid.png", dpi=150)


if __name__ == "__main__":
    main()
