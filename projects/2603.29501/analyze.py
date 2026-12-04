"""Analysis for TA-DQN on MinAtar: nAUC (PLAN.md definition), paired-seed tests, learning curves, verdict rule.

Reads logs/<exp>/runs/<game>_<arm>_s<seed>/eval.csv and results/random_baseline.json.
Writes results/{summary.json, table.md, fig_learning_curves.png, fig_nauc_bars.png}.
Usage: python analyze.py [--exp main]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
GAMES = ["asterix", "breakout", "freeway", "space_invaders"]
ARMS = ["dqn", "dqn2m", "tadqn"]
LABEL = {"dqn": "DQN", "dqn2m": "DQN (2m)", "tadqn": "TA-DQN"}
PAPER = {"dqn": [0.090, 0.368, 0.482, 0.227, 0.292], "dqn2m": [0.096, 0.443, 0.530, 0.290, 0.340],
         "tadqn": [0.272, 0.474, 0.631, 0.304, 0.420]}


def curve(path):
    rows = list(csv.DictReader(open(path)))
    return np.array([int(r["step"]) for r in rows]), np.array([float(r["eval_mean_return"]) for r in rows])


def nauc(r, rmin, rmax):
    return float(np.mean(np.maximum(0.0, (r - rmin) / (rmax - rmin))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    root = HERE / "logs" / args.exp / "runs"
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    rnd = json.loads((res / "random_baseline.json").read_text())

    C = {}  # (game, arm) -> [n_seeds, T]
    steps = None
    for g in GAMES:
        for a in ARMS:
            cs = []
            for s in seeds:
                st, r = curve(root / f"{g}_{a}_s{s}" / "eval.csv")
                steps = st
                cs.append(r)
            C[g, a] = np.stack(cs)
    T = steps.size
    out = {"n_eval_points": int(T), "seeds": seeds, "random_baseline": rnd, "games": {}}

    per_seed = {a: np.zeros((len(seeds), len(GAMES))) for a in ARMS}
    med_nauc = {a: [] for a in ARMS}
    mean_nauc = {a: [] for a in ARMS}
    for gi, g in enumerate(GAMES):
        rmin = rnd[g]["mean"]
        med = {a: np.median(C[g, a], axis=0) for a in ARMS}
        mean = {a: C[g, a].mean(axis=0) for a in ARMS}
        rmax = max(m.max() for m in med.values())
        rmax_mean = max(m.max() for m in mean.values())
        gd = {"R_min": rmin, "R_max_median_curves": float(rmax), "final_median_return": {}}
        for a in ARMS:
            med_nauc[a].append(nauc(med[a], rmin, rmax))
            mean_nauc[a].append(nauc(mean[a], rmin, rmax_mean))
            for si in range(len(seeds)):
                per_seed[a][si, gi] = nauc(C[g, a][si], rmin, rmax)
            gd["final_median_return"][a] = float(np.median(C[g, a][:, -10:].mean(1)))
        gd["nauc_median"] = {a: med_nauc[a][-1] for a in ARMS}
        gd["nauc_mean_variant"] = {a: mean_nauc[a][-1] for a in ARMS}
        out["games"][g] = gd

    mean4 = {a: float(np.mean(med_nauc[a])) for a in ARMS}
    out["nauc_4game_mean"] = mean4
    out["nauc_4game_mean_meanvariant"] = {a: float(np.mean(mean_nauc[a])) for a in ARMS}
    tests = {}
    for x in ["dqn", "dqn2m"]:
        d = per_seed["tadqn"].mean(1) - per_seed[x].mean(1)
        n = d.size
        se = d.std(ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        tests[x] = {"diffs": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "se": float(se),
                    "ci95": [float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)],
                    "paired_t_p": float(stats.ttest_1samp(d, 0).pvalue)}
    out["paired_seed_tests_tadqn_minus"] = tests
    wins = {x: int(sum(med_nauc["tadqn"][i] > med_nauc[x][i] for i in range(4))) for x in ["dqn", "dqn2m"]}
    out["games_tadqn_beats"] = wins

    # DQN sanity check: final median return above random in every game
    out["dqn_sanity"] = {g: {"final_median": out["games"][g]["final_median_return"]["dqn"], "random": rnd[g]["mean"],
                             "above_random": out["games"][g]["final_median_return"]["dqn"] > rnd[g]["mean"] + 2 * rnd[g]["sd"]}
                         for g in GAMES}

    # ---- PLAN.md verdict rule ----
    above_both = mean4["tadqn"] > mean4["dqn"] and mean4["tadqn"] > mean4["dqn2m"]
    every_game = wins["dqn"] == 4 and wins["dqn2m"] == 4
    ci_pos = all(tests[x]["ci95"][0] > 0 for x in tests)
    within_spread = any(tests[x]["mean"] <= tests[x]["se"] for x in tests)
    if above_both and every_game and ci_pos:
        verdict, reason = "verified", "mean nAUC above both, beats both in all 4 games, both paired-seed 95% CIs > 0"
    elif within_spread or wins["dqn2m"] < 2:
        verdict, reason = "falsified", ("gain within seed spread (mean(D) <= SD(D)/sqrt(5)) for a baseline"
                                        if within_spread else "TA-DQN beats DQN(2m) in fewer than 2 of 4 games")
    else:
        verdict, reason = "inconclusive", "ahead but not in every game or a paired CI touches 0"
    out["verdict"] = {"verdict": verdict, "rule_reason": reason}
    (res / "summary.json").write_text(json.dumps(out, indent=1))

    # ---- table ----
    L = ["| arm | Asterix | Breakout | Freeway | SpaceInv. | Mean |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        p = PAPER[a]
        m = med_nauc[a] + [mean4[a]]
        L.append(f"| {LABEL[a]}: paper | " + " | ".join(f"{v:.3f}" for v in p) + " |")
        L.append(f"| {LABEL[a]}: mine | " + " | ".join(f"{v:.3f}" for v in m) + " |")
    L += ["", "Paired-seed test on the 4-game mean nAUC (TA-DQN − X), n = 5:"]
    for x, t in tests.items():
        L.append(f"- vs {LABEL[x]}: {t['mean']:+.3f} (SD {t['sd']:.3f}), 95% CI [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}], p = {t['paired_t_p']:.3g}; "
                 f"games won: {wins[x]}/4")
    L += ["", f"**Verdict: {verdict}** ({reason})",
          "", "Absolute nAUC values are not comparable to the paper's (different R_max reference set); compare orderings and gaps."]
    (res / "table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("DQN sanity:", out["dqn_sanity"])

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"dqn": "#7f8c8d", "dqn2m": "#2e86de", "tadqn": "#e67e22"}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
    k = 10
    for ax, g in zip(axs, GAMES):
        for a in ARMS:
            med = np.median(C[g, a], 0)
            lo, hi = np.percentile(C[g, a], [25, 75], axis=0)
            sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
            xs = steps[k - 1:] / 1e6
            ax.plot(xs, sm(med), color=col[a], label=LABEL[a])
            ax.fill_between(xs, sm(lo), sm(hi), color=col[a], alpha=0.15)
        ax.axhline(rnd[g]["mean"], color="k", ls=":", lw=0.8)
        ax.set_title(g.replace("_", " ").title())
        ax.set_xlabel("environment steps (M)")
    axs[0].set_ylabel("eval return (median of 5 seeds, IQR)")
    axs[0].legend(fontsize=8)
    fig.suptitle("MinAtar learning curves (smoothed over 10 evaluations; dotted = random policy)")
    fig.tight_layout()
    fig.savefig(res / "fig_learning_curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(5)
    for i, a in enumerate(ARMS):
        ax.bar(x + (i - 1) * 0.27, med_nauc[a] + [mean4[a]], 0.25, color=col[a], label=f"{LABEL[a]} (mine)")
        ax.scatter(x + (i - 1) * 0.27, PAPER[a], marker="_", s=250, color="k", zorder=3, label="paper" if i == 0 else None)
    ax.set_xticks(x, ["Asterix", "Breakout", "Freeway", "SpaceInv.", "Mean"])
    ax.set_ylabel("nAUC")
    ax.set_title("Table 6 (top block): paper (black ticks) vs this reproduction (bars)")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(res / "fig_nauc_bars.png", dpi=150)


if __name__ == "__main__":
    main()
