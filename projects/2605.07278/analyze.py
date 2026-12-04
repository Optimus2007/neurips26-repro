"""Analysis for RC-aux TwoRoom gating off vs on: tables, figure, and the PLAN.md verdict rule applied mechanically.

Reads logs/runs/*.json and logs/lambda_selection.json; writes results/{summary.json, table.md, fig_table2_tworoom.png}.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RUNS = HERE / "logs" / "runs"
RES = HERE / "results"
PAPER = {"off": 93.2, "on": 98.0, "gain": 4.8, "on_groups": [96.0, 98.0, 98.0, 98.0, 100.0], "lambda": 0.35}


def load(tag):
    p = RUNS / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def arm(name_fmt):
    runs = [load(name_fmt.format(i=i)) for i in range(5)]
    if any(r is None for r in runs):
        return None
    succ = np.concatenate([np.array(r["episode_successes"]) for r in runs])
    groups = [r["success_rate"] for r in runs]
    return {"succ": succ, "groups": groups, "rows": [r["row_indices"] for r in runs]}


def paired(off, on, rng):
    assert all(a == b for a, b in zip(off["rows"], on["rows"])), "episodes not paired"
    d = on["succ"].astype(int) - off["succ"].astype(int)
    gain = 100 * d.mean()
    n01, n10 = int((d == 1).sum()), int((d == -1).sum())  # on-only successes, off-only successes
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    boots = 100 * rng.choice(d, size=(10_000, d.size), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    groups_on_ge_off = int(sum(b >= a for a, b in zip(off["groups"], on["groups"])))
    return {"gain_pts": gain, "ci95": [float(lo), float(hi)], "on_only": n01, "off_only": n10, "mcnemar_p": float(p),
            "groups_on_ge_off": groups_on_ge_off}


def main():
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    sel = json.loads((HERE / "logs" / "lambda_selection.json").read_text())
    lam = sel["selected_lambda"]
    off = arm("test_g{i:02d}_off")
    out = {"lambda_selection": sel, "paper": PAPER, "arms": {}, "comparisons": {}}
    out["arms"]["off"] = {"mean": float(np.mean(off["groups"])), "sd_groups": float(np.std(off["groups"], ddof=1)),
                         "groups": off["groups"], "pooled": float(100 * off["succ"].mean())}
    for l in [0.35, 0.85]:
        on = arm(f"test_g{{i:02d}}_on_lam{l}")
        if on is None:
            continue
        out["arms"][f"on_lam{l}"] = {"mean": float(np.mean(on["groups"])), "sd_groups": float(np.std(on["groups"], ddof=1)),
                                     "groups": on["groups"], "pooled": float(100 * on["succ"].mean())}
        out["comparisons"][f"on_lam{l}_vs_off"] = paired(off, on, rng)

    # ---- PLAN.md verdict rule (primary = validation-selected lambda) ----
    if lam == 0:
        verdict, reason = "falsified", "validation selected lambda = 0, so the described procedure yields no gain by construction"
    else:
        c = out["comparisons"][f"on_lam{lam}_vs_off"]
        if c["gain_pts"] >= 2.4 and c["mcnemar_p"] < 0.05 and c["groups_on_ge_off"] >= 4:
            verdict, reason = "verified", "gain >= 2.4 pts, McNemar p < 0.05, on >= off in >= 4/5 groups"
        elif c["ci95"][1] < 2.4:
            verdict, reason = "falsified", "upper 95% CI of the gain is below +2.4 pts (excludes half the paper's gain)"
        else:
            verdict, reason = "inconclusive", "neither the verified nor the falsified condition holds"
    out["verdict"] = {"verdict": verdict, "rule_reason": reason, "primary_lambda": lam}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))

    # ---- table ----
    lines = ["| setting | paper | mine: mean ± SD over 5 groups | mine: groups |", "|---|---|---|---|"]
    a = out["arms"]["off"]
    lines.append(f"| gating off | 93.2 | {a['mean']:.1f} ± {a['sd_groups']:.1f} | {a['groups']} |")
    for l in [0.35, 0.85]:
        k = f"on_lam{l}"
        if k in out["arms"]:
            a = out["arms"][k]
            tag = " (selected)" if l == lam else ""
            lines.append(f"| gating on, λ={l}{tag} | {'98.0 ± 1.4' if l == 0.35 else '—'} | {a['mean']:.1f} ± {a['sd_groups']:.1f} | {a['groups']} |")
    lines += ["", "| comparison | gain (pts) | 95% CI | on-only / off-only | McNemar p | groups on ≥ off |", "|---|---|---|---|---|---|"]
    for k, c in out["comparisons"].items():
        lines.append(f"| {k} | {c['gain_pts']:+.1f} | [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] | {c['on_only']} / {c['off_only']} | "
                     f"{c['mcnemar_p']:.3g} | {c['groups_on_ge_off']}/5 |")
    lines += ["", f"Validation (2 × 50 episodes): {sel['validation_success_pct']} → selected λ = {lam}",
              f"**Verdict: {verdict}** ({reason})"]
    (RES / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure: re-plot of Table 2 (TwoRoom) paper vs mine ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["gating off", f"gating on (λ={lam})" if lam else "gating on"]
    paper_vals = [93.2, 98.0]
    mine = [out["arms"]["off"]["mean"], out["arms"].get(f"on_lam{lam}", out["arms"]["off"])["mean"]]
    mine_sd = [out["arms"]["off"]["sd_groups"], out["arms"].get(f"on_lam{lam}", out["arms"]["off"])["sd_groups"]]
    x = np.arange(2)
    ax.bar(x - 0.18, paper_vals, 0.34, label="paper (Table 2)", color="#9aa5b1")
    ax.bar(x + 0.18, mine, 0.34, yerr=mine_sd, capsize=4, label="this reproduction (mean ± SD, 5×50 ep.)", color="#3b6ea5")
    for i in range(2):
        grp = out["arms"]["off"]["groups"] if i == 0 else out["arms"].get(f"on_lam{lam}", out["arms"]["off"])["groups"]
        ax.scatter(np.full(5, x[i] + 0.18) + np.linspace(-0.08, 0.08, 5), grp, s=10, color="k", zorder=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel("TwoRoom success rate (%)")
    ax.set_ylim(70, 107)
    ax.set_title("RC-aux, same released checkpoint: planner gating off vs on")
    ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "fig_table2_tworoom.png", dpi=160)


if __name__ == "__main__":
    main()
