# RESULTS: WAV (arXiv 2604.01985), Fig. 4 (middle), MiniGrid acquisition strategies

Status: DRAFT for review (process step 4). The verdict is the predeclared rule in PLAN.md applied mechanically by `analyze.py`.

## Setup actually run
- Authors' code at the pinned commit, released checkpoints and data. 6 strategies × 5 seeds (52 to 56) × 5 rounds × 100 transitions/round.
- Every acquisition is logged in `selection_trace.jsonl` per run.
- Modal single core CPU containers: seeds 52 and 53 in ap-BvxToU4DTzofq9yBcXg7yh (paused there for review, `logs/main/PARTIAL_seeds52-53.md`),
  seeds 54 to 56 in ap-YGPzPiZhqUR6ImzoT2b4mG. All 30 runs exited cleanly. WAV Modal cost: $0.24 in total (cap $20).
- Metric: the release's `Test_MSE` field (grid cross entropy + 10 × carried MSE on the released test set of 434 transitions), not a plain MSE (NOTES.md).

## (a) Faithful to the paper, PRIMARY: loss after round 2 (lower is better)

| strategy | mean ± SD | WAV wins (paired, of 5) | 95% CI of (strategy − WAV) |
|---|---|---|---|
| Random | 1.356 ± 0.335 | 4 | [−0.171, +0.688] |
| Uncertainty | 1.129 ± 0.082 | 3 | [−0.052, +0.114] |
| Progress | 1.182 ± 0.157 | 3 | [−0.112, +0.280] |
| **WAV** | **1.098 ± 0.096** | n/a | n/a |
| Hard-Oracle (reference) | 0.999 ± 0.072 | 1 | [−0.212, +0.015] |
| RLIR (extra) | 1.279 ± 0.159 | 4 | [−0.061, +0.424] |

WAV has the lowest mean of the strategies other than Oracle, as in the paper. But it beats Uncertainty and Progress in only 3 of 5 paired seeds, and every CI includes 0.

## (b) Release default, SECONDARY: mean loss over rounds 1 to 5

| strategy | mean ± SD | WAV wins (paired, of 5) | 95% CI of (strategy − WAV) |
|---|---|---|---|
| Random | 1.218 ± 0.178 | 5 | [+0.079, +0.523] |
| Uncertainty | 1.024 ± 0.046 | 5 | [+0.071, +0.143] |
| Progress | 0.989 ± 0.070 | 5 | [−0.000, +0.145] |
| **WAV** | **0.917 ± 0.027** | n/a | n/a |
| Hard-Oracle (reference) | 0.874 ± 0.046 | 0 | [−0.080, −0.005] |
| RLIR (extra) | 1.077 ± 0.079 | 5 | [+0.037, +0.283] |

Over the full release default run, WAV beats every baseline in every seed, and the paired CIs exclude 0 for Random and Uncertainty
(Progress sits at the boundary). Hard-Oracle stays ahead of WAV.

## Verdict rule (from PLAN.md, committed before running; applies to analysis (a))
- verified: WAV mean < each of Random/Uncertainty/Progress AND WAV wins ≥ 4/5 paired seeds vs each → means hold, but wins vs Uncertainty and Progress are 3/5: **not met**
- falsified: some baseline has mean ≤ WAV AND beats WAV in ≥ 3/5 seeds → no baseline has mean ≤ WAV: **not met**
- otherwise inconclusive.

**Draft verdict: INCONCLUSIVE** on the round 2 comparison that is faithful to the paper.

Reason (draft, for review): the direction matches the paper. WAV has the lowest round 2 loss among the strategies other than Oracle, and in
the release default protocol it beats all baselines in 5/5 seeds. At round 2 (200 acquired transitions), however, the margin over
Uncertainty and Progress is within seed noise (3/5 seed wins, CIs spanning 0), so the predeclared bar for "verified" is not reached.
Our test set (434 transitions) is the released one and is much smaller than the paper's 10,368 (DEVIATIONS.md 3). That adds noise to every
per seed number.

## What this can and cannot establish
- It can: show that the released code reproduces the ordering WAV < Uncertainty/Progress < Random in mean loss, and that WAV's advantage is consistent across seeds once all 5 rounds are averaged.
- It cannot: confirm an advantage that holds across seeds at the paper's emphasised round 2 with 5 seeds and the released test set.
  The secondary (b) result was declared in PLAN.md as secondary and does not change the primary verdict.

## Files
`results/table.md`, `results/summary.json`, `results/fig4_mid.png`, `logs/main/runs/<Strategy>_seed<N>/` (results CSV, selection trace, logs),
`logs/modal/` (launcher logs, including the dry run).
