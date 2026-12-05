# RESULTS: RC-aux (arXiv 2605.07278), Table 2 TwoRoom: same checkpoint, planner gating off vs on

Status: DRAFT for review (process step 4). The verdict is the predeclared rule in PLAN.md applied mechanically by `analyze.py`.

## Setup actually run
- Released TwoRoom RC-aux checkpoint (SHA-256 verified), authors' eval logic, CEM 300 samples / 30 iterations / top 30, 50 episodes per group.
- λ selection on 2 validation groups (100 episodes, disjoint from all test episodes): λ=0 → 91.0%, λ=0.35 → 97.0%, λ=0.85 → 97.0%.
  Rule "max validation success, ties → smaller λ" selects **λ = 0.35**, the paper's value.
- Test: 5 fixed groups × 50 episodes (seeds 42 to 46), every episode run with gating off and on (paired).
- Hardware: Apple M2 GPU (MPS), local, ~10.4 min per group of 50 episodes. 20 group runs plus a smoke run. No failures in the main sweep.
- Determinism: group 0 (off) from the smoke run and the main sweep matched on all 50 episodes.

## Paper vs mine

| setting | paper (Table 2) | mine: mean ± SD over 5 groups | per group |
|---|---|---|---|
| gating off | 93.2 | 95.6 ± 1.7 | 94, 96, 96, 98, 94 |
| gating on, λ = 0.35 (selected) | 98.0 ± 1.4 | 97.6 ± 1.7 | 96, 96, 98, 98, 100 |
| gating on, λ = 0.85 (extra, labeled) | n/a | 97.6 ± 1.7 | 96, 96, 98, 98, 100 |
| **gain (on − off)** | **+4.8** | **+2.0** (95% bootstrap CI [+0.0, +4.0]) | on ≥ off in 5/5 groups |

Paired episodes (250): 6 succeed only with gating on and 1 only with gating off, McNemar exact p = 0.125.

## Verdict rule (from PLAN.md, committed before running)
- verified: gain ≥ +2.4 pts AND McNemar p < 0.05 AND on ≥ off in ≥ 4/5 groups → gain +2.0 < 2.4 and p = 0.125: **not met**
- falsified: 95% CI upper end < +2.4, or validation selects λ = 0 → upper end +4.0 ≥ 2.4, and λ = 0.35 was selected: **not met**
- otherwise inconclusive.

**Draft verdict: INCONCLUSIVE.**

Reason (draft, for review): Gating helps in the paper's direction. The gated success rate matches the paper (97.6 vs 98.0), and gating
is never worse in any group. But our ungated baseline is already 95.6%, versus 93.2% in the paper, so only 4.4 points of headroom
remain and the measured gain is +2.0 points instead of +4.8. With 250 paired episodes the gain is not significant (7 discordant
episodes). The CI [0, +4.0] excludes the paper's +4.8 but includes half of it, so the claim is neither confirmed nor refuted at
this scale. The paper's "off" number (93.2) is the λ=0 row of its Table 3. We reproduce the "on" number but not the "off" number, so
the gap is smaller here mainly because our baseline is higher. Our test episodes differ from the paper's (its groups are
unreleased), and we ran on MPS rather than CUDA (DEVIATIONS.md 1, 4).

## What this can and cannot establish
- It can: show that the released checkpoint plus the planner side gate reach the paper's gated success on independent TwoRoom episodes, and that the gain is nonnegative per group.
- It cannot: confirm a gain of +4.8 points (our baseline is higher; at most +4.4 is possible), or say anything about Reacher (not run, DEVIATIONS.md 6).
- λ = 0.85 (the value pickled in the checkpoint) gives the same group level numbers as 0.35, with different individual episodes (7/2 discordant vs 6/1).

## Files
`results/table.md`, `results/summary.json`, `results/fig_table2_tworoom.png`, `logs/runs/*.json|.log` (every run), `logs/lambda_selection.json`, `logs/smoke/` (including the 2 failed smoke attempts), `logs/modal/` (failed Modal T4 attempts).
