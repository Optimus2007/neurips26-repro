# PLAN: arXiv 2605.13740 (Pinductor), Table 3, Four rooms + Unlock (labeled reduced scale)

Written 2026-12-04 BEFORE any LLM run. Seen beforehand: unit tests (PASS), one tabular run on Four rooms seed 0 (reward 0.0).

## Experiment
Authors' runner, unchanged: `scripts/paper/paper_runner.py run E1 --envs four_rooms,unlock --conditions ours,curtis_their --seeds 0..9`.
2 envs × 2 methods × 10 seeds × 3 episodes = 40 atoms, LLM `qwen/qwen3.6-plus` (same as the paper). Reduced scale: 2 of the 5 MiniGrid
tasks (one where the paper has Pinductor ahead, one where it is behind). One Modal CPU container per atom.
Order: seed 0 for all four (env, method) pairs first (dry run, measures $ and time), then seeds 1–9.

## Metric
Per seed: mean reward over its 3 episodes. Per (env, method): mean of the 10 seed means, win% = share of the 30 episodes with reward > 0.05,
95% percentile bootstrap CI over the 10 seed means (10,000 resamples). Gap = Pinductor − POMDP Coder per env, with a bootstrap CI over
seeds (paired by seed index: the same evaluation episode seeds are used by both methods).

## Pre-declared verdict rule (the claimed pattern: Pinductor ahead on Four rooms, behind on Unlock, "small" gaps)
- **verified** if the sign of the gap matches the paper in BOTH envs (Four rooms > 0, Unlock < 0) AND the paper's own Pinductor and
  POMDP Coder means each fall inside our 95% bootstrap CI for that (env, method).
- **falsified** if in either env our 95% CI of the gap excludes 0 with the OPPOSITE sign to the paper (a clear reversal), OR at least
  two of the four paper means fall outside our corresponding 95% CIs.
- **inconclusive** otherwise (e.g. gaps of the right sign but CIs overlapping 0, which the paper itself describes as "small").
Also reported: win% per (env, method), per-seed rewards, LLM calls / tokens / $ per run, wall-clock per run.

## Budget and hard stop
Expected LLM cost: 20 × $0.22 + 20 × $0.10 ≈ $6.4 (cap $12). OpenRouter usage is read from `/api/v1/credits` before the run and after
the seed-0 dry run; seeds 1–9 are launched only if (spent so far) + 9 × (dry-run cost per seed) × 1.5 ≤ $12, otherwise seeds are cut
and the reduction is labeled. Modal: 40 containers × ~1–1.5 h × ~$0.055/h ≈ $2.5 (cap $3).
