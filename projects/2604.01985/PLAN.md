# PLAN: arXiv 2604.01985 (WAV), Figure 4 middle: acquisition strategy vs held-out prediction error

Written 2026-12-04, BEFORE any main-run result. Only smoke runs existed (seed 52, round 1: Random 2.445, WAV 1.585; see logs/smoke/).

## Experiment
Authors' released pipeline, unchanged: `exps/wm_active_learning.py` worker path at commit 3c8c16b, release checkpoints and data,
base set of 200 labeled transitions, 100 acquisitions per round, 300 WM epochs per round, WAV IDM update 50 epochs per round.
- Strategies: Random, Hard-Oracle (= paper's Oracle), Uncertainty, Progress, WAV, plus RLIR (release-only, reported but not in the verdict).
- Seeds: 52, 53, 54, 55, 56 (release default; paper seeds unknown). Same seed = same initial model and pool order for every strategy (paired).
- Rounds: 5 (release). Rounds 1–3 of this run are exactly the paper's 3-round protocol (no code path depends on NUM_ROUNDS beyond ≥ 2).
- Budget check: every strategy acquires exactly 100 transitions per round; verified from `selection_trace.jsonl` (n_selected, no duplicates).
- Metric: the release's held-out loss on the 434-transition test set (`Test_MSE` field = per-sample mean grid CE over obj/col/state + 10 × carried MSE).
  Called "prediction loss" here, never "MSE". The paper prints no MiniGrid numbers, so comparison is by ranking, not by value.
- Order: seeds 52–53 first, then STOP and report partial results (user instruction). Seeds 54–56 after that.

## Pre-declared verdict rule
Primary analysis (a) **paper-faithful**: loss at **round 2** (200 base + 200 acquired transitions), 5 seeds.
Secondary analysis (b) **release-default**: mean loss over rounds 1–5 per seed, 5 seeds. Both reported, clearly labeled.
"Baselines" = Random, Uncertainty, Progress. Oracle is a reference, RLIR is extra.

- **verified** if, in the primary analysis, WAV's mean loss is lower than each baseline's AND WAV beats each baseline in ≥ 4 of 5 paired seeds.
- **falsified** if, in the primary analysis, at least one baseline has mean loss ≤ WAV's AND beats WAV in ≥ 3 of 5 paired seeds.
- **inconclusive** otherwise (e.g. WAV lower on average but not consistently across seeds).
Reported alongside, not part of the rule: paired differences with 95% t-intervals over seeds, exact sign-test p-values, Oracle vs WAV,
and whether (b) agrees with (a). If (a) and (b) disagree, the verdict follows (a) and the disagreement is stated.

Note on "round 2": the release labels the state after the r-th acquisition as Round r with Labeled_Size = 100·r (base 200 not counted).
Round 2 = 200 acquired transitions.

## What this can and cannot establish
Can: whether the released code and checkpoints reproduce the Figure 4 ranking at the paper's budget. Cannot: the paper's exact numbers
(none printed; the paper's test set is 10,368 transitions vs 434 released; ℓ for MiniGrid is not stated), nor the paper's own seeds.

## Compute and cost
Measured locally: ~45–50 s per round on one CPU thread. 6 strategies × 6 evaluations (rounds 0–5) × 5 seeds = 30 jobs × ~5–8 min.
Run on Modal CPU containers (1 core, 2 GB), one container per (strategy, seed), in parallel.
Estimate: 30 jobs × 0.15 h × ~$0.06/h ≈ **$0.30** (cap for this project: $20). GPU is not needed; Modal GPUs are also blocked
on this account until a payment method is added.
