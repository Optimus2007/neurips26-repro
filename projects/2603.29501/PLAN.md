# PLAN: arXiv 2603.29501 (TA-DQN), Table 6 top block on MinAtar

Written 2026-12-04 BEFORE any main run. Seen beforehand: two 30k-step timing smokes on Asterix seed 0 (eval returns 0.4 / 1.0, meaningless at 30k).

## Experiment (full paper scale, no reduction)
3 arms (DQN m=32; DQN 2m=64; TA-DQN 64 → top-32) × 4 games (Asterix, Breakout, Freeway, Space Invaders) × 5 seeds (0–4) × 2M steps
= 60 runs, `ta_dqn.py`, hyperparameters in NOTES.md. Arms differ ONLY in the minibatch rule. Same seed ⇒ same network init, env seed,
exploration RNG stream at step 0 (streams diverge once policies differ). Evaluation: 100 checkpoints × 5 episodes, ε_eval = 0.001.
Random baseline R_min: random policy, 100 episodes per game (`random_baseline.py`).

## Metric
nAUC per game = (1/100)·Σ_t max(0, (R_t − R_min)/(R_max − R_min)), R_t = **median over the 5 seeds** of the evaluation return at checkpoint t
(paper's figure convention; mean-over-seeds reported too). R_max = max over the three arms' median curves at any checkpoint.
Per-seed nAUC (same R_min/R_max, single-seed curve) is used for the seed-spread test. Absolute values are not comparable to
Table 6 (its R_max spans 16 more ablation rows); the claim is about the ordering and the gaps.

## Pre-declared verdict rule
Let D = per-seed (TA-DQN − X) difference of the 4-game mean nAUC, X ∈ {DQN, DQN(2m)}, paired by seed, n = 5.
- **verified** if TA-DQN's 4-game mean nAUC is above both baselines', AND TA-DQN beats both baselines in every game (the paper's
  "beats both baselines in every game"), AND for both X the 95% t-interval of mean(D) lies above 0.
- **falsified** if TA-DQN's 4-game mean nAUC is not above both baselines' by more than the seed spread (mean(D) ≤ SD(D)/√5 for either X),
  OR TA-DQN fails to beat DQN(2m) in at least 2 of the 4 games (claim card's falsification rule).
- **inconclusive** otherwise (e.g. TA-DQN ahead on average and in ≥ 2 games but not in all four, or with a CI touching 0).
Reported alongside: the per-game table next to the paper's, learning curves (median, IQR), per-seed nAUC, the mean-vs-median variant,
fraction of fully aligned samples over training (`update_stats.csv`). Any extra exploration (e.g. Huber loss) is labeled separately.

## Sanity check of the DQN baseline (before comparing arms)
MinAtar's paper/README give no numeric DQN returns. Check: DQN's final median return is far above the random baseline in all four games
and its curves rise; flag any game where DQN is flat. Not a numeric match to a reference.

## Compute and cost
Local (M2, shared with another job): DQN ~1,070 steps/s, TA-DQN ~590 steps/s → ~35–60 min per 2M-step run on one core.
On Modal (1 CPU core, 2 GB per container, all 60 in parallel), assume up to 1.5× slower: ~60 runs × ~1.2 h ≈ 72 core-hours
× ~$0.063/h ≈ **$4.5** (cap $10). A 1-seed dry run (all 3 arms, Asterix, 100k steps) calibrates speed first.
If the calibrated estimate exceeds $10, STOP and propose a labeled reduced scale instead of shrinking silently.

## Addendum (2026-12-05, written after the main verdict, BEFORE running): diagnostic control `randsub`
Labeled extra experiment. It is not in the paper, and it does not change the pre-declared verdict above.
- Arm `randsub`: sample 64 transitions exactly like TA-DQN, keep a uniformly random 32 (instead of the top-32 by alignment), same loss.
  Separates "ranking by target alignment" from "discarding half of a 64-sample batch".
- Scope: Asterix only (the game with the largest gap in both directions), seeds 0–4, 2M steps, run locally on the M2 CPU (free).
- Metric: raw AUC = mean evaluation return over all 100 evaluations, per seed (no min-max normalisation, so adding an arm does not
  change any number in the main table). Paired by seed against the existing TA-DQN and DQN runs.
- Reading, fixed in advance:
  - randsub beats TA-DQN in ≥ 4/5 seeds → the alignment ranking itself hurts on Asterix (worse than discarding at random).
  - TA-DQN beats randsub in ≥ 4/5 seeds → the ranking helps relative to random discarding; the deficit vs DQN comes from training on
    fewer, differently-sampled transitions rather than from the ranking.
  - otherwise → no detectable effect of the ranking vs random discarding at 5 seeds.

## Addendum 2 (2026-12-05, BEFORE running): loop cross-check `xchk_sb3loop`
Why: another participant's independent TA-DQN reproduction (Space `Neurips-2026-MLIntern-Repro/ta-dqn-minatar-repro`, JAX) reports that,
with the same centered RMSprop constants used here (decay 0.95, eps 0.01), TA-DQN beats DQN (2m) in 4/4 games, with a large lead
on Asterix. That is the opposite of our main result. Their loop follows Stable-Baselines3 conventions (an update every 4 steps, Huber loss,
gradient-norm clipping at 10). Ours updates every step with squared loss and no clipping (a literal reading of Algorithm 1). If our code is correct,
running it with their loop conventions should reproduce their Asterix direction.
- Arms dqn, dqn2m, tadqn on Asterix, seeds 0–4, 2M steps, `--train-freq 4 --loss huber --max-grad-norm 10`, everything else unchanged. Local CPU.
- Metric: raw AUC (mean evaluation return over the 100 evaluations), paired by seed.
- Reading, fixed in advance:
  - TA-DQN > DQN (2m) in ≥ 4/5 seeds → our implementation reproduces the other team's direction. Our main "falsified" result then
    depends on the loop conventions, which the paper does not fully state, and the problem type becomes "under-specified training details",
    not "the method does not work".
  - TA-DQN ≤ DQN (2m) in ≥ 4/5 seeds → we cannot reproduce their direction with our code. A bug in our implementation becomes a live
    hypothesis, and we must say so and investigate before publishing any verdict.
  - otherwise → mixed; report as such.
The pre-declared verdict for the main experiment stays as computed. The README will report it together with this cross-check.
