# RESULTS: TA-DQN (arXiv 2603.29501), Table 6 top block, MinAtar

Status: DRAFT for review (process step 4). The verdict is the predeclared rule in PLAN.md applied mechanically by `analyze.py`.

## Setup actually run
- 3 arms (DQN, DQN with a 2× minibatch, TA-DQN keeping the top 32 of 64) × 4 MinAtar games × 5 seeds × 2M steps = 60 runs, full paper scale.
- Own single file implementation (`ta_dqn.py`). The paper releases no code. Unstated settings were filled from the MinAtar reference DQN (NOTES.md, DEVIATIONS.md).
- Modal single core CPU containers. Main sweep ap-WfYpkyyWX4mMivlZFeGkNq (49/60 finished). 11 runs interrupted when I stopped the app were rerun
  from scratch in ap-xUTFG3qFzOlp9KTeEa92HD (partials kept in `logs/main/INTERRUPTED_app_stopped/`). Modal cost for TA-DQN: $9.52 for the main experiment; the extra checks are logged separately in COST.md (user approved up to $11.5).
- DQN sanity check, done before looking at TA-DQN: the baseline learns in all 4 games at reference level (`logs/DQN_SANITY.md`).

## Paper vs mine (nAUC, median curve over 5 seeds)

| arm | Asterix | Breakout | Freeway | SpaceInv. | Mean |
|---|---|---|---|---|---|
| DQN: paper | 0.090 | 0.368 | 0.482 | 0.227 | 0.292 |
| DQN: mine | 0.522 | 0.492 | 0.792 | 0.385 | 0.548 |
| DQN (2m): paper | 0.096 | 0.443 | 0.530 | 0.290 | 0.340 |
| DQN (2m): mine | 0.505 | 0.552 | 0.802 | 0.560 | **0.605** |
| TA-DQN: paper | 0.272 | 0.474 | 0.631 | 0.304 | **0.420** |
| TA-DQN: mine | 0.164 | 0.510 | 0.757 | 0.344 | 0.444 |

Absolute nAUC is not comparable across the two blocks: the paper normalises with R_max over all 19 rows of Table 6, and I normalise over
my 3 arms only. Orderings and gaps are comparable. The paper ranks TA-DQN > DQN(2m) > DQN in every game. I find TA-DQN last in 3 of 4 games
and first only in Breakout vs DQN (0.510 vs 0.492, still below DQN(2m)).

Paired seed test on the mean nAUC over the 4 games (TA-DQN − X, n = 5 seeds):
- vs DQN: −0.060 (SD 0.107), 95% CI (t test) [−0.193, +0.072]; TA-DQN wins 1/4 games
- vs DQN (2m): −0.119 (SD 0.121), 95% CI (t test) [−0.270, +0.031]; TA-DQN wins 0/4 games

Robustness (mean curve instead of median, labeled extra): DQN 0.558, DQN(2m) 0.620, TA-DQN 0.494. Same ordering.

## Verdict rule (from PLAN.md, committed before running)
- verified: TA mean nAUC > both AND TA beats both in every game AND both paired 95% CIs > 0 → **not met** (TA is below both)
- falsified: mean(D) ≤ SD(D)/√5 for either baseline, OR TA beats DQN(2m) in < 2/4 games → **both conditions hold** (D is negative for both baselines; 0/4 games vs DQN(2m))

**Mechanical verdict of the preregistered rule: FALSIFIED** (full paper scale, independent implementation). See the cross check below before reading this as "the method does not work".

## What the curves show (`results/fig_learning_curves.png`)
- Asterix: TA-DQN learns far more slowly (median final return 18 vs 24 for DQN and 33 for DQN(2m)). This is the largest gap, and in the paper it is the game with the largest TA-DQN advantage.
- Freeway: TA-DQN rises fastest early (about 0.3 to 0.5M steps), then settles at a lower plateau (≈ 50 vs ≈ 57). It is also the only arm that did not collapse on seed 3 (both DQN arms stayed at 0). With mean curves, Freeway is the one game where TA-DQN leads (0.834 vs 0.72).
- Breakout: the three arms are statistically indistinguishable. Space Invaders: DQN(2m) clearly ahead, TA-DQN ≈ DQN.
- The alignment statistics behave as specified: mean alignment ≈ 0.55 to 0.6 over all 64 samples, ≈ 0.85 over the 32 kept, ≈ 27% fully aligned (`update_stats.csv`).

## Cross check: the training loop convention decides the ranking (PLAN.md addendum 2, predeclared)
Another participant's independent reproduction (Space `Neurips-2026-MLIntern-Repro/ta-dqn-minatar-repro`, JAX) reports the opposite
direction with the same RMSprop constants we used. I did not reuse their code. I reran **our** code on Asterix (5 seeds, 2M steps, Modal)
with the Stable-Baselines3 loop conventions they describe (an update every 4 steps, Huber loss, gradient norm clipping at 10). Everything else,
including every hyperparameter the paper states, was unchanged. Raw AUC = mean evaluation return over the 100 evaluations (`analyze_checks.py`):

| loop | DQN | DQN (2m) | TA-DQN | TA-DQN beats DQN (2m) |
|---|---|---|---|---|
| literal Algorithm 1 (main runs): every step, squared loss, no clipping | 24.4 | 23.4 | 8.7 | 0/5 seeds (ratio 0.37) |
| SB3 style: every 4 steps, Huber, clip 10 | 3.4 | 4.2 | 15.7 | **5/5 seeds (ratio 3.69)**; paper Asterix nAUC ratio 0.272/0.096 = 2.83 (raw AUC and nAUC ratios are close here because R_min = 0.3) |

Predeclared reading: our implementation reproduces the other team's direction, so the main result **depends on loop conventions**.
The paper's Algorithm 1 shows a squared loss and does not state the update frequency, the clipping, or the RMSprop internals.
The curves (`results/fig_loop_crosscheck.png`) show what changes. TA-DQN reaches a similar level in both loops. The **baselines** change
drastically: they learn fast when they update every step with a squared loss and slowly with the SB3 settings. The paper's large Asterix gain
appears only in the regime where its baselines learn slowly. The other team describes the same pattern for the RMSprop constants.

## Random subset control (PLAN.md addendum 1, predeclared)
Literal loop, Asterix, 5 seeds: sampling 64 and keeping a **random** 32 gives raw AUC 25.8 (per seed 24.4, 25.6, 25.9, 27.8, 25.2).
That is as good as DQN (24.4) and DQN (2m) (23.4). TA-DQN (the 32 best aligned) gets 8.7 and loses in 5/5 seeds. Predeclared reading: in this
loop, the alignment ranking itself hurts compared with random discarding. Discarding half of the 64 samples does not.

## Problem type and limits (draft, for review)
- Problem type: **an underspecified evaluation**, not a code bug (no code was released) and not a mechanism that never works.
  Whether TA-DQN beats DQN and DQN (2m) is decided by training loop details the paper does not give. Under the literal reading of
  Algorithm 1 (preregistered here), the claim fails at full scale with the predeclared rule (TA-DQN last in 3 of 4 games). Under SB3
  conventions on Asterix, it holds strongly.
- The mechanical verdict of the preregistered rule is "falsified". Given the cross check, an honest summary is: falsified as a general
  claim, because the gain is not robust to unstated training details; reproducible under one specific set of conventions (shown on Asterix only).
  Which label to submit is the participant's decision.
- Not done: the SB3 style loop on the other three games, so the full Table 6 under that loop is untested here.
- My DQN baselines under the literal loop reach MinAtar reference returns (`logs/DQN_SANITY.md`). The paper's very low DQN Asterix nAUC (0.090)
  is consistent with the slow baseline regime.

## Files
`results/table.md`, `results/summary.json`, `results/fig_learning_curves.png`, `results/fig_nauc_bars.png`, `logs/main/runs/` (60 runs:
eval.csv, train_episodes.csv, update_stats.csv, stdout), `logs/main/INTERRUPTED_app_stopped/` (11 partial runs), `logs/modal/` (launcher logs, billing guard).
