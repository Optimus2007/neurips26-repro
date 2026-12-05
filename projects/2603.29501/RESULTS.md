# RESULTS: TA-DQN (arXiv 2603.29501), Table 6 top block, MinAtar

Status: DRAFT for review (process step 4). The verdict is the pre-declared rule in PLAN.md applied mechanically by `analyze.py`.

## Setup actually run
- 3 arms (DQN, DQN with a 2× minibatch, TA-DQN top-32 of 64) × 4 MinAtar games × 5 seeds × 2M steps = 60 runs, full paper scale.
- Own single-file implementation (`ta_dqn.py`). The paper releases no code. Unstated settings were filled from the MinAtar reference DQN (NOTES.md, DEVIATIONS.md).
- Modal 1-core CPU containers. Main sweep ap-WfYpkyyWX4mMivlZFeGkNq (49/60 finished). 11 runs interrupted when I stopped the app were rerun
  from scratch in ap-xUTFG3qFzOlp9KTeEa92HD (partials kept in `logs/main/INTERRUPTED_app_stopped/`). Modal cost for TA-DQN: $9.52 (cap $10).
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

Paired-seed test on the 4-game mean nAUC (TA-DQN − X, n = 5 seeds):
- vs DQN: −0.060 (SD 0.107), 95% t-CI [−0.193, +0.072]; TA-DQN wins 1/4 games
- vs DQN (2m): −0.119 (SD 0.121), 95% t-CI [−0.270, +0.031]; TA-DQN wins 0/4 games

Robustness (mean curve instead of median, labeled extra): DQN 0.558, DQN(2m) 0.620, TA-DQN 0.494. Same ordering.

## Verdict rule (from PLAN.md, committed before running)
- verified: TA mean nAUC > both AND TA beats both in every game AND both paired 95% CIs > 0 → **not met** (TA is below both)
- falsified: mean(D) ≤ SD(D)/√5 for either baseline, OR TA beats DQN(2m) in < 2/4 games → **both conditions hold** (D is negative for both baselines; 0/4 games vs DQN(2m))

**Draft verdict: FALSIFIED** (at full paper scale, with an independent implementation).

## What the curves show (`results/fig_learning_curves.png`)
- Asterix: TA-DQN learns far more slowly (median final return 18 vs 24 for DQN and 33 for DQN(2m)). This is the largest gap, and in the paper it is the game with the largest TA-DQN advantage.
- Freeway: TA-DQN rises fastest early (about 0.3–0.5M steps), then settles at a lower plateau (≈ 50 vs ≈ 57). It is also the only arm that did not collapse on seed 3 (both DQN arms stayed at 0). With mean curves, Freeway is the one game where TA-DQN leads (0.834 vs 0.72).
- Breakout: the three arms are statistically indistinguishable. Space Invaders: DQN(2m) clearly ahead, TA-DQN ≈ DQN.
- The alignment statistics behave as specified: mean alignment ≈ 0.55–0.6 over all 64 samples, ≈ 0.85 over the 32 kept, ≈ 27% fully aligned (`update_stats.csv`).

## Problem type and limits (draft, for review)
- Type: the claimed effect does not transfer to an independent implementation built from the paper's description. Here, discarding half of each
  doubled minibatch by temporal alignment does worse than simply training on the doubled minibatch, and on average worse than plain DQN.
- Cannot exclude: an implementation detail the paper does not state (listed in NOTES.md: how δ̄ is computed, optimizer internals, exact
  network, eval ε) that matters for the effect. Without author code, "falsified" here means "not reproducible from the paper's text at paper
  scale", not proof that the authors' implementation would fail.
- My DQN baselines are at MinAtar-reference level, while the paper's DQN Asterix nAUC (0.090) is very low relative to its TA-DQN (0.272).
  The gap between papers is therefore partly a question of baseline strength, which I cannot check without the paper's R_max values or curves.

## Files
`results/table.md`, `results/summary.json`, `results/fig_learning_curves.png`, `results/fig_nauc_bars.png`, `logs/main/runs/` (60 runs:
eval.csv, train_episodes.csv, update_stats.csv, stdout), `logs/main/INTERRUPTED_app_stopped/` (11 partial runs), `logs/modal/` (launcher logs, billing guard).
