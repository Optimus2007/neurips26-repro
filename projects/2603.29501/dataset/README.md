---
license: cc-by-4.0
pretty_name: TA-DQN vs DQN on MinAtar, learning curves (reproduction of arXiv 2603.29501)
tags:
  - neurips2026-repro
  - paper-2603.29501
  - reinforcement-learning
  - minatar
  - learning-curves
size_categories:
  - 100K<n<1M
configs:
  - config_name: eval_curves
    data_files: eval_curves.csv
  - config_name: runs
    data_files: runs.csv
  - config_name: train_episodes
    data_files: train_episodes.csv
---

# TA-DQN vs DQN on MinAtar: every learning curve from a full scale reproduction

Raw learning curves from our reproduction of *Target-Aligned Reinforcement Learning* ([arXiv 2603.29501](https://arxiv.org/abs/2603.29501)), Table 6.
Reproduction Space (code, logs, analysis, verdict): REPRO_LINK.

## What is in it
| file | rows | content |
|---|---|---|
| `runs.csv` | 80 | one row per run: experiment, training loop convention, game, arm, seed, steps, train frequency, loss, gradient clipping, lr, m, whether it was rerun after an interruption |
| `eval_curves.csv` | 8000 | 100 evaluations per run (every 20k steps), each the mean of 5 episodes at ε = 0.001; the 5 returns are included |
| `train_episodes.csv` | 679759 | every training episode's return and the step at which it ended |

Arms: `dqn` (batch 32), `dqn2m` (batch 64), `tadqn` (sample 64, keep the 32 with the highest target alignment), `randsub` (sample 64, keep a random 32: a control we added; it is not in the paper).
Games: Asterix, Breakout, Freeway, Space Invaders (MinAtar 1.0.15, sticky actions 0.1). 2M environment steps per run, 5 seeds.

Experiments:
- `main`, loop `literal`: all 4 games × 3 arms × 5 seeds. An update every step, squared loss, no gradient clipping (a literal reading of the paper's Algorithm 1).
- `xchk_sb3loop`, loop `sb3`: Asterix × 3 arms × 5 seeds. An update every 4 steps, Huber loss, gradient norm clipping at 10 (Stable-Baselines3 conventions).
- `diag_randsub`, loop `literal`: Asterix × `randsub` × 5 seeds.

## Why it may be useful
The paper reports only medians over 5 seeds, without spread. These curves show seed to seed variation and the effect of training loop conventions the paper does not specify.
The same code and hyperparameters give opposite rankings on Asterix under the two loops (see the reproduction Space).

## How it was made
One file PyTorch implementation (`ta_dqn.py` in the Space), run on Modal in single core CPU containers. Hyperparameters from the paper's App. C, Table 2.
Unstated choices are documented in the Space's `NOTES.md` and `DEVIATIONS.md`. 11 main runs were rerun from scratch after I stopped the Modal app (flag `rerun_after_interruption`).
Interrupted, aborted and smoke runs are excluded here and kept in the Space's `logs/`.
