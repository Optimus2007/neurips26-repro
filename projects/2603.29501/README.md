---
title: TA-DQN loop sensitivity (arXiv 2603.29501)
emoji: 🔁
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
tags:
  - neurips2026-repro
  - paper-2603.29501
  - reinforcement-learning
  - minatar
  - modal
  - falsification
---

# Target-Aligned RL (arXiv 2603.29501): Table 6 on MinAtar, rerun at full scale on Modal

**Paper:** *Target-Aligned Reinforcement Learning* · [arXiv 2603.29501](https://arxiv.org/abs/2603.29501) · no official code released

**Claim (hackathon claim card, quoted exactly; Table 6, top block):** "On four MinAtar games with DQN (2M steps, 5 seeds, batch 32), target-aligned oversampling (sample 64, keep the 32 most aligned) raises mean nAUC from 0.292 (DQN) and 0.340 (DQN with batch 64) to 0.420, and TA-DQN beats both baselines in every game (e.g. Asterix 0.272 vs. 0.090 and 0.096)."

**Verdict: falsified** under the preregistered rule (identical to the claim card's falsification criterion), at full paper scale:
TA-DQN ranks last in 3 of 4 games and wins 0 of 4 games against DQN (2m).
**Read the cross check before concluding that the method does not work.** The same code with a different training loop convention,
which the paper does not specify, reproduces the paper's direction strongly on Asterix (TA-DQN ahead in 5/5 seeds). The problem is
an **underspecified evaluation**: the claimed gain is not robust to training details the paper leaves out.


## Paper vs this reproduction

nAUC from seed median curves, as in the paper (App. E, Eq. 9). R_min = measured random policy; R_max = best median return over
**our three arms** (the paper uses all 19 rows of Table 6), so compare orderings and gaps, not absolute values.

| arm | Asterix | Breakout | Freeway | Space Inv. | Mean |
|---|---|---|---|---|---|
| DQN: paper | 0.090 | 0.368 | 0.482 | 0.227 | 0.292 |
| DQN: ours | 0.522 | 0.492 | 0.792 | 0.385 | 0.548 |
| DQN (2m): paper | 0.096 | 0.443 | 0.530 | 0.290 | 0.340 |
| DQN (2m): ours | 0.505 | 0.552 | 0.802 | 0.560 | **0.605** |
| TA-DQN: paper | 0.272 | 0.474 | 0.631 | 0.304 | **0.420** |
| TA-DQN: ours | 0.164 | 0.510 | 0.757 | 0.344 | 0.444 |

Paired by seed (mean nAUC over the 4 games, TA-DQN − X, n = 5): vs DQN −0.060, 95% CI [−0.193, +0.072]; vs DQN (2m) −0.119, 95% CI [−0.270, +0.031].
Same ordering with mean instead of median curves (DQN 0.558, DQN (2m) 0.620, TA-DQN 0.494).

![learning curves](results/fig_learning_curves.png)

## Cross check: the training loop decides the ranking

Another participant's independent JAX reproduction ([ta-dqn-minatar-repro](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/ta-dqn-minatar-repro))
reports the opposite direction with the same RMSprop constants. Their loop follows Stable-Baselines3 conventions. We did not use their
code. We reran **our** code on Asterix with those conventions and changed nothing else. The reading of the result was declared in `PLAN.md` before running.

| Asterix, raw AUC (mean eval return), 5 seeds | DQN | DQN (2m) | TA-DQN | TA-DQN beats DQN (2m) |
|---|---|---|---|---|
| literal Algorithm 1 (our main runs): update every step, squared loss, no clipping | 24.4 | 23.4 | 8.7 | 0/5 seeds |
| SB3 style: update every 4 steps, Huber loss, grad norm clip 10 | 3.4 | 4.2 | 15.7 | **5/5 seeds** (ratio 3.7; paper 2.8) |

![loop cross check](results/fig_loop_crosscheck.png)

TA-DQN learns to a similar level in both loops. The baselines move a lot: they learn quickly when they update every step with a squared loss and
slowly with the SB3 settings. The paper's large Asterix gain appears in the regime where its baselines learn slowly (its DQN Asterix nAUC is 0.090).

**Random subset control** (predeclared in `PLAN.md`, literal loop, Asterix): sample 64 exactly as TA-DQN does, but keep a *random* 32.
It learns as well as DQN (raw AUC 25.8, vs DQN 24.4), while TA-DQN's alignment ranked 32 reach 8.7. TA-DQN loses in 5/5 paired seeds.
In the literal loop the problem is the **alignment ranking itself**, not discarding half of the 64 samples.

## Run it

```bash
pip install -r requirements.txt && modal setup        # Python 3.11
python run_all.py --analyze-only     # every table, figure and verdict from the committed logs, in seconds (no Modal)
python run_all.py --quick            # smoke test on Modal: Asterix, 3 arms, 1 seed, 100k steps (~10 min, ~$0.01)
python run_all.py --modal            # main experiment: 60 runs, 2M steps each (~3 h wall, about $8 to $9 on Modal CPU)
python run_all.py --modal --checks   # + cross check and random subset control on Asterix (~$1.5)
```

## What ran, where, and what it cost
- Implementation: `ta_dqn.py`, one file, written from the paper (Sec. 2 Eqs. 4 and 5, Sec. 3.3 Eqs. 6 and 7, Algorithm 1, App. C Table 2, App. E Eq. 9).
  All three arms share every line except the minibatch rule.
- Hardware: Modal single core CPU containers, 1 GB RAM (Python 3.11, torch 2.15 CPU). No GPU.
- Modal apps: main ap-WfYpkyyWX4mMivlZFeGkNq (49/60 finished; I stopped the app early) and ap-xUTFG3qFzOlp9KTeEa92HD (the 11 interrupted runs, rerun from scratch);
  cross check ap-3aRxZGpaPW0jlJErLBsIIf; random subset control: deployed app `neurips26-tadqn-2603.29501` (spawned calls listed in `logs/modal/diag_randsub_rerun_spawn.log`; the first launch, ap-7NkmmWxKAzgDLC5B8ELI93, was cancelled at ~35% when the local client lost its connection, and its partial curves are kept).
- Cost: $9.52 for the main experiment (incl. the dry run and the rerun), $0.60 for the cross check and the cancelled random subset launch, $0.65 for the random subset rerun (total for this paper: about $10.76).
- DQN sanity check (done before looking at TA-DQN): the baseline reaches MinAtar reference returns in all four games (`logs/DQN_SANITY.md`).

## Deviations from the paper (full list: `DEVIATIONS.md`)
- Network: MinAtar's reference network (conv 16 3×3, FC 128). The paper cites the Nature DQN network, which cannot take 10×10 inputs.
- Unstated settings filled in: RMSprop alpha 0.95 / centered / eps 0.01, update every step, eval ε 0.001, sticky actions 0.1.
  The cross check shows that this class of choice decides the verdict.
- nAUC normalised over our 3 arms, not the paper's 19 rows.
- 11 of 60 main runs were rerun from scratch after I stopped the Modal app; the partial curves are kept in `logs/main/INTERRUPTED_app_stopped/`.
- Modal preempted CPU containers 22 times during the main sweep. A preempted run restarts from step 0 with the same seed.

## Files
| path | what |
|---|---|
| `run_all.py` | one end to end script (Modal or local) |
| `ta_dqn.py` | DQN / DQN (2m) / TA-DQN / random subset control on MinAtar |
| `modal_app.py`, `spawn_jobs.py` | Modal launcher (`spawn_jobs.py` survives client disconnects) |
| `analyze.py`, `analyze_checks.py` | Table 6 + verdict; cross check + control |
| `random_baseline.py` | R_min per game |
| `NOTES.md`, `PLAN.md`, `DEVIATIONS.md`, `RESULTS.md` | settings, preregistered rules (with dated addenda), deviations, full writeup |
| `logs/` | every run (eval, training episodes, update statistics, stdout), failed and interrupted runs, Modal launcher logs, spend guard logs |
| `logs/trackio/`, `log_trackio.py` | Trackio project with every run's metrics, replayed from the committed logs (`TRACKIO_DIR=logs/trackio trackio show`) |
| `results.json`, `requirements.lock` | the paper's numbers next to ours in machine-readable form; the full locked dependency set |
| `results/` | tables, `summary.json`, figures |

**Agent trace:** TRACE_LINK (Claude Code: the full session plus all 10 subagent traces, shared for every project in one dataset; local paths, usernames, emails and tokens removed, nothing else edited).
