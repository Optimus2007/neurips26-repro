---
title: WAV MiniGrid acquisition (arXiv 2604.01985)
emoji: 🔄
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
tags:
  - neurips2026-repro
  - paper-2604.01985
  - world-models
  - active-learning
  - minigrid
  - modal
---

# World Action Verifier (arXiv 2604.01985): Figure 4 (middle), MiniGrid acquisition strategies, rerun on Modal

**Paper:** *World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry* · [arXiv 2604.01985](https://arxiv.org/abs/2604.01985) ·
code [world-action-verifier/wav_minigrid @ 3c8c16b](https://github.com/world-action-verifier/wav_minigrid/tree/3c8c16ba14a4afbbdfb44fb8f9908b12973e9fa3)

**Claim (claim card):** WAV-guided acquisition improves MiniGrid world-model prediction error relative to unguided and competing acquisition
strategies at the same labeled interaction budget (Fig. 4 middle, 5 seeds, second round emphasised).

**Verdict: inconclusive** under the preregistered rule (`PLAN.md`). After round 2 (the paper's emphasis), WAV has the lowest mean loss of
the strategies other than Oracle, as the paper reports. But it beats Uncertainty and Progress in only 3 of 5 paired seeds, and every paired 95% CI
includes 0. The rule required ≥ 4/5 against each baseline. Averaged over the release's full 5 rounds (a secondary analysis declared in advance), WAV beats every
baseline in 5/5 seeds.


## Paper vs this reproduction

The paper gives Fig. 4 (middle) as a plot. We found no numeric values for it in the text, which says WAV and the Oracle are best on prediction error. Loss = the release's
`Test_MSE` field, which is grid cross entropy plus 10 × carried state MSE, **not** a pixel MSE. Lower is better. 5 seeds (52 to 56).

**(a) Faithful to the paper, primary: loss after round 2 (200 acquired transitions)**

| strategy | mean ± SD | WAV wins (paired) | 95% CI of (strategy − WAV) |
|---|---|---|---|
| Random | 1.356 ± 0.335 | 4/5 | [−0.171, +0.688] |
| Uncertainty | 1.129 ± 0.082 | 3/5 | [−0.052, +0.114] |
| Progress | 1.182 ± 0.157 | 3/5 | [−0.112, +0.280] |
| **WAV** | **1.098 ± 0.096** | n/a | n/a |
| Oracle (release name `Hard-Oracle`; reference) | 0.999 ± 0.072 | 1/5 | [−0.212, +0.015] |
| RLIR (release only, extra) | 1.279 ± 0.159 | 4/5 | [−0.061, +0.424] |

**(b) Release default, secondary: mean loss over rounds 1 to 5**

| strategy | mean ± SD | WAV wins (paired) | 95% CI of (strategy − WAV) |
|---|---|---|---|
| Random | 1.218 ± 0.178 | 5/5 | [+0.079, +0.523] |
| Uncertainty | 1.024 ± 0.046 | 5/5 | [+0.071, +0.143] |
| Progress | 0.989 ± 0.070 | 5/5 | [−0.000, +0.145] |
| **WAV** | **0.917 ± 0.027** | n/a | n/a |
| Oracle (`Hard-Oracle`) | 0.874 ± 0.046 | 0/5 | [−0.080, −0.005] |
| RLIR (extra) | 1.077 ± 0.079 | 5/5 | [+0.037, +0.283] |

![Fig. 4 middle replot](results/fig4_mid.png)

## What the strategies do (from the released code)
- **WAV** (`al_utils.select_and_collect_consistency_data`): for each pool state, an action-free model predicts the next state. A sparse inverse
  model infers the action that would produce it. The current world model predicts the outcome of that action. WAV acquires the transitions where
  the world model's prediction disagrees most with the action-free prediction. Its inverse model is also fine tuned on the acquired data each round.
- **Oracle (`Hard-Oracle`)**: acquires the pool transitions with the highest *true* world model loss, so it uses the labels. It is an upper reference, not a usable method.
- **Uncertainty**: MC-dropout disagreement of the world model.
- **Progress**: γ-progress. It scores a transition by the drop in its *true* loss between an EMA copy of the world model and the current one (so it uses the pool labels).
  In round 1 it falls back to the true loss, like the Oracle.
- **Random**: uniform. **RLIR**: in the release but not in the paper's figure.
- In the release config, Oracle, Progress and Uncertainty each fill 30% of their picks at random (`*_RANDOM_MIX_RATIO = 0.3`). WAV takes its top scoring transitions only.
  We kept these release settings unchanged.

## Run it

```bash
pip install -r requirements.txt && modal setup      # Python 3.10 / 3.11
python run_all.py --modal                            # 6 strategies x 5 seeds x 5 rounds as parallel Modal CPU containers (~10 min wall, ~$0.25)
python run_all.py                                    # the same, sequentially on one local CPU core (~3 h)
python analyze.py                                    # tables, figure and verdict from the committed logs (seconds)
```
`run_all.py` clones the authors' code at the pinned commit; the checkpoints and data are inside that repository.
**Not copied into this Space:** the authors' code, checkpoints and MiniGrid data. They are public in the repository linked above, and `run_all.py` fetches them at that exact commit. Our code, logs and results are all here.

## What ran, where, and what it cost
- The authors' worker, unchanged, called through `wav_worker.py`. The wrapper only records every acquired pool index in `selection_trace.jsonl`.
- Hardware: Modal single core CPU containers (x86, Python 3.11, torch 2.14.1 CPU). Seed 52 round 1 on Modal vs on a local Apple M2: 2.4433 vs 2.4453 (0.08%).
- Modal apps: dry run ap-6Uxena33Dw0yWTjmDegjg6, seeds 52 and 53 ap-BvxToU4DTzofq9yBcXg7yh, seeds 54 to 56 ap-YGPzPiZhqUR6ImzoT2b4mG.
  30 runs, none failed. Total Modal cost **$0.24**. The authors report 2 to 3 GPU hours per run on an RTX 4090; on CPU each run took about 3 to 8 minutes.

## Deviations (full list: `DEVIATIONS.md`)
- **Test set:** the released test set of 434 transitions. The paper uses 10,368 transitions, so per seed numbers are noisier.
- **Rounds:** the release defaults to 5 rounds averaged over rounds 1 to 5. The paper emphasises round 2 of 3. Both analyses are reported, with (a) as primary.
- **Labels:** the paper's Algorithm 1 executes the inverse model inferred action in the environment. The release instead labels acquired pool transitions
  with a physics oracle applied to the **recorded** action. We checked that the oracle reproduces the recorded next state on 100% of the pool,
  so every strategy gets identical labels for the same transition.
- **RLIR** is release only and reported as extra. It is not part of the verdict.

## Files
| path | what |
|---|---|
| `run_all.py` | one end to end script (Modal or local) |
| `wav_worker.py` | runs the authors' worker and logs the selection trace |
| `modal_app.py` | one Modal CPU container per (strategy, seed) |
| `analyze.py` | both analyses, figure, preregistered verdict rule |
| `NOTES.md`, `PLAN.md`, `DEVIATIONS.md`, `RESULTS.md` | settings, preregistered rule, deviations, writeup |
| `logs/` | every run: results CSV, config, selection trace, worker log; Modal launcher logs including the dry run; the checkpoint report after two seeds |
| `logs/trackio/`, `log_trackio.py` | Trackio project with every run's metrics, replayed from the committed logs (`TRACKIO_DIR=logs/trackio trackio show`) |
| `results.json`, `requirements.lock` | the paper's numbers next to ours in machine-readable form; the full locked dependency set |
| `results/` | tables, `summary.json`, figure |

**Explainer:** EXPLAINER_LINK · **Agent trace:** TRACE_LINK (Claude Code: the full session plus all 10 subagent traces, shared for every project in one dataset; local paths, usernames, emails and tokens removed, nothing else edited).
