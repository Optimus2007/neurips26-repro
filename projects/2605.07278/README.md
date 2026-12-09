---
title: RC-aux planner gating, TwoRoom (arXiv 2605.07278)
emoji: 🧭
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
tags:
  - neurips2026-repro
  - paper-2605.07278
  - world-models
  - planning
  - model-based-rl
---

# RC-aux (arXiv 2605.07278): Table 2, same checkpoint, planner gating off vs on (TwoRoom)

**Paper:** *Predictive but Not Plannable: RC-aux for Latent World Models* · [arXiv 2605.07278](https://arxiv.org/abs/2605.07278) ·
code [Guang000/RC-aux @ cbdf378](https://github.com/Guang000/RC-aux/tree/cbdf3786b149df8145d6c7314f32f460d43c9695) ·
checkpoint [biubiu116/RC-aux @ 1cb0e60](https://huggingface.co/biubiu116/RC-aux/tree/1cb0e604f348191afb1393d63769d752d6b0881d)

**Claim (claim card):** with a fixed RC-aux-trained model, adding validation-selected reachability gating to the latent planner improves
success over the same model with gating disabled. Table 2, TwoRoom: 93.2% → 98.0% (+4.8 points).

**Verdict: inconclusive** under the preregistered rule (`PLAN.md`). Gating on matches the paper (97.6% vs 98.0%) and is never worse in any of
the 5 groups. But our gating off baseline is already 95.6% (paper 93.2%), so the gain is +2.0 points with a 95% CI of [0.0, +4.0]
and McNemar p = 0.125. That is below the +2.4 needed for "verified" and not low enough for "falsified". The CI excludes the paper's +4.8.


## Paper vs this reproduction

| setting | paper | ours: mean ± SD over 5 groups of 50 episodes | per group |
|---|---|---|---|
| gating off | 93.2 | 95.6 ± 1.7 | 94, 96, 96, 98, 94 |
| gating on, λ = 0.35 (selected on validation) | 98.0 ± 1.4 | 97.6 ± 1.7 | 96, 96, 98, 98, 100 |
| gating on, λ = 0.85 (extra; the value pickled in the checkpoint) | n/a | 97.6 ± 1.7 | 96, 96, 98, 98, 100 |
| **gain, λ = 0.35** | **+4.8** | **+2.0**, 95% bootstrap CI [+0.0, +4.0] | on ≥ off in 5/5 groups |

Paired over the same 250 episodes: 6 episodes succeed only with gating, 1 only without (McNemar exact p = 0.125).
λ selection on 100 validation episodes disjoint from all test episodes: λ = 0 → 91%, 0.35 → 97%, 0.85 → 97%. Ties go to the smaller λ, so 0.35 (the paper's value).

![Table 2 replot](results/fig_table2_tworoom.png)

## How it was run
- The authors' evaluation logic (`rcaux_eval.py` is a copy of their `eval.py`, with the device made configurable, the gating set explicitly, and per episode JSON output).
  Planner: CEM, 300 samples, 30 iterations, keeping the top 30. Success is judged by the real environment (`World.evaluate_from_dataset`), not by the model.
- Test groups: 5 × 50 episodes from the authors' group tool (seeds 42 to 46). The paper's own groups are not released. Validation: 2 × 50 episodes (seeds 1000 and 1001),
  excluding every test episode.
- Checks: λ = 0 gives bitwise the same outcomes as gating off. Group 0 (off) gave identical per episode outcomes in two separate runs.
  Checkpoint SHA-256 verified. 18.710 M parameters, as in the paper.
- Hardware: Apple M2 GPU (MPS), local, about 10.4 min per group of 50 episodes, 21 group runs. Cost: $0 compute (the attempted Modal T4 runs failed
  because the account had no payment method; their logs are kept in `logs/modal/`).

## Mismatches between paper, release and checkpoint (details in `NOTES.md`)
1. **λ:** the paper and model card say 0.35; the GitHub README example uses 0.85; **the pickled checkpoint defaults to 0.85**. We always set λ explicitly.
2. **Eq. 24 horizon/index:** the paper maximises over intermediate steps k = 1…H−1 with budget H−k; the code includes the terminal step, with budget H−k+1. We used the code as released.
3. **Floor m:** not given in the paper; 0.05 in the code.
4. **The off number:** Table 2's 93.2 equals the λ = 0 row of Table 3. Per group off values and per episode outcomes are not released.
5. **Versions:** requirements are unpinned. stable-worldmodel 0.1.x lacks the needed API and transformers ≥ 5.20 cannot load the checkpoint, so we pinned 0.0.6 and 5.5.4 (both older than the checkpoint).

## Deviations (full list: `DEVIATIONS.md`)
- Apple MPS instead of CUDA (float64 inputs cast to float32 because MPS has no float64).
- Our own test and validation episodes (the paper's are unreleased).
- **Data not in this Space:** the TwoRoom dataset (12.8 GB) and the RC-aux checkpoint are the authors' public releases. They are too large to copy here, so `run_all.py` downloads them and checks the checkpoint's SHA-256. Code, logs and results are all included.
- **TwoRoom only.** Reacher (+6.0 points in the paper) is not tested: its dataset is a 23.8 GB download.

## Run it
```bash
pip install -r requirements.txt     # Python 3.10
python run_all.py                    # downloads code, checkpoint (checksum verified), the 12.8 GB TwoRoom dataset; ~3.5 h on an M2 GPU, faster on CUDA
python analyze.py                    # tables, figure and verdict from the committed logs (seconds)
```

## Files
| path | what |
|---|---|
| `run_all.py` | one end to end script |
| `rcaux_eval.py`, `run_sweep.py`, `make_val_groups.py` | evaluation, resumable sweep (validation → freeze λ → test), validation groups |
| `analyze.py` | paired tests, bootstrap, figure, preregistered verdict |
| `groups/` | the exact test and validation episode indices |
| `NOTES.md`, `PLAN.md`, `DEVIATIONS.md`, `RESULTS.md` | settings and mismatches, preregistered rule, deviations, writeup |
| `logs/` | every run (per episode JSON + log), λ selection, smoke runs including the two failed attempts, failed Modal attempts |
| `logs/trackio/`, `log_trackio.py` | Trackio project with every run's metrics, replayed from the committed logs (`TRACKIO_DIR=logs/trackio trackio show`) |
| `results.json`, `requirements.lock` | the paper's numbers next to ours in machine-readable form; the full locked dependency set |
| `results/` | tables, `summary.json`, figure |

**Agent trace:** TRACE_LINK (Claude Code: the full session plus all 10 subagent traces, shared for every project in one dataset; local paths, usernames, emails and tokens removed, nothing else edited).
