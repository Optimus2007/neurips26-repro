# PLAN: arXiv 2605.07278 (RC-aux), Table 2: same-checkpoint planner gating off vs on, TwoRoom

Written 2026-12-04 BEFORE the main runs. Seen beforehand: one smoke run, test group 0 with gating OFF = 94.0% (47/50), on MPS.
No gating-ON result and no validation result had been seen.

## Experiment (evaluation only, no training)
- Checkpoint: released `tworoom_rcaux/rcaux_tworoom` (SHA-256 verified). Planner settings exactly as `config/eval/tworoom.yaml` + `solver/cem.yaml`
  (CEM 300 samples, 30 iters, top-k 30, horizon 5, receding 5, action block 5, budget 50, goal offset 25, solver seed 42).
- Test set: 5 fixed groups × 50 episodes from the authors' `tools/generate_eval_row_groups.py`, seeds 42–46 (`groups/test/`).
  Off and on use the identical 250 start/goal pairs and the identical solver seed → paired per episode.
- Success: the real environment's success flag from `World.evaluate_from_dataset`, never the planner cost.
- Gating off: `use_reachability_cost=False` (bitwise identical cost to λ=0, verified in NOTES.md).
- λ selection: λ ∈ {0, 0.35, 0.85} on 2 validation groups × 50 episodes (`groups/val/`, seeds 1000–1001), sampled with the same rule but
  excluding every episode used by any test group. Criterion: highest validation success over the 100 episodes; ties go to the SMALLER λ.
  λ = 0 is the gating-off run on the validation groups. The selected λ is then frozen for the test groups.
- Device: Apple M2 GPU (MPS), float32 inputs (MPS has no float64); CUDA was the authors' device. Modal T4 is blocked on this account.

## Runs (in order)
1. Validation: off, λ=0.35, λ=0.85 on val_00 and val_01 (6 runs).
2. Test, gating off: groups 0–4 (5 runs). Group 0 doubles as a determinism check against the smoke run (per-episode comparison).
3. Test, gating on at the selected λ: groups 0–4 (5 runs).
4. Labeled extra (not the primary test): the other non-zero λ on groups 0–4 (5 runs), so both 0.35 (paper's value) and 0.85
   (the value pickled in the checkpoint and used in the GitHub README) are reported.
Reacher: only if time remains after these 21 runs (needs its own 3+ GB dataset); not part of this verdict.

## Pre-declared verdict rule (TwoRoom, primary = selected λ, 250 paired test episodes)
Gain G = success(on) − success(off), percentage points. Paper: +4.8 (93.2 → 98.0).
Uncertainty: exact two-sided McNemar test on discordant pairs; 95% CI for G from a paired bootstrap over the 250 episodes (10,000 resamples).
- **verified** if G ≥ +2.4 pts (at least half the paper's gain) AND the McNemar p < 0.05 AND on ≥ off in at least 4 of 5 groups.
- **falsified** if the upper end of the 95% CI for G is below +2.4 pts (the data exclude even half the claimed gain), or if validation
  selects λ = 0 (the procedure the claim describes then gives no gain by construction; λ = 0.35 test results are still reported).
- **inconclusive** otherwise (e.g. a positive gain that the 250 episodes cannot separate from zero).
Also reported, not part of the rule: off and on levels vs the paper's 93.2 / 98.0, group means ± sample SD (the paper's convention),
per-group tables, discordant-pair counts, and the λ = 0.35 / 0.85 results.

## What this can and cannot establish
Can: whether the released checkpoint + released planner reproduce the same-checkpoint gating gain on TwoRoom under the paper's protocol.
Cannot: anything about Reacher (not run unless time allows), training seeds (one released checkpoint), or the paper's own unreleased
test groups and validation episodes (regenerated here with the authors' tool and default seeds).

## Compute and cost
Measured: 9.5 min per 50-episode group on MPS, 1.5 GB RAM. 21 runs ≈ 3.3 h locally, $0. Modal used only for the failed attempts (~$0.01).
