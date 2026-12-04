# NOTES: arXiv 2605.07278, "Predictive but Not Plannable: RC-aux for Latent World Models"

Paper read: arXiv HTML v2 (14 Nov 2026). Claim card: `claim_card.json`.
Author code: https://github.com/Guang000/RC-aux @ `cbdf3786b149df8145d6c7314f32f460d43c9695`
Checkpoint: https://huggingface.co/biubiu116/RC-aux @ `1cb0e604f348191afb1393d63769d752d6b0881d`
(`rcaux/checkpoints/pixel_control/tworoom_rcaux/rcaux_tworoom_object.ckpt`, SHA-256 `56979b87…6099`, matches the release's SHA256SUMS).
Dataset: https://huggingface.co/datasets/quentinll/lewm-tworooms @ `6903a2de048b13819d812da0b4dd661290bc01e4` (`tworoom.tar.zst`, 3.43 GB,
the LeWorldModel TwoRoom dataset; the RC-aux README only says `$STABLEWM_HOME/tworoom.h5`).

## Claim tested
Table 2 (§4.3): with the SAME RC-aux checkpoint, planner gating off vs on. TwoRoom 93.2 → 98.0 (+4.8); Reacher 81.2 → 87.2 (+6.0).
λ_plan picked from {0, 0.35, 0.85} "on validation episodes disjoint from the fixed test groups, then freeze[d]"; Table 7 gives 0.35 for both.

## Planner cost (paper §3.4, Eqs. 21–25 vs `jepa.py` `JEPA.criterion`)
- Paper: C_base = ‖ẑ_{t+H} − z_g‖² (terminal). R(τ) = max_{1≤k<H} R_φ(ẑ_{t+k}, z_g, H−k). C_RC = C_base · max(m, 1 − λ·R). "λ=0 recovers the base planner exactly."
- Code: `step_cost[..., -1]` (terminal, `goal_cost_reduce='terminal'` in the checkpoint), multiplier `(1 − λ·max_k R).clamp_min(0.05)`, `latent_cost_weight=1.0`.
- **Checked numerically:** λ=0 gives a cost bitwise identical to `use_reachability_cost=False` (64 random candidates, max |diff| = 0.0).
  The multiplier is ≤ 1, so gating only DISCOUNTS cost for high predicted reachability (×0.68–0.77 at λ=0.35, ×0.22–0.44 at λ=0.85 on random inputs).

## Exact evaluation settings
| setting | paper (Table 7 / App. C) | release (`config/eval/tworoom.yaml`, `solver/cem.yaml`) |
|---|---|---|
| episodes | 5 fixed groups × 50 | `num_eval: 50`; groups from `tools/generate_eval_row_groups.py`, seeds 42..46 by default |
| CEM | 300 samples, 30 iters, top-k 30 | same (`cem.yaml`), `var_scale 1.0`, `seed: ${seed}` = 42 |
| budget | 50 | `eval_budget: 50` env steps; `max_episode_steps = 2 × budget` |
| goal offset / horizon | 25 | `goal_offset_steps: 25`; `horizon: 5`, `receding_horizon: 5`, `action_block: 5` (5 × 5 = 25 env steps) |
| history | not stated | `history_size: 1` |
| image size | not stated | 224 |
| λ_plan | 0.35 (TwoRoom, Reacher) | see mismatch 1 |
| success | "reaches the specified goal within the task horizon" | `World.evaluate_from_dataset` success flag (stable-worldmodel 0.0.6) |
| hardware | 1× RTX 6000 Ada | eval.py hardcodes `cuda` |

## Mismatches between paper, release and checkpoint
1. **λ_plan.** Paper Table 7, HF model card and `eval_summary.json`: 0.35. GitHub README example: 0.85.
   **The pickled checkpoint itself stores `use_reachability_cost=True, reachability_cost_weight=0.85`**, so a run without an explicit override uses 0.85.
2. **Horizon / index in Eq. 24.** Paper: max over intermediate steps k = 1…H−1 with budget H−k (terminal step excluded).
   Code: max over all predicted steps k = 1…H (terminal included), budget `arange(steps, 0, -1)` = H−k+1. Off by one, and the terminal step is included.
3. **Floor m.** Paper: "small floor", no value. Code: 0.05.
4. **SD convention.** Published 98.0 ± 1.4 = sample SD (ddof=1) of groups [96, 98, 98, 98, 100]. `tools/summarize_group_success.py` uses ddof=0 (would print 1.26).
5. **Gating-off number.** Table 2's 93.2 equals the "RC-aux, λ_plan = 0" row of Table 3 / `results/ablation_results.csv` (93.2 ± 1.1). Per-group off values and raw per-episode outcomes are not released.
6. **Validation episodes.** Number, seeds and selection criterion are not stated anywhere.
7. **Software versions.** `requirements.txt` is unpinned. stable-worldmodel 0.1.x removed `World.evaluate_from_dataset`; transformers ≥ 5.20 cannot unpickle the checkpoint (`ViTEncoder` missing).
   Working pins: stable-worldmodel 0.0.6 (2026-03-16), transformers 5.5.4 (2026-04-13), both before the checkpoint's training date (run name `..._20260422_epoch_1`).
8. **Hardware.** Paper body: RTX 6000 Ada; checklist: "RTX A6000 Ada" (per claim card).
9. Parameter count verified: loaded checkpoint has 18.710 M parameters, matching the paper.
