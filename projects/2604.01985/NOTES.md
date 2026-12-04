# NOTES: arXiv 2604.01985, "World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry"

Paper read: arXiv HTML v2 (29 May 2026), Sections 1–4.1.2 verbatim; Appendix E only via summary (marked below).
Claim card: `claim_card.json` (Figure 4, middle panel).
Author code: https://github.com/world-action-verifier/wav_minigrid @ `3c8c16ba14a4afbbdfb44fb8f9908b12973e9fa3` (16 Nov 2026).
Checkpoints and data ship inside the repo (`checkpoints/*.pth`, `data/*.npz`, ~10 MB).

## Claim tested
Fig. 4 (middle): WAV-guided acquisition gives lower held-out world-model prediction error than Random, Uncertainty and Progress at the
same labeled budget, with Oracle as an upper-bound reference. §4.1.2: "our method and the Oracle achieve the best performance in terms of
prediction error", "focusing on the second round where differences are most pronounced". Averaged over 5 seeds. No numbers in the text.

## Settings: paper vs release
| setting | paper (§4.1.2 / App. E) | release (`src/wav_minigrid/config.py` `WM_ACTIVE_LEARNING`) |
|---|---|---|
| base labeled set | 200 uniformly sampled transitions | `random_selected_data.npz`: 200 transitions; base WM `pretrained_base_world_model.pth`, IDM `pretrained_inverse_model_for_active_learning.pth` |
| rounds | **3**, report **round 2** | `NUM_ROUNDS = 5`, report mean over rounds 1–5 |
| per-round budget | 100 | `ADD_COUNT_FIRST_ROUND = ADD_COUNT_PER_ROUND = 100` |
| seeds | 5 | `SEEDS = 52..56` |
| strategies | Random, Uncertainty, Progress, Oracle, WAV | Random, Hard-Oracle, Uncertainty, Progress, **RLIR**, WAV |
| pool | "unlabeled candidate set of 20k sequences"; App. E.2.2 (summary): 28,273 transitions | `..._data_pool.npz`: 28,035 transitions |
| test set | App. E.2.2 (summary): action-balanced, 10,368 transitions | `..._policy_test_set_for_active_learning.npz`: **434** transitions |
| WM training | not stated | 300 epochs / round, Adam lr 1e-4, batch 64, base data included (`USE_BASE_DATA`), partial freezing (`freeze_model_for_active_learning`) |
| WAV IDM update | not stated | 50 epochs / round on base + collected data |
| metric | "prediction error" (Eq. 1, ℓ unspecified for MiniGrid) | `evaluate()`: per-sample mean over grid cells of CE(obj)+CE(col)+CE(state), plus 10 × (MSE carried_col + MSE carried_obj); logged as `Test_MSE` |
| compute | App. E.1 (summary): 1× RTX 4090; claim card says ~2–3 GPU-h; summary of paper text says 22–33 GPU-h | measured: ~40 s for one Random round on 1 CPU thread (M2) |

## Mismatches
1. **Rounds and reporting.** Paper: 3 rounds, round 2 emphasised. Release: 5 rounds averaged over 1–5. Both analyses will be reported, labeled.
2. **Metric name.** `Test_MSE` is grid cross-entropy + 10× carried-state squared error, not MSE. The paper's MiniGrid ℓ is not stated, so the
   "normalisation" cannot be recovered from the text; the figure has no readable numbers to compare against anyway (comparison is by ranking).
3. **Test set size.** Paper: 10,368 action-balanced transitions (summary). Release: 434.
4. **Label source asymmetry.** With `CONSISTENCY_MODE="oracle"`, WAV's acquired transitions are labeled by `MiniGridPhysicsOracle.step()`
   (a hand-written simulator, `box_toggle_mode="deposit"`) applied to the **recorded** pool action. The other strategies use the pool's
   recorded next state. The paper's Algorithm 1 instead executes the **IDM-inferred** action in the real environment.
   **Checked:** the physics oracle reproduces the recorded next state (grid + carried) on all 28,035 pool transitions (100.00%, every action),
   so this label-source difference has no effect here. The executed action is the recorded one, not the IDM-inferred one as in Algorithm 1.
5. **Extra baseline.** RLIR is in the release but not in the paper's MiniGrid figure. It will be run and reported separately.
6. **Pool size.** "20k sequences" (§4.1) vs 28,273 (App. E) vs 28,035 (release).
7. **Compute.** Card: 2–3 GPU-h per full run; appendix summary: 22–33 GPU-h. Measured cost here is far below both.
