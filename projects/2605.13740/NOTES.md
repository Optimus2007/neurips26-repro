# NOTES: arXiv 2605.13740, "Learning POMDP World Models from Observations with Language-Model Priors" (Pinductor)

Paper read: arXiv HTML v2 (04 Nov 2026), nearly all verbatim (prompt listings in App. I via summary only).
Claim card: `claim_card.json` (Table 3). Author code: https://github.com/atomresearch/pinductor @ `1d4e6ac2824714a2fbbd6d6526b5939fa7b7a1a5`.

## Claim tested (reduced scope, labeled)
Table 3, reward (win%): Pinductor vs POMDP Coder: Four rooms **.433 (80) vs .280 (60)** (Pinductor ahead); Unlock **.357 (53) vs .401 (70)**
(Pinductor behind). Full table also: Empty .922/.922, Corners .582/.601, Lava .594/.599 (not run here). The paper says the differences
are "small relative to the variability across environments and seeds" and the claim is the trade-off pattern, not superiority.

## Settings
| setting | paper | release |
|---|---|---|
| LLM | "Qwen 3.6 Plus" for both methods (§5.1), via OpenRouter | `PAPER_LLM_MODEL` default `qwen/qwen3.6-plus` (`uncertain_worms/utils.py:195`) |
| LLM availability now | | `qwen/qwen3.6-plus` live on OpenRouter ($0.325 / $1.95 per M tokens in/out); **same model ID** |
| sampling | temperature etc. not stated | from configs / code (`llm_temperature`), unchanged |
| seeds × episodes | 10 seeds × 3 evaluation episodes | runner E1: `--seeds 0..9`, 3 ep per atom |
| offline data | 10 demonstrations (App. F) | `*_paper_N10.pkl` |
| online episodes | 3 for LLM methods | 3 per atom |
| view | 3×3 partial view | env configs |
| planner | A*-style belief planner, 5,000 expansions; exploration/entropy coeff. 1 (Pinductor), 0 (POMDP Coder) | configs |
| refinement | 5 offline + 5 online attempts, M = 5 candidates, K = 10 particles | `num_model_attempts: 5`, `num_online_model_attempts: 5` |
| win | reward > 0.05 | same rule applied here |
| uncertainty | 95% percentile bootstrap over 10 seed-level means (3 episodes averaged first) | same, computed here |
| compute | Ryzen 7 7800X3D CPU, no GPU; per-run medians: Unlock 90.7 min, Four rooms 51.2 min (Pinductor) | Modal 1-core CPU containers here |
| cost | MiniGrid mean: Pinductor 14 calls, 165k/89k tokens, $0.22; POMDP Coder 6 calls, 58k/47k, $0.10 | |

## Mismatches / caveats
1. The provider is not deterministic at a fixed seed (paper H.3: 18/50 identical replays), so per-seed numbers cannot be matched exactly;
   only distributions can be compared.
2. MiniGrid max steps, reward formula and discount are not stated in the paper (taken from the release configs).
3. "Matched interaction budgets" (claim card wording) does not appear in the paper; the budget is 10 demos + 3 online episodes for both LLM methods.
4. OpenRouter routes to whichever provider serves the model; `OPENROUTER_PIN_PROVIDER` is unset in the release (not pinned here either).
5. Runtime on Modal vs the authors' 7800X3D differs; wall-clock includes API latency.
