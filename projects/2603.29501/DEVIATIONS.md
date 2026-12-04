# DEVIATIONS: arXiv 2603.29501 (TA-DQN)

| # | paper / authors | this reproduction | why | effect on the verdict |
|---|---|---|---|---|
| 1 | no code released | own implementation `ta_dqn.py` (single file) | no official code | Unknown implementation details may differ (see NOTES.md list of unstated settings). |
| 2 | network: "Mnih et al. (2015)" | MinAtar reference network (16 conv 3×3, FC 128) | Nature CNN cannot process 10×10 inputs | Same for all arms. |
| 3 | optimizer internals not stated | RMSprop alpha 0.95, centered, eps 0.01 (MinAtar `examples/dqn.py`) | not stated | Same for all arms. |
| 4 | loss: squared (Algorithm 1) | MSE for all arms | follows the paper; MinAtar reference uses Huber | Same for all arms. |
| 5 | nAUC normalisation over all 19 Table 6 rows | R_max over our 3 arms only; R_min = measured random policy | other rows not run | Absolute nAUC not comparable to Table 6; ordering and gaps are. |
| 6 | MacBook Air M3 | Modal 1-core x86 CPU containers | user instruction (parallel, cheaper than local overnight) | None on results. |
| 7 | eval ε not stated for MinAtar | 0.001 (paper's Atari value) | not stated | Same for all arms. |
| 8 | one run per (game, arm, seed) | 11 of 60 main runs were interrupted at 54–98% of 2M steps when I stopped the Modal app (cost control; `ta_dqn.py` has no resume). Rerun from scratch with identical code and seeds (`logs/rerun/`, app ap-xUTFG3qFzOlp9KTeEa92HD); partial curves kept in `logs/main/INTERRUPTED_app_stopped/` | operator error: I stopped the app when the remaining work was ~$0.3, costing a ~$1.4 rerun | None on results (same seeds and code; Modal CPU runs are not bitwise reproducible across preemption restarts anyway). |
| 9 | — | Modal preempted CPU containers 22 times in the main sweep; a preempted run restarts from step 0 with the same seed | Modal platform behaviour | Restarted runs are complete fresh runs; no mixing of partial runs. |
