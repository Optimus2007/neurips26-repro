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
