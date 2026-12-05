### (a) Paper-faithful: loss after round 2 (5 seeds; lower is better)

| strategy | mean ± SD | per seed | WAV wins (paired) |
|---|---|---|---|
| Random | 1.356 ± 0.335 | 1.885, 1.117, 1.101, 1.186, 1.490 | 4/5 |
| Uncertainty | 1.129 ± 0.082 | 1.072, 1.108, 1.037, 1.228, 1.200 | 3/5 |
| Progress | 1.182 ± 0.157 | 0.993, 1.217, 1.283, 1.366, 1.048 | 3/5 |
| Hard-Oracle | 0.999 ± 0.072 | 0.892, 1.026, 0.960, 1.069, 1.047 | 1/5 |
| RLIR | 1.279 ± 0.159 | 1.371, 1.282, 1.388, 1.350, 1.004 | 4/5 |
| WAV | 1.098 ± 0.096 | 1.070, 0.976, 1.069, 1.236, 1.137 | — |

### (b) Release-default: mean loss over rounds 1–5 (5 seeds; lower is better)

| strategy | mean ± SD | per seed | WAV wins (paired) |
|---|---|---|---|
| Random | 1.218 ± 0.178 | 1.441, 1.116, 1.020, 1.145, 1.368 | 5/5 |
| Uncertainty | 1.024 ± 0.046 | 1.014, 0.965, 1.005, 1.045, 1.089 | 5/5 |
| Progress | 0.989 ± 0.070 | 0.905, 0.983, 1.002, 1.096, 0.959 | 5/5 |
| Hard-Oracle | 0.874 ± 0.046 | 0.802, 0.862, 0.892, 0.922, 0.893 | 0/5 |
| RLIR | 1.077 ± 0.079 | 1.159, 1.059, 1.129, 1.084, 0.953 | 5/5 |
| WAV | 0.917 ± 0.027 | 0.891, 0.899, 0.903, 0.946, 0.945 | — |

**Verdict: inconclusive** (WAV not consistently ahead of every baseline)
