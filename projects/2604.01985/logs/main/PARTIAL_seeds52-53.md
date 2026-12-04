# WAV partial results: seeds 52-53 only (STOPPED here per instruction; seeds 54-56 not yet run)

Held-out prediction loss (release `Test_MSE` field: grid CE + 10x carried MSE; lower is better), 434-transition test set.
Budget check: every strategy acquired exactly 100 transitions per round, no duplicates (selection_trace.jsonl).

## (a) Paper-faithful: round 2 (200 acquired)
| strategy | seed 52 | seed 53 | mean |
|---|---|---|---|
| Random | 1.885 | 1.117 | 1.501 |
| Uncertainty | 1.072 | 1.108 | 1.090 |
| Progress | 0.993 | 1.217 | 1.105 |
| Hard-Oracle (ref) | 0.892 | 1.026 | 0.959 |
| RLIR (extra) | 1.371 | 1.282 | 1.327 |
| WAV | 1.070 | 0.976 | 1.023 |

## (b) Release-default: mean of rounds 1-5
| strategy | seed 52 | seed 53 | mean |
|---|---|---|---|
| Random | 1.441 | 1.116 | 1.279 |
| Uncertainty | 1.014 | 0.965 | 0.990 |
| Progress | 0.905 | 0.983 | 0.944 |
| Hard-Oracle (ref) | 0.802 | 0.862 | 0.832 |
| RLIR (extra) | 1.159 | 1.059 | 1.109 |
| WAV | 0.891 | 0.899 | 0.895 |

Reading (2 of 5 seeds; no verdict yet): WAV has the lowest mean among non-oracle strategies in both analyses, but in (a) Progress
beats WAV on seed 52 and WAV beats Uncertainty there by only 0.002. The pre-declared rule needs WAV ahead of each baseline in >= 4/5 seeds.
Modal: ap-BvxToU4DTzofq9yBcXg7yh, 76 container-minutes on 1-core CPU containers, ~$0.08.
