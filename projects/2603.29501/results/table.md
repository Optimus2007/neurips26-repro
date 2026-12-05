| arm | Asterix | Breakout | Freeway | SpaceInv. | Mean |
|---|---|---|---|---|---|
| DQN: paper | 0.090 | 0.368 | 0.482 | 0.227 | 0.292 |
| DQN: mine | 0.522 | 0.492 | 0.792 | 0.385 | 0.548 |
| DQN (2m): paper | 0.096 | 0.443 | 0.530 | 0.290 | 0.340 |
| DQN (2m): mine | 0.505 | 0.552 | 0.802 | 0.560 | 0.605 |
| TA-DQN: paper | 0.272 | 0.474 | 0.631 | 0.304 | 0.420 |
| TA-DQN: mine | 0.164 | 0.510 | 0.757 | 0.344 | 0.444 |

Paired-seed test on the 4-game mean nAUC (TA-DQN − X), n = 5:
- vs DQN: -0.060 (SD 0.107), 95% CI [-0.193, +0.072], p = 0.275; games won: 1/4
- vs DQN (2m): -0.119 (SD 0.121), 95% CI [-0.270, +0.031], p = 0.0924; games won: 0/4

**Verdict: falsified** (gain within seed spread (mean(D) <= SD(D)/sqrt(5)) for a baseline)

Absolute nAUC values are not comparable to the paper's (different R_max reference set); compare orderings and gaps.
