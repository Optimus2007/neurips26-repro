### Literal Algorithm 1 loop (main runs): update every step, squared loss, no clipping

| arm | raw AUC per seed (s0..s4) | mean |
|---|---|---|
| DQN | 25.2, 25.3, 22.1, 22.8, 26.7 | 24.4 |
| DQN (2m) | 26.4, 23.4, 22.9, 20.2, 24.0 | 23.4 |
| TA-DQN | 8.7, 4.9, 11.7, 11.9, 6.1 | 8.7 |
| random 32 of 64 (control) | 24.4, 25.6, 25.9, 27.8, 25.2 | 25.8 |

TA-DQN vs DQN: wins 0/5 seeds, mean difference -15.7, ratio of means 0.36

TA-DQN vs DQN (2m): wins 0/5 seeds, mean difference -14.7, ratio of means 0.37

TA-DQN vs random 32 of 64 (control): wins 0/5 seeds, mean difference -17.1, ratio of means 0.34

### SB3-style loop (cross-check): update every 4 steps, Huber loss, grad-norm clip 10

| arm | raw AUC per seed (s0..s4) | mean |
|---|---|---|
| DQN | 2.6, 4.9, 2.6, 3.7, 3.3 | 3.4 |
| DQN (2m) | 5.2, 3.9, 4.5, 1.5, 6.1 | 4.2 |
| TA-DQN | 16.2, 18.7, 11.0, 16.5, 15.8 | 15.7 |

TA-DQN vs DQN: wins 5/5 seeds, mean difference +12.2, ratio of means 4.58

TA-DQN vs DQN (2m): wins 5/5 seeds, mean difference +11.4, ratio of means 3.69

**Cross-check reading (pre-declared):** reproduces the other team's direction: verdict depends on loop conventions
**Random-subset reading (pre-declared):** alignment ranking itself hurts vs random discarding
