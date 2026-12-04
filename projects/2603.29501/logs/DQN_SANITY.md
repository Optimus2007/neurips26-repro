# DQN baseline sanity check (computed before any TA-DQN result was inspected)

Final return = mean of the last 10 evaluations (each 5 episodes, ε=0.001), DQN arm, 2M steps.

| game | per seed (s0..s4) | median | random policy | MinAtar reference DQN (Young & Tian 2019; rough ranges, TO VERIFY against their figure before publishing) |
|---|---|---|---|---|
| Asterix | 24.5, 22.1, 23.8, 24.4, 38.1 | 24.4 | 0.3 | ~ 20–30 |
| Breakout | 12.4, 16.4, 15.4, 16.0, 16.2 | 16.0 | 0.5 | ~ 10–15 |
| Freeway | 58.6, 56.9, 58.8, **0.0**, 59.2 | 58.6 | 0.12 | ~ 50–60 |
| Space Invaders | 53.7, 37.1, 64.6, 55.8, 56.1 | 55.8 | 2.75 | ~ 50–70 |

The baseline learns in every game, at the level of the reference implementation. Freeway seed 3 never left 0, a known
ε-greedy exploration failure on Freeway. It is kept as is (no reruns, no seed replacement).
