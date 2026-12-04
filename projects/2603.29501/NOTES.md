# NOTES: arXiv 2603.29501, "Target-Aligned Reinforcement Learning" (TA-DQN on MinAtar)

Paper read: arXiv HTML v3 (06 Nov 2026), verbatim. Claim card: `claim_card.json` (Table 6, top block).
**No official code.** Implemented from the paper in `ta_dqn.py` (single file, CleanRL style).

## Claim tested
Table 6 top block (nAUC, higher is better):
| | Asterix | Breakout | Freeway | SpaceInv. | Mean |
|---|---|---|---|---|---|
| DQN (m=32) | 0.090 | 0.368 | 0.482 | 0.227 | 0.292 |
| DQN (2m=64) | 0.096 | 0.443 | 0.530 | 0.290 | 0.340 |
| TA-DQN (m+b=64 → top 32) | 0.272 | 0.474 | 0.631 | 0.304 | 0.420 |
No ± or seed spread reported.

## Method as specified (Sec. 2–3.4, Eqs. 4–7, Algorithm 1)
- δ̄ = r + γ(1−d)·max Q(s′; θ̄) − Q(s,a; θ) (offline/target net); δ = r + γ(1−d)·max Q(s′; θ) − Q(s,a; θ) (online net).
- A_base = |δ| / (|δ| + |δ − δ̄| + 1e-8); A = 1 if δ·δ̄ > 0 and |δ| ≥ |δ̄|, else A_base.
- Sample m+b = 64, keep TopK_m (m = 32) by A; loss = (1/m)·Σ (Q̄_target − Q(s,a;θ))² over the kept set (offline target). No importance weights.
- `ta_dqn.py` implements exactly this; unit test of the App. I.1 properties passes (A = 1 at δ = δ̄ ≠ 0; A < 1 if δδ̄ ≤ 0 or |δ| < |δ̄|).

## Hyperparameters
| setting | paper (App. C, Table 2 "DQN on MinAtar") | used | source if not in paper |
|---|---|---|---|
| steps | 2M timesteps | 2,000,000 env steps | |
| lr / optimizer | 2.5e-4, RMSprop | RMSprop lr 2.5e-4, alpha 0.95, centered, eps 0.01 | RMSprop internals not stated → MinAtar `examples/dqn.py` (alpha 0.95, centered, eps 0.01); its batch/buffer/target/start/lr equal the paper's table and its 100k-frame ε decay equals 5% of 2M |
| buffer | 1e5 | 100,000 | |
| batch m | 32 | 32 (DQN, TA-DQN kept), 64 (DQN 2m) | |
| learning starts | 5,000 | 5,000 env steps | units not stated |
| discount | 0.99 | 0.99 | |
| target update | 1,000 | every 1,000 env steps (hard copy) | units not stated |
| exploration | 1.0 → 0.01, fraction 0.05 | linear over 5% of 2M = 100k steps | schedule shape not stated |
| network | "standard architecture of Mnih et al. (2015)" | MinAtar reference net: conv 16×3×3 → FC 128 → Q | the Nature CNN does not fit 10×10 inputs (8×8 stride-4 conv) |
| loss | squared error (Algorithm 1) | MSE for all three arms | MinAtar `examples/dqn.py` uses Huber (smooth L1); paper's Algorithm 1 says squared → followed the paper |
| train frequency | not stated (Algorithm 1 loop implies every step) | 1 update / env step | |
| gradient clipping | not stated | none | |
| sticky actions | not stated | 0.1 (MinAtar default) | |
| action set | not stated | full 6-action set (MinAtar default) | |
| MinAtar version | not stated | minatar 1.0.15 | |
| evaluation | 100 evenly spaced evaluations, 5 full episodes each | every 20k steps, 5 episodes | |
| eval ε | not stated for MinAtar (Atari: 0.001) | 0.001 | Atari value reused |
| seeds | 5 | 0–4 | |

## nAUC (App. E, Eq. 9) and its ambiguities
nAUC = (1/T)·Σ_t max(0, (R_t − R_min)/(R_max − R_min)), T = number of evaluation checkpoints (100).
- R_t: App. E says "mean evaluation return"; Fig. 5 caption says "median over five seeds". Main: **median over seeds**; mean reported too.
- R_min: "environment-specific random baseline" (values not given) → measured here: random policy, 100 episodes per game.
- R_max: "maximum return achieved across all compared algorithms" / "across all runs in this table" (Table 6 includes 16 other
  ablation rows we do not run). Here: max over the three arms' median curves. **Absolute nAUC values are therefore not comparable
  to Table 6**; comparisons between arms are. Raw return curves are reported as well.
- Smoothing ("smoothed over 10 evaluations" in captions): not applied to nAUC (not stated); plots show smoothed curves.

## Mismatches / unspecified (summary)
1. No official code. 2. Network not specified for MinAtar (Atari net cited). 3. Optimizer internals, loss for baselines, train frequency,
units of learning-starts / target interval, ε schedule shape, sticky actions, eval ε: not stated. 4. nAUC: mean vs median, and the
normalization reference set, are described three different ways. 5. Hyperparameters "set to recommendations published within
Zhang et al. [2025]" (Beta-DQN); not cross-checked.
