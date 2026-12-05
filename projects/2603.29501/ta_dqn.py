"""DQN vs DQN(2m) vs TA-DQN on MinAtar (arXiv 2603.29501, Table 6 top block). Single file, CleanRL-style.

The three arms share every line of code except the minibatch rule:
  dqn    : sample m = 32 transitions, update on all 32
  dqn2m  : sample 2m = 64 transitions, update on all 64            (matched forward passes)
  tadqn  : sample m + b = 64 transitions, keep the m = 32 with the highest target alignment A_t, update on those
  randsub: DIAGNOSTIC CONTROL (not in the paper): sample 64, keep a uniformly random 32, update on those.
           Same sampling and forward passes as tadqn; isolates "alignment ranking" from "discard half of a 64-batch".

Target alignment (paper Sec. 3.3, Eqs. 6-7, Algorithm 1):
  delta_bar = r + gamma (1-d) max_a Q(s', a; theta_bar) - Q(s, a; theta)   (offline / target-network error)
  delta     = r + gamma (1-d) max_a Q(s', a; theta)     - Q(s, a; theta)   (online error)
  A_base    = |delta| / (|delta| + |delta - delta_bar| + 1e-8)
  A         = 1 if delta * delta_bar > 0 and |delta| >= |delta_bar| else A_base
Loss (all arms, Algorithm 1): mean over the used minibatch of (Q_bar_target - Q(s, a; theta))^2.

Usage: python ta_dqn.py --game asterix --arm tadqn --seed 0 --steps 2000000 --out runs/asterix_tadqn_s0
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment


class QNet(nn.Module):
    """MinAtar reference network (Young & Tian, 2019): one 3x3 conv with 16 channels, a 128-unit hidden layer."""

    def __init__(self, in_ch, n_actions):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 16, kernel_size=3, stride=1)
        self.fc = nn.Linear(16 * 8 * 8, 128)
        self.out = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.relu(self.fc(x.flatten(1)))
        return self.out(x)


class Replay:
    def __init__(self, cap, obs_shape):
        self.cap, self.i, self.n = cap, 0, 0
        self.s = np.zeros((cap, *obs_shape), dtype=np.bool_)
        self.s2 = np.zeros((cap, *obs_shape), dtype=np.bool_)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.d[self.i] = s, a, r, s2, d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, k, rng):
        idx = rng.integers(0, self.n, size=k)
        t = lambda x: torch.from_numpy(x[idx])
        return t(self.s).float(), t(self.a), t(self.r), t(self.s2).float(), t(self.d)


def to_chw(state):
    return np.ascontiguousarray(np.moveaxis(state, 2, 0))


def alignment(delta, delta_bar, eps=1e-8):
    a_base = delta.abs() / (delta.abs() + (delta - delta_bar).abs() + eps)
    full = (delta * delta_bar > 0) & (delta.abs() >= delta_bar.abs())
    return torch.where(full, torch.ones_like(a_base), a_base)


def evaluate(q, game, n_episodes, eps_eval, seed, sticky, max_steps):
    env = Environment(game, sticky_action_prob=sticky)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    n_act = env.num_actions()
    rets = []
    for _ in range(n_episodes):
        env.reset()
        ret, done, t = 0.0, False, 0
        while not done and t < max_steps:
            if rng.random() < eps_eval:
                a = int(rng.integers(n_act))
            else:
                with torch.no_grad():
                    s = torch.from_numpy(to_chw(env.state())).float().unsqueeze(0)
                    a = int(q(s).argmax(1).item())
            r, done = env.act(a)
            ret += r
            t += 1
        rets.append(ret)
    return float(np.mean(rets)), rets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=["asterix", "breakout", "freeway", "space_invaders"])
    ap.add_argument("--arm", required=True, choices=["dqn", "dqn2m", "tadqn", "randsub"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--out", required=True)
    # Paper App. C, Table 2 (DQN on MinAtar)
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--learning-starts", type=int, default=5_000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--target-update", type=int, default=1_000)
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-final", type=float, default=0.01)
    ap.add_argument("--eps-fraction", type=float, default=0.05)
    # Not stated in the paper: documented defaults (see NOTES.md)
    ap.add_argument("--train-freq", type=int, default=1)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--n-evals", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--eps-eval", type=float, default=0.001)
    ap.add_argument("--eval-max-steps", type=int, default=10_000)
    ap.add_argument("--threads", type=int, default=1)
    # cross-check options (defaults = the main runs: squared loss, no clipping)
    ap.add_argument("--loss", choices=["mse", "huber"], default="mse")
    ap.add_argument("--max-grad-norm", type=float, default=0.0, help="0 = no clipping")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    env = Environment(args.game, sticky_action_prob=args.sticky)
    env.seed(args.seed)
    n_act = env.num_actions()
    obs_shape = to_chw(env.state()).shape
    q = QNet(obs_shape[0], n_act)
    q_tgt = QNet(obs_shape[0], n_act)
    q_tgt.load_state_dict(q.state_dict())
    # RMSprop settings of the MinAtar reference DQN (Young & Tian 2019); the paper states only "RMSprop", lr 2.5e-4
    opt = torch.optim.RMSprop(q.parameters(), lr=args.lr, alpha=0.95, centered=True, eps=0.01)
    rb = Replay(args.buffer, obs_shape)

    sample_k = args.m if args.arm == "dqn" else 2 * args.m
    lossf = F.mse_loss if args.loss == "mse" else F.smooth_l1_loss
    eval_every = args.steps // args.n_evals
    eps_steps = int(args.eps_fraction * args.steps)

    f_eval = (out / "eval.csv").open("w", newline="")
    w_eval = csv.writer(f_eval)
    w_eval.writerow(["step", "eval_mean_return", "eval_returns", "elapsed_s"])
    f_ep = (out / "train_episodes.csv").open("w", newline="")
    w_ep = csv.writer(f_ep)
    w_ep.writerow(["step", "episode_return"])
    f_upd = (out / "update_stats.csv").open("w", newline="")
    w_upd = csv.writer(f_upd)
    w_upd.writerow(["step", "loss", "mean_align_all", "mean_align_kept", "frac_full_align_all"])

    env.reset()
    s = to_chw(env.state())
    ep_ret = 0.0
    t0 = time.time()
    upd_acc = []
    for step in range(1, args.steps + 1):
        eps = max(args.eps_final, args.eps_start - (args.eps_start - args.eps_final) * step / eps_steps)
        if rng.random() < eps:
            a = int(rng.integers(n_act))
        else:
            with torch.no_grad():
                a = int(q(torch.from_numpy(s).float().unsqueeze(0)).argmax(1).item())
        r, done = env.act(a)
        s2 = to_chw(env.state())
        rb.add(s, a, r, s2, float(done))
        ep_ret += r
        s = s2
        if done:
            w_ep.writerow([step, ep_ret])
            env.reset()
            s = to_chw(env.state())
            ep_ret = 0.0

        if step > args.learning_starts and step % args.train_freq == 0:
            bs, ba, br, bs2, bd = rb.sample(sample_k, rng)
            with torch.no_grad():
                q_off_next = q_tgt(bs2).max(1).values
                target_off = br + args.gamma * (1.0 - bd) * q_off_next
            q_sa = q(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            if args.arm in ("tadqn", "randsub"):
                with torch.no_grad():
                    q_on_next = q(bs2).max(1).values
                    target_on = br + args.gamma * (1.0 - bd) * q_on_next
                    delta = target_on - q_sa.detach()
                    delta_bar = target_off - q_sa.detach()
                    align = alignment(delta, delta_bar)
                    if args.arm == "tadqn":
                        keep = torch.topk(align, args.m).indices
                    else:  # randsub: random m of the 2m, drawn from the run's own numpy RNG
                        keep = torch.from_numpy(rng.choice(2 * args.m, size=args.m, replace=False))
                loss = lossf(q_sa[keep], target_off[keep])
                upd_acc.append((loss.item(), align.mean().item(), align[keep].mean().item(),
                                (align == 1).float().mean().item()))
            else:
                loss = lossf(q_sa, target_off)
                upd_acc.append((loss.item(), float("nan"), float("nan"), float("nan")))
            opt.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(q.parameters(), args.max_grad_norm)
            opt.step()

        if step % args.target_update == 0:
            q_tgt.load_state_dict(q.state_dict())

        if step % eval_every == 0:
            mean_ret, rets = evaluate(q, args.game, args.eval_episodes, args.eps_eval,
                                      seed=10_000 + args.seed * 1000 + step // eval_every,
                                      sticky=args.sticky, max_steps=args.eval_max_steps)
            w_eval.writerow([step, mean_ret, json.dumps(rets), round(time.time() - t0, 1)])
            f_eval.flush()
            f_ep.flush()
            if upd_acc:
                w_upd.writerow([step, *np.nanmean(np.array(upd_acc), axis=0).tolist()])
                f_upd.flush()
                upd_acc = []
            print(f"[{args.game} {args.arm} s{args.seed}] step {step} eval {mean_ret:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    for f in (f_eval, f_ep, f_upd):
        f.close()
    (out / "done.json").write_text(json.dumps({"seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
