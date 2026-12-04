"""R_min for nAUC: mean return of a uniformly random policy, 100 episodes per game (sticky 0.1, same env settings as training)."""
import json
import sys
from pathlib import Path

import numpy as np
from minatar import Environment

GAMES = ["asterix", "breakout", "freeway", "space_invaders"]


def main(out="results/random_baseline.json", n=100, seed=12345):
    res = {}
    for g in GAMES:
        env = Environment(g, sticky_action_prob=0.1)
        env.seed(seed)
        rng = np.random.default_rng(seed)
        rets = []
        for _ in range(n):
            env.reset()
            done, ret = False, 0.0
            while not done:
                r, done = env.act(int(rng.integers(env.num_actions())))
                ret += r
            rets.append(ret)
        res[g] = {"mean": float(np.mean(rets)), "sd": float(np.std(rets, ddof=1)), "n": n}
        print(g, res[g], flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
