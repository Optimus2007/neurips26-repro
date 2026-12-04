"""Make lambda-selection validation groups that share NO episode with the fixed test groups.

Same valid-start rule and sampler as the authors' tools/generate_eval_row_groups.py, but rows from any episode
used in groups/test/*.json (and in earlier validation groups) are removed before sampling.
Usage: python make_val_groups.py --num-groups 2 --seed-start 1000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "RC-aux"))
from hydra import compose, initialize_config_dir  # noqa: E402
from eval import get_dataset, get_episodes_length  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-groups", type=int, default=2)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--cache-dir", default=str(HERE / "stablewm_home"))
    ap.add_argument("--out-dir", default=str(HERE / "groups" / "val"))
    args = ap.parse_args()

    with initialize_config_dir(version_base=None, config_dir=str(HERE / "third_party/RC-aux/config/eval")):
        cfg = compose(config_name="tworoom.yaml", overrides=[f"+cache_dir={args.cache_dir}"])
    ds = get_dataset(cfg, cfg.eval.dataset_name)
    col = "episode_idx" if "episode_idx" in ds.column_names else "ep_idx"
    ep_col = ds.get_col_data(col)
    ep_ids, _ = np.unique(ep_col, return_index=True)
    lens = get_episodes_length(ds, ep_ids)
    max_start = dict(zip(ep_ids, lens - cfg.eval.goal_offset_steps - 1))
    valid = np.nonzero(ds.get_col_data("step_idx") <= np.array([max_start[e] for e in ep_col]))[0]

    used_eps = set()
    for f in sorted((HERE / "groups" / "test").glob("group_*.json")):
        rows = json.loads(f.read_text())["row_indices"]
        used_eps |= set(ep_col[rows].tolist())
    n_test_eps = len(used_eps)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_groups):
        seed = args.seed_start + i
        cand = valid[~np.isin(ep_col[valid], list(used_eps))]
        g = np.random.default_rng(seed)
        rows = np.sort(g.choice(cand, size=cfg.eval.num_eval, replace=False))
        eps = set(ep_col[rows].tolist())
        assert not (eps & used_eps)
        used_eps |= eps
        payload = {"seed": seed, "num_eval": int(cfg.eval.num_eval), "candidates": int(len(cand)),
                   "excluded_test_episodes": n_test_eps, "row_indices": rows.tolist()}
        (out / f"val_{i:02d}.json").write_text(json.dumps(payload, indent=2))
        print(f"val_{i:02d}: seed={seed} candidates={len(cand)} episodes={len(eps)}")


if __name__ == "__main__":
    main()
