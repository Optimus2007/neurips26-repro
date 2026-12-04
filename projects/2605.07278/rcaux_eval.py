"""Evaluate the released RC-aux TwoRoom checkpoint with reachability gating off/on, on fixed episode groups.

Follows the authors' eval.py (RC-aux @ cbdf378) line for line, with three changes:
  1. device is configurable (eval.py hardcodes "cuda"),
  2. planner gating is always set explicitly (the pickled checkpoint defaults to use_reachability_cost=True, lambda=0.85),
  3. per-episode environment successes are written to JSON for the paired analysis.
Success comes from the real environment (World.evaluate_from_dataset), never from the planner's cost.

Usage:
  python rcaux_eval.py --rows groups/test/group_00.json --gating off --out logs/runs/test_g00_off.json
  python rcaux_eval.py --rows groups/test/group_00.json --gating on --lam 0.35 --out ...
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTHOR = HERE / "third_party" / "RC-aux"
sys.path.insert(0, str(AUTHOR))
os.environ.setdefault("MUJOCO_GL", "egl" if platform.system() == "Linux" else "glfw")

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from sklearn import preprocessing  # noqa: E402
import stable_worldmodel as swm  # noqa: E402

from eval import get_dataset, get_episodes_length, img_transform, load_row_indices  # noqa: E402  (author code)


def build_cfg(config_name, overrides):
    with initialize_config_dir(version_base=None, config_dir=str(AUTHOR / "config" / "eval")):
        return compose(config_name=config_name, overrides=overrides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", default="tworoom.yaml")
    ap.add_argument("--cache-dir", default=str(HERE / "stablewm_home"))
    ap.add_argument("--policy", default="tworoom_rcaux/rcaux_tworoom")
    ap.add_argument("--rows", required=True, help="JSON file with row_indices (one 50-episode group)")
    ap.add_argument("--gating", choices=["off", "on"], required=True)
    ap.add_argument("--lam", type=float, default=0.0, help="lambda_plan when gating is on")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", action="append", default=[], help="extra Hydra overrides")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    cfg = build_cfg(args.config_name, [f"solver.device={device}"] + args.override)
    cache_dir = Path(args.cache_dir)
    rows = np.sort(load_row_indices(args.rows))
    assert len(rows) == cfg.eval.num_eval, (len(rows), cfg.eval.num_eval)

    # ---- identical to eval.py from here, except device / gating / outputs ----
    assert cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))
    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}

    dataset = get_dataset(OmegaConf.merge(cfg, {"cache_dir": str(cache_dir)}), cfg.eval.dataset_name)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]

    model = swm.policy.AutoCostModel(args.policy, cache_dir=cache_dir).to(device).eval()
    if device == "mps":
        # MPS has no float64. The authors' get_cost moves every info tensor to the model device, and the
        # standardized proprio/action arrays arrive as float64. Cast those to float32 first; the cost math is unchanged.
        _orig_get_cost = model.get_cost

        def _get_cost_f32(info_dict, action_candidates):
            for k, v in list(info_dict.items()):
                if torch.is_tensor(v) and v.dtype == torch.float64:
                    info_dict[k] = v.float()
            if action_candidates.dtype == torch.float64:
                action_candidates = action_candidates.float()
            return _orig_get_cost(info_dict, action_candidates)

        model.get_cost = _get_cost_f32
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    # explicit gating: off => use_reachability_cost False (bitwise identical to lambda=0, see NOTES.md)
    model.use_reachability_cost = args.gating == "on"
    model.reachability_cost_weight = float(args.lam) if args.gating == "on" else 0.0
    planner = {k: getattr(model, k) for k in [
        "use_reachability_cost", "reachability_cost_weight", "latent_cost_weight", "goal_cost_reduce",
        "use_temporal_distance_cost", "action_l2_cost_weight", "action_smooth_cost_weight"]}

    config = swm.PlanConfig(**cfg.plan_config)
    solver = hydra.utils.instantiate(cfg.solver, model=model)
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process, transform=transform)

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array([max_start_idx_dict[e] for e in dataset.get_col_data(col_name)])
    valid_indices = np.nonzero(dataset.get_col_data("step_idx") <= max_start_per_row)[0]
    if not np.isin(rows, valid_indices).all():
        raise ValueError("Some row_indices are not valid starting points.")

    eval_episodes = dataset.get_row_data(rows)[col_name]
    eval_start_idx = dataset.get_row_data(rows)["step_idx"]
    world.set_policy(policy)

    t0 = time.time()
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        save_video=False,
        video_path=HERE / "logs",
    )
    elapsed = time.time() - t0

    succ = np.asarray(metrics["episode_successes"]).astype(int).tolist()
    out = {
        "rows_file": str(Path(args.rows).name),
        "row_indices": rows.tolist(),
        "episode_idx": np.asarray(eval_episodes).tolist(),
        "start_step": np.asarray(eval_start_idx).tolist(),
        "gating": args.gating,
        "lambda": planner["reachability_cost_weight"],
        "planner": planner,
        "device": device,
        "solver_seed": int(cfg.seed),
        "episode_successes": succ,
        "success_rate": 100.0 * float(np.mean(succ)),
        "swm_success_rate": float(metrics["success_rate"]),
        "eval_seconds": elapsed,
        "config": OmegaConf.to_container(cfg, resolve=False),
        "versions": {"torch": torch.__version__, "stable_worldmodel": getattr(swm, "__version__", "0.0.6"),
                     "python": platform.python_version(), "machine": platform.platform()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[{args.gating} lam={out['lambda']}] {Path(args.rows).name}: success {out['success_rate']:.1f}% "
          f"(swm {out['swm_success_rate']}) in {elapsed:.0f}s on {device}")


if __name__ == "__main__":
    main()
