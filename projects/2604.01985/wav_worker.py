"""Run ONE (strategy, seed) of the authors' active-learning experiment and record a selection trace.

This is the authors' worker path (exps/wm_active_learning.py with AL_WORKER=1) with one addition: the two selection
functions are wrapped so every acquired pool index is appended to selection_trace.jsonl. Selection itself is unchanged.

Usage: python wav_worker.py --repo third_party/wav_minigrid --strategy WAV --seed 52 --rounds 5 --out runs/WAV_seed52
"""
import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo / "src"))

    from wav_minigrid import config as C
    cfg = dict(C.WM_ACTIVE_LEARNING, NUM_ROUNDS=args.rounds, SEEDS=[args.seed], STRATEGIES=[args.strategy],
               SAVE_DIR=str(out))
    cfg_path = out / "experiment_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    threads = str(cfg["CPU_THREADS"])
    os.environ.update(AL_WORKER="1", AL_SEED=str(args.seed), AL_STRATEGIES=args.strategy, AL_OUTPUT_DIR=str(out),
                      AL_CONFIG_PATH=str(cfg_path), OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                      OPENBLAS_NUM_THREADS=threads)

    from wav_minigrid import al_utils
    trace_path = out / "selection_trace.jsonl"
    trace_path.write_text("")
    state = {"round": 0}

    def log(selected, extra):
        state["round"] += 1
        rec = {"strategy": args.strategy, "seed": args.seed, "round": state["round"],
               "n_selected": len(selected), "selected_pool_indices": [int(i) for i in selected], **extra}
        with trace_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    orig_q = al_utils.query_strategy
    orig_w = al_utils.select_and_collect_consistency_data

    def query_strategy(*a, **k):
        res = orig_q(*a, **k)
        log(res[0], {"pseudo_labeled": len(res[1] or {})})
        return res

    def select_and_collect(*a, **k):
        sel, data = orig_w(*a, **k)
        log(sel, {"collected_transitions": len(data), "label_source": k.get("data_mode", "oracle")})
        return sel, data

    al_utils.query_strategy = query_strategy
    al_utils.select_and_collect_consistency_data = select_and_collect

    # (thread counts are set by the authors' __main__ block; setting interop threads twice raises)
    t0 = time.time()
    # Executes the authors' script as __main__ in worker mode -> run_active_learning()
    runpy.run_path(str(repo / "exps" / "wm_active_learning.py"), run_name="__main__")
    (out / "timing.json").write_text(json.dumps({"seconds": time.time() - t0, "device": str(C.DEVICE)}))


if __name__ == "__main__":
    main()
