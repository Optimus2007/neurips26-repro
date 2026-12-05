"""Export every TA-DQN / DQN MinAtar run of this reproduction as one tidy table (open-artifact dataset).

  python export_dataset.py            # writes dataset/eval_curves.csv, dataset/train_episodes.csv, dataset/runs.csv
One row per (run, evaluation) in eval_curves.csv. Runs are identified by experiment, loop, game, arm, seed.
Experiments: main (literal Algorithm-1 loop, 4 games), xchk_sb3loop (SB3-style loop, Asterix), diag_randsub (random-subset control, Asterix).
Interrupted, aborted and smoke runs are not exported (they stay in logs/).
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = {"main": "literal", "xchk_sb3loop": "sb3", "diag_randsub": "literal"}
OUT = HERE / "dataset"


def main():
    OUT.mkdir(exist_ok=True)
    runs, n_eval, n_ep = [], 0, 0
    with open(OUT / "eval_curves.csv", "w", newline="") as fe, open(OUT / "train_episodes.csv", "w", newline="") as ft:
        we, wt = csv.writer(fe), csv.writer(ft)
        we.writerow(["experiment", "loop", "game", "arm", "seed", "step", "eval_mean_return", "eval_returns_5ep"])
        wt.writerow(["experiment", "loop", "game", "arm", "seed", "step", "episode_return"])
        for exp, loop in EXPS.items():
            for d in sorted((HERE / "logs" / exp / "runs").glob("*_s[0-9]")):
                if not (d / "done.json").exists():
                    continue
                cfg = json.loads((d / "config.json").read_text())
                key = [exp, loop, cfg["game"], cfg["arm"], cfg["seed"]]
                for r in csv.DictReader(open(d / "eval.csv")):
                    we.writerow(key + [r["step"], r["eval_mean_return"], r["eval_returns"]])
                    n_eval += 1
                for r in csv.DictReader(open(d / "train_episodes.csv")):
                    wt.writerow(key + [r["step"], r["episode_return"]])
                    n_ep += 1
                runs.append({"experiment": exp, "loop": loop, "game": cfg["game"], "arm": cfg["arm"], "seed": cfg["seed"],
                             "steps": cfg["steps"], "train_freq": cfg["train_freq"], "loss": cfg.get("loss", "mse"),
                             "max_grad_norm": cfg.get("max_grad_norm", 0.0), "lr": cfg["lr"], "m": cfg["m"],
                             "rerun_after_interruption": (d / "RERUN.txt").exists()})
    with open(OUT / "runs.csv", "w", newline="") as fr:
        w = csv.DictWriter(fr, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    print(f"{len(runs)} runs, {n_eval} evaluation rows, {n_ep} training-episode rows -> {OUT}")


if __name__ == "__main__":
    main()
