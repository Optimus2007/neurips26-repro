"""End-to-end reproduction of RC-aux Table 2 (TwoRoom): same checkpoint, planner gating off vs on (arXiv 2605.07278).

  pip install -r requirements.txt   # Python 3.10/3.11
  python run_all.py                 # ~3.5 h on an Apple M2 GPU (MPS); faster on CUDA

Steps (each skipped if its output already exists):
  1. clone the authors' code at the pinned commit into third_party/RC-aux
  2. download the released TwoRoom checkpoint (pinned HF revision) and verify SHA-256
  3. download + extract the LeWorldModel TwoRoom dataset (pinned HF revision)
  4. make the 5 fixed test groups (authors' tool, seeds 42-46) and 2 disjoint validation groups (seeds 1000-1001)
  5. validation -> freeze lambda -> test runs (run_sweep.py)
  6. analysis + verdict (analyze.py) -> results/
"""
import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_URL, CODE_COMMIT = "https://github.com/Guang000/RC-aux.git", "cbdf3786b149df8145d6c7314f32f460d43c9695"
CKPT = ("https://huggingface.co/biubiu116/RC-aux/resolve/1cb0e604f348191afb1393d63769d752d6b0881d/"
        "rcaux/checkpoints/pixel_control/tworoom_rcaux/{}")
CKPT_SHA = {"rcaux_tworoom_object.ckpt": "56979b8791dc76bab066c8c7a5aaa1c2947be8911b7a50202b69be46ab866099",
            "rcaux_tworoom_weights.ckpt": "eb08ba1a4733d42b8715ff6d82b822657d978a65580b3ec1f7cd079596fa5aa7"}
DATA = "https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/6903a2de048b13819d812da0b4dd661290bc01e4/tworoom.tar.zst"
HOME = HERE / "stablewm_home"


def sh(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="cuda | mps | cpu | auto")
    args = ap.parse_args()
    py = sys.executable

    repo = HERE / "third_party" / "RC-aux"
    if not repo.exists():
        sh("git", "clone", CODE_URL, repo)
        sh("git", "-C", repo, "checkout", CODE_COMMIT)

    (HOME / "tworoom_rcaux").mkdir(parents=True, exist_ok=True)
    for name, sha in CKPT_SHA.items():
        dst = HOME / "tworoom_rcaux" / name
        if not dst.exists():
            urllib.request.urlretrieve(CKPT.format(name), dst)
        assert sha256(dst) == sha, f"checksum mismatch: {name}"

    if not (HOME / "tworoom.h5").exists():
        tar = HOME / "tworoom.tar.zst"
        if not tar.exists():
            sh("curl", "-L", "-C", "-", "--retry", "10", "-o", tar, DATA)
        sh("tar", "--use-compress-program=unzstd", "-xf", tar, "-C", HOME)

    if not (HERE / "groups" / "test" / "group_04.json").exists():
        sh(py, repo / "tools" / "generate_eval_row_groups.py", "--config-name", "tworoom.yaml", "--out-dir",
           HERE / "groups" / "test", "--num-groups", "5", "--seed-start", "42", "--override", f"cache_dir={HOME}")
    if not (HERE / "groups" / "val" / "val_01.json").exists():
        sh(py, HERE / "make_val_groups.py", "--num-groups", "2", "--seed-start", "1000")

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    sh(py, HERE / "run_sweep.py", "--device", device)
    sh(py, HERE / "analyze.py")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
