"""Modal app for the RC-aux TwoRoom gating evaluation (arXiv 2605.07278).

  modal run modal_app.py::prepare          # CPU: download dataset + checkpoint (pinned revisions) into the Volume, verify SHA-256
  modal run modal_app.py::smoke            # T4: one test group, gating off (timing + sanity)
  modal run modal_app.py::sweep --spec runs.json   # T4: many (group, gating, lambda) runs in parallel containers

Outputs go to the Modal Volume `rcaux-2605-07278` under /vol/runs and are also returned to the caller.
"""
import json
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "neurips26-rcaux-2605.07278"
VOL = modal.Volume.from_name("rcaux-2605-07278", create_if_missing=True)
DATASET_URL = ("https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/"
               "6903a2de048b13819d812da0b4dd661290bc01e4/tworoom.tar.zst")
DATASET_BYTES = 3425937909
CKPT_BASE = ("https://huggingface.co/biubiu116/RC-aux/resolve/1cb0e604f348191afb1393d63769d752d6b0881d/"
             "rcaux/checkpoints/pixel_control/tworoom_rcaux/")
CKPT_SHA = {
    "rcaux_tworoom_object.ckpt": "56979b8791dc76bab066c8c7a5aaa1c2947be8911b7a50202b69be46ab866099",
    "rcaux_tworoom_weights.ckpt": "eb08ba1a4733d42b8715ff6d82b822657d978a65580b3ec1f7cd079596fa5aa7",
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("zstd", "curl", "libgl1", "libglib2.0-0", "libegl1")
    .pip_install_from_requirements(str(HERE / "requirements.txt"))
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(HERE / "third_party" / "RC-aux"), "/root/proj/third_party/RC-aux",
                   ignore=lambda p: p.name.startswith("._") or ".git" in p.parts)
    .add_local_dir(str(HERE / "groups"), "/root/proj/groups", ignore=lambda p: p.name.startswith("._"))
    .add_local_file(str(HERE / "rcaux_eval.py"), "/root/proj/rcaux_eval.py")
)
app = modal.App(APP_NAME, image=image)


@app.function(volumes={"/vol": VOL}, cpu=2, memory=4096, timeout=3600)
def prepare_data():
    import hashlib
    home = Path("/vol/stablewm_home")
    (home / "tworoom_rcaux").mkdir(parents=True, exist_ok=True)
    log = []
    for name, sha in CKPT_SHA.items():
        dst = home / "tworoom_rcaux" / name
        if not dst.exists():
            subprocess.run(["curl", "-sSL", "--retry", "10", "-o", str(dst), CKPT_BASE + name], check=True)
        got = hashlib.sha256(dst.read_bytes()).hexdigest()
        assert got == sha, (name, got)
        log.append(f"{name} sha256 OK")
    h5 = home / "tworoom.h5"
    if not h5.exists():
        tar = home / "tworoom.tar.zst"
        subprocess.run(["curl", "-sSL", "--retry", "10", "-o", str(tar), DATASET_URL], check=True)
        assert tar.stat().st_size == DATASET_BYTES, tar.stat().st_size
        subprocess.run(["tar", "--use-compress-program=unzstd", "-xf", str(tar), "-C", str(home)], check=True)
        tar.unlink()
    log.append(f"tworoom.h5 bytes={h5.stat().st_size}")
    VOL.commit()
    return log


@app.function(volumes={"/vol": VOL}, gpu="T4", cpu=4, memory=16384, timeout=3 * 3600)
def eval_group(rows: str, gating: str, lam: float, tag: str):
    out = f"/vol/runs/{tag}.json"
    cmd = ["python", "/root/proj/rcaux_eval.py", "--rows", f"/root/proj/groups/{rows}", "--gating", gating,
           "--lam", str(lam), "--device", "cuda", "--cache-dir", "/vol/stablewm_home", "--out", out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    Path("/vol/runs").mkdir(parents=True, exist_ok=True)
    Path(f"/vol/runs/{tag}.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    VOL.commit()
    result = json.loads(Path(out).read_text()) if p.returncode == 0 else None
    return {"tag": tag, "returncode": p.returncode, "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-4000:],
            "result": result}


def _save_local(res):
    d = HERE / "logs" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{res['tag']}.modal.json").write_text(json.dumps(res, indent=1))
    r = res["result"]
    msg = f"{res['tag']}: rc={res['returncode']}"
    if r:
        msg += f" success={r['success_rate']:.1f}% lam={r['lambda']} t={r['eval_seconds']:.0f}s"
    print(msg, flush=True)


@app.local_entrypoint()
def prepare():
    print(prepare_data.remote())


@app.local_entrypoint()
def smoke():
    _save_local(eval_group.remote("test/group_00.json", "off", 0.0, "smoke_test_g00_off_t4"))


@app.local_entrypoint()
def sweep(spec: str):
    runs = json.loads(Path(spec).read_text())
    args = [(r["rows"], r["gating"], r["lam"], r["tag"]) for r in runs]
    for res in eval_group.starmap(args, return_exceptions=True):
        if isinstance(res, Exception):
            print("EXCEPTION:", repr(res), flush=True)
        else:
            _save_local(res)
