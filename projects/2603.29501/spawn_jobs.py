"""Spawn jobs on the DEPLOYED app so each run survives a local disconnect (used after a client SSL drop cancelled a detached starmap).
  modal deploy modal_app.py && python spawn_jobs.py --jobs asterix:randsub:0,... --exp diag_randsub
Results: Modal Volume tadqn-2603-29501 /<exp>/<game>_<arm>_s<seed>/ (fetch with `modal volume get`)."""
import argparse
import modal

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True)
ap.add_argument("--exp", required=True)
ap.add_argument("--steps", type=int, default=2_000_000)
ap.add_argument("--extra", default="")
a = ap.parse_args()
f = modal.Function.from_name("neurips26-tadqn-2603.29501", "run_one")
for j in a.jobs.split(","):
    g, arm, s = j.split(":")
    call = f.spawn(g, arm, int(s), a.steps, a.exp, a.extra)
    print(j, call.object_id, flush=True)
