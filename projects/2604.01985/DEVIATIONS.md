# DEVIATIONS: arXiv 2604.01985 (WAV)

| # | paper / authors | this reproduction | why | effect on the verdict |
|---|---|---|---|---|
| 1 | RTX 4090 GPU | Modal 1-core CPU containers (x86), Python 3.11 | code runs CPU-only by default (`DEVICE` falls back to CPU, 1 thread); Modal GPUs blocked without a payment method | Seed-52 round-1 loss 2.4433 on Modal vs 2.4453 on the local M2 (0.08%); rankings unaffected at that scale. |
| 2 | paper: 3 rounds, round 2 emphasised | release default 5 rounds; both analyses reported | user instruction | Primary verdict uses round 2 (paper-faithful). |
| 3 | paper test set: 10,368 transitions (App. E) | released 434-transition test set | only test set released | Noisier per-seed loss. |
| 4 | Algorithm 1: executes IDM-inferred action in the real env | release: physics oracle on the recorded pool action | release design | Oracle = recorded next state on 100% of the pool (checked), so labels are identical to the others'. |
| 5 | no selection trace | `wav_worker.py` wraps the two selection functions and logs every acquired index | user request | None (selection unchanged). |
| 6 | pinned author env unknown | numpy 2.2.6, torch 2.14.1, scipy 1.15.3 | unpinned requirements | None expected. |
