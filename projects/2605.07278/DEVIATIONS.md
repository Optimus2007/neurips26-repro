# DEVIATIONS: arXiv 2605.07278 (RC-aux)

| # | paper / authors | this reproduction | why | effect on the verdict |
|---|---|---|---|---|
| 1 | CUDA, RTX 6000 Ada | Apple M2 GPU (MPS), local | Modal T4 refused: no payment method on the account (logs/modal/*FAILED*) | Different float kernels; CEM sampling stays seeded. Off/on remain paired on the same device. |
| 2 | float64 standardized proprio/action reach `get_cost` | cast to float32 before `.to("mps")` (`rcaux_eval.py`) | MPS has no float64 | Inputs the cost model only uses as float32 anyway; cost math unchanged. |
| 3 | unpinned `requirements.txt` | stable-worldmodel 0.0.6, transformers 5.5.4, torch 2.14.1 | 0.1.x lacks `evaluate_from_dataset`; transformers ≥ 5.20 cannot unpickle the checkpoint | None expected; versions predate the checkpoint. |
| 4 | test groups and validation episodes not released | 5 test groups from the authors' tool with default seeds 42–46; 2 validation groups (seeds 1000–1001) excluding all test episodes | not published | Different episodes from the paper; same protocol. |
| 5 | λ pickled in the checkpoint = 0.85 | λ always set explicitly per run | checkpoint default ≠ paper's 0.35 | Avoids silently evaluating 0.85. |
| 6 | Reacher also in Table 2 | TwoRoom only | scope set by the user prompt ("Reacher only if cheap"); the Reacher dataset is a 23.8 GB archive (quentinll/lewm-reacher) plus MuJoCo rendering, so not cheap | Verdict covers TwoRoom only; Reacher (+6.0 pts in the paper) untested. |
| 7 | dataset path `$STABLEWM_HOME/tworoom.h5` (no source given) | `quentinll/lewm-tworooms` @ 6903a2d (LeWorldModel dataset) | only public TwoRoom dataset matching the expected file | Assumed identical to the authors' file (not verifiable). |
| 8 | Python 3.10 recommended | 3.10 locally; Modal image would need 3.11 | Modal builder dropped 3.10 | n/a (Modal not used for results). |
