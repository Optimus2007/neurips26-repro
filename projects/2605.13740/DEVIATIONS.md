# DEVIATIONS: arXiv 2605.13740 (Pinductor)

| # | paper / authors | this reproduction | why | effect on the verdict |
|---|---|---|---|---|
| 1 | 5 MiniGrid tasks | Four rooms + Unlock only, 10 seeds each | scope set by the user prompt (labeled reduced scale) | Verdict covers the trade-off pattern on these two tasks only. |
| 2 | AMD 7800X3D workstation | Modal 1-core CPU containers (Python 3.11) | parallel runs overnight | Wall-clock differs; results should not. |
| 3 | same LLM `qwen/qwen3.6-plus` via OpenRouter | same model ID via OpenRouter, provider not pinned (as in the release) | n/a | Provider is non-deterministic (paper H.3), so per-seed values cannot match exactly. |
