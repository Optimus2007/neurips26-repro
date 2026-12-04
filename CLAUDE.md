# NeurIPS 2026 ML Intern Reproductions: shared rules

## The competition (read these pages at the start of every project)
I am a registered participant in the "NeurIPS 2026 ML Intern Reproductions Hackathon", hosted by Hugging Face and Gradio.
Main sponsor: Modal. Other sponsors: Maritime and Mirendil.
- Hackathon page (rules, prizes, categories): https://huggingface.co/Neurips-2026-MLIntern-Repro
- Claim list (2,075 papers, each with one central claim): https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers
  The per-paper claim card, with metric, falsification rule, code and compute, is the JSON file at
  https://neurips-2026-mlintern-repro-papers.static.hf.space/data/p/<arxiv_id>.json
- Discussions / Q&A: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/discussions
- Discord: https://discord.gg/PPKUsJ9s9J
- Trackio dashboard of other reproductions: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-trackio
- Example Spaces to match the expected format:
  - Explainer: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-explainer-razer
  - Workflow app: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755
  - RL environment dataset: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-2601.20251
  - Trained RL model: https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-rl-qwen3-8b
- Docs:
  - HF CLI for agents: https://huggingface.co/docs/hub/agents-cli
  - HF Jobs: https://huggingface.co/docs/hub/jobs-overview
  - Storage buckets: https://huggingface.co/docs/hub/en/storage-buckets
  - Repositories: https://huggingface.co/docs/hub/repositories
  - Trackio: https://github.com/gradio-app/trackio
  - Modal: https://modal.com/docs
  - HF Inference Providers: https://huggingface.co/docs/inference-providers/en/index
- Terms:
  - https://huggingface.co/terms-of-service
  - https://huggingface.co/code-of-conduct
  - https://huggingface.co/content-policy

### Dates (AoE)
Hackathon started Nov 30. The submission form opens Dec 5. DEADLINE: Dec 13, 23:59 AoE. Changes after the deadline don't count.

### What each paper's public Space must contain
1. Code: ONE end-to-end script.
2. Environment files: requirements.txt, uv.lock or a Dockerfile.
3. The paper's numbers AND mine.
4. Full logs, including failed runs.
5. A verdict (verified / falsified / inconclusive) with the reason.
6. The agent trace, saved to a Hub dataset.
A careful "falsified" or "inconclusive" verdict is a useful result.

### Rules
- Max 5 papers per person. Pure theory papers are excluded.
- Any AI agent is allowed. EVERYTHING (code, env, results, logs, traces) must be public on the Hub.
- Remove personal data, tokens and API keys before publishing.
- Be honest about reduced scale vs the paper.
- A falsified claim needs a script and an explanation of the problem.
- The "takeaway" in the submission form must be written by ME. Agent-written answers are disqualified. Never draft it.
- Judging: numbers are re-run and compared with the paper; figures are scored by AI judges against a rubric, then by people.

### Build categories (I must reproduce at least 1 paper AND enter at least 1 category to win anything)
| Category | Requirement |
|---|---|
| Best RL environment | Harbor or OpenEnv dataset plus a trained model card |
| Best workflow app | Public gr.Workflow Space comparing or combining methods |
| Best explainer | Single-page interactive Space explaining a confusing concept (my plan: WAV's forward/inverse asymmetry) |
| Best falsification | Falsified verdict with a script and the problem type |
| Open artifact | Public model, dataset or tool, with a card |
| Community choice | Open to all with a reproduction and a build entry |
| Best Reproduction on Modal ($5k) | Experiments run on Modal; tick the checkbox in the form |

So keep Modal run logs and app IDs as evidence that experiments ran on Modal.

## Goal
My focus is RL and world models (my research area: model-based RL, world models, exploration and uncertainty).
Reproduce ONE central claim per paper and publish a public HF Space per paper.
Honesty and rigor matter more than a positive result.

## Budget (strict)
- Modal credit is shared across all 4 projects. TOTAL cap: $35. Per-project caps are in each project prompt.
- Keep a shared ledger at ../COST.md (one line per Modal job: date, project, GPU/CPU, minutes, est. $, running total).
  Read it before launching any job. If a job would push the total past $35, STOP and ask me.
- Use CPU containers or T4/L4 GPUs only. Never use A100/H100/H200/B200 without my explicit OK.
- Every Modal function gets a `timeout`. Write outputs to a Modal Volume. Do a dry run with 1 seed before any sweep.
- Prefer running locally on my MacBook Air M2 (16 GB) when it's fast enough. Local runs are free.

## Process (stop at every [CHECKPOINT] and wait for my OK)
0. Read the paper section, the figure/table, and the author code at the pinned commit.
   Write NOTES.md listing exact settings (seeds, budgets, metrics, hyperparameters) and every mismatch between paper and code.
1. Smoke test locally at tiny scale. Measure runtime and check the outputs are sane.
2. Write PLAN.md: the smallest experiment that tests the exact claim, plus a PRE-DECLARED numerical verdict rule
   and a compute/$ estimate. [CHECKPOINT]
3. Run the experiment. Keep ALL runs, including failed ones, in logs/. Log metrics with Trackio.
   Record every deviation in DEVIATIONS.md. If scale is reduced, say what that can and cannot establish.
4. Analysis: a table of paper numbers vs mine, a re-plot of the paper's figure, and the verdict rule applied.
   Draft the verdict with its reason. [CHECKPOINT]
5. Package for a public HF Space:
   - run_all.py: ONE end-to-end script that reproduces everything
   - requirements.txt or uv.lock (pin versions)
   - logs/ (all runs, including failures), results/ (figures and tables)
   - README.md: paper title and arXiv ID; paper's numbers next to mine; verdict and reason; deviations; cost; hardware
   - Upload my Claude Code session transcript for this project (.jsonl under ~/.claude/projects/), with secrets scrubbed,
     to a Hub dataset, and link it from the README.

## Hard rules
- Never hardcode tokens or keys. Read HF_TOKEN, Modal credentials and LLM keys from the environment.
  Scrub secrets and personal paths before publishing.
- Do NOT write the "takeaway" text for the submission form. I write that myself (agent-written takeaways are disqualified).
- Don't tune hyperparameters to get a "verified" verdict. Paper settings first; label any extra exploration separately.