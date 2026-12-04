# Hackathon research notes (collected 2026-12-04)

Sources: the org page https://huggingface.co/Neurips-2026-MLIntern-Repro, the README Space discussions (#1, #4–#9),
the claim-list Space data files, and the four example entries listed in CLAUDE.md.

## Key facts
- Dates: Nov 30 – **Dec 13, 23:59 AoE**. Submission form opens **Dec 5**. You can resubmit as often as you like before the deadline.
- Up to 5 papers per person, all from the claim list. Teams up to 5 (each member registered and in the org; list HF usernames in READMEs).
- **No build entry, no award.** The form will not accept a submission without at least one build category.
- Everything public: code, environment, results, logs, agent trace. The form flags keys, tokens, emails and home-folder paths.
- Takeaway in the form must be written by you. Agent-written answers are disqualified.
- Judging: "we re-run your code and compare the result with the number in the paper". Figures: rubric, AI judges then people. Full criteria still "TBD".
- After the event, submissions, traces and verdicts become open datasets.

## Prizes
| Category | Prize | Notes |
|---|---|---|
| Best RL environment | $1000 Maritime LLM credits | Hub dataset in Harbor or OpenEnv format, tags `rl-environment` + `harbor`/`openenv`; plus a post-trained model whose card shows base vs trained reward on held-out tasks and a reward-hacking check |
| Best workflow app | $1000 Modal | gr.Workflow Space, pinned requirements; README section **written by you** on why the workflow helps |
| Best explainer | $1000 Modal | Single-page interactive Space (Gradio or static HTML), about one screen; README section **written by you** on the concept |
| Best falsification | $1000 Lor credits | Falsified verdict + script showing the problem + problem type |
| Open artifact | $1000 Modal | Public model/dataset/tool with a card |
| Community choice | $1000 Modal | Anyone with a reproduction + a build entry |
| Best Reproduction on Modal | **$5000 Modal** | Tick "The experiments ran on Modal" + one build category |

## Per-paper Space must contain
Code (one end-to-end script) · environment (requirements.txt / uv.lock / Dockerfile) · paper's number and mine ·
full logs incl. failed runs · verdict (verified / falsified / inconclusive) + short reason · agent trace on a Hub dataset.

## Form fields (from the org page)
Space link + arXiv ID · verdict · takeaway (own words) · agent used · ran on Modal? · trace link · award categories with links · teammates.

## Conventions seen in the org (observed, not rules)
- Names: `neurips26-repro-<arxiv>`, `neurips26-explainer-<concept>`, `neurips26-workflow-app-<topic>-<arxiv>`, `neurips26-rl-env-<topic>-<arxiv>`.
- Example Spaces live in the `Neurips-2026-MLIntern-Repro` org. The rules do not say whether entries must be in the org or a personal account: **ask on Discord**.
- Tags vary (`neurips-2026`, `neurips2026`, `neurips2026-repro`, `paper-<arxiv>`). Use `neurips2026-repro` and `paper-<arxiv>` plus topic tags.
- Workflow example: gradio 6.33.0, `gr.Workflow(graph="workflow.json", bind=...)`, everything pinned, `logs/` folder, verdict in bold in the intro.
- Explainer example: `sdk: static`, a single `index.html`, sections "Why I chose this concept", "How the page explains it", "Simplifications".
- Trackio: no required project name. The org's dashboard Space `neurips26-repro-trackio` is built "from committed logs", so commit Trackio logs.

## Claim cards
- Index: `data/claim_index.json` (1,747 ids with area). Card: `https://neurips-2026-mlintern-repro-papers.static.hf.space/data/p/<id>.json`
  with fields claim, source (figure/table), task, Metric, falsification rule ("The claim is falsified if" or "Counts as reproduced if"),
  pinned author commit, and the authors' compute.
- `tools/fetch_card.py <arxiv_id>` saves a card into a project folder.
- `data/rl_worldmodel_shortlist.csv` lists 356 RL / world-model / robotics claims, with code links and compute.

## Credits and open issues (from discussions)
- Modal: $100 credit for the first 1000 eligible participants; needs a card on file. Shared project cap here is $35 (see COST.md).
- Several people report HF credit coupons showing $0 (#7, #9), with no organizer reply. Questions go to Discord.

## Your explainer paper (WAV)
**2604.01985**, *World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry* (Figure 4, MiniGrid).
Claim: WAV-guided acquisition lowers world-model prediction error vs unguided/competing acquisition at the same label budget.
Code pinned at `world-action-verifier/wav_minigrid@3c8c16b`. Authors: 2–3 GPU-h per full run on an RTX 4090.
Card warnings: the `Test_MSE` field is really grid cross-entropy plus a weighted carried-state MSE, and the release defaults
(5 rounds, averaged over rounds 1–5, seeds 52–56) differ from the paper figure (round 2 emphasised).

## Low-compute RL / world-model candidates (for picking papers)
| arXiv | Paper | Authors' compute |
|---|---|---|
| 2604.01985 | WAV (world models, MiniGrid) | 1×4090, 2–3 GPU-h/run |
| 2605.05755 | Transformers implement in-context RL | M5 MacBook, ~30 min (already reproduced in the org) |
| 2603.29501 | Target-Aligned RL (MinAtar) | MacBook Air M3 |
| 2605.29405 | Information-directed offline-to-online RL | bandits, 1 CPU, <1 h/seed |
| 2605.20223 | Why latent actions fail | 1×4090, 20k steps |
| 2605.13740 | POMDP world models with LM priors | CPU + LLM API calls |
| 2601.21477 | Mean-field control on sparse graphs | MacBook Pro |
| 2602.07764 | Preference-conditioned MORL | Mac Studio, PPO |
| 2508.18741 | Soft Bellman residual minimization | 2 CPU cores, ~1 h |
| 2605.26379 | When does LeJEPA learn a world model? | 20k steps, batch 256 |
