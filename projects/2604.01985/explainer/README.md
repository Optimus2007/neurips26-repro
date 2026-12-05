---
title: Explainer: WAV forward-inverse asymmetry
emoji: 🔁
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
tags:
  - neurips2026-repro
  - paper-2604.01985
  - explainer
  - world-models
---

# Checking an action is easier than predicting the world

A single page interactive explainer of the **forward vs. inverse asymmetry** behind *World Action Verifier* ([arXiv 2604.01985](https://arxiv.org/abs/2604.01985)).

Four panels:
1. **Two jobs, different sizes.** A toy grid where each action highlights the cells it changes, next to a statistic measured on the paper's real
   MiniGrid data pool: one action changes at most 2 of 36 cells (2.25 of 110 numbers on average, 28,035 transitions).
2. **The verification cycle.** An interactive walk through WAV's generator → inverse model → world model → disagreement → acquisition, on a labelled toy pool.
3. **Does it pick better data?** Our reproduction's numbers for Fig. 4 (middle), with per seed values on hover and a table view.
4. **When it breaks.** The paper's own stated limits, plus what our reproduction can and cannot say.

Sources: quotes are from the paper. The data statistic and every experiment number come from our runs of the authors' code at commit 3c8c16b
(reproduction Space: REPRO_LINK). Toy panels are labelled as toy.

## Why I chose this concept
<!-- PARTICIPANT: write this section yourself (required for the explainer category; agent-written text is disqualified). -->

## What was confusing about it
<!-- PARTICIPANT: write this section yourself. -->

## How the page explains it
<!-- PARTICIPANT: write this section yourself. -->

## Simplifications
- The toy grid's rules are simplified (turning, moving, picking up, dropping, depositing into a box) and are not the environment's exact physics.
- The toy pool in panel 2 uses a handwritten "flawed world model" to show the selection rule. Real WAV scores use cross entropy on predicted grids.
