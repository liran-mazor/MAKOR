# Decisions

One entry per decision: what we chose, why, and what we rejected. Newest at the bottom.
Papers are cited by arXiv ID.

---

## D1 — Repo layout: `src/` package (2026-09-27)

**Chose:** importable code in `src/slim/{data,sandbox,rewards,train,eval}/`; `configs/`, `runs/`, `tests/`, `docs/`, `results/` at the root; `data/` gitignored.

**Why:** every serious post-training repo ships a real package, not loose scripts. Of 8 lab repos checked, about half use `src/` (OLMo-core, open-r1, prime-rl) and half a root package (TRL, verl, open-instruct). We picked `src/` because tests then import the *installed* package, which catches missing files and dependencies before they fail on a rented GPU box. It is also uv's default.

**Rejected:** flat `data/ train/ eval/` scripts, which lead to duplicated helpers and import hacks later.

## D2 — Python tooling (2026-09-27)

**Chose:** uv + `uv.lock`, ruff (lint + format) via pre-commit, pytest, Python 3.12.

**Why:** most reference repos use uv and ruff. uv rebuilds the environment in seconds on a fresh GPU box. We chose 3.12 because vLLM and PyTorch CUDA wheels reach new Python versions late.

**Rejected:** conda (not needed, since PyTorch wheels bundle CUDA) and poetry (slower; the field has moved to uv). Type checking in CI is deferred.

## D3 — Experiment tracking and logging (2026-09-27)

**Chose:** Weights & Biases.
- Every run logs its config, commit SHA and seed.
- Scalar metrics are logged every step.
- **All** RL rollouts are written to gzipped JSONL on disk (~300 MB/run), then synced to a private HF dataset when the run ends. `runs/grpo.sh` does the sync automatically.
- A W&B table of 16 rollouts is logged every 10 steps, for browsing.
- Per-question eval outputs for every model are also saved under `results/`.
- Tokens and latency are logged per task.

**Why:** W&B Reports give a public page with live charts next to text, and it becomes the backbone of the final write-up. Logging everything from day one means evidence like reward-hack examples and per-question errors can't be lost when a rented box is wiped.

**Rejected:**
- MLflow (you host the server yourself)
- Trackio (newer, no Reports equivalent)
- TensorBoard (local only)

## D4 — License: Apache-2.0 (2026-09-27)

**Why:** a permissive license with a patent-retaliation clause, matching the upstream models (Qwen, DictaLM). It covers code only; the filing data falls under TASE/MAGNA terms (see `DATA_CARD.md`).

**Rejected:** MIT (fine, but no patent clause) and no license (legally blocks reuse).

## D5 — Documentation (2026-09-27)

**Chose:** the repo holds everything a reviewer must trust:
- `README.md`
- `DECISIONS.md`
- `EVAL_PROTOCOL.md`
- `COST_MODEL.md`
- `REWARD_HACKS.md`
- `DATA_CARD.md`
- a model card on the HF model page

Personal notes (learning log, task board, drafts) live outside the repo and link here rather than copying.

**Why:** versioned next to the code, so the rules provably existed before the results.

## D6 — Report charts (2026-09-27)

**Chose:** three charts.
1. **Accuracy vs $/1K tasks.** The headline: SLiM-1.7B, SLiM-4B and GPT-5.5 as points.
2. **Accuracy vs training compute (GPU-hours).** Evaluate checkpoints of a single RL run on the dev set, then fit a sigmoid and report its asymptote (ScaleRL, 2510.13786).
3. **Accuracy vs training-data size.** Separate runs on 10/25/50/100% of the training questions, each trained to convergence. Fit `err = k·D^(−β) + floor` (2402.04177, 2512.08894).

**Rules:**
- Scaling curves use the dev split only. The test set is used once, at the end.
- Extrapolate at most ~10× past measured points (shown dashed). Anything further is stated only as the fitted asymptote.
- Model size (1.7B vs 4B) is two points and is not fitted.

**Rejected:** accuracy vs samples per question (majority vote). Out of scope.

**Cost:** chart 3 needs ~4 RL runs, estimated at +$200–300 (not yet benchmarked).

## D7 — Results-table metrics (2026-09-27)

**Chose:** six metrics per model:
1. accuracy (numeric match within tolerance)
2. citation accuracy (the cited page/row contains the value)
3. hallucination rate
4. $/1K tasks
5. latency (p50/p95)
6. tool calls per answer

About 10% of test questions are deliberately unanswerable from the filing. Answering them with anything other than "not in the report" counts as a hallucination.

**Why:** accuracy and cost carry the claim. Citation accuracy and hallucination rate carry trust. Without unanswerable questions, a model that always answers looks perfect.

**Logged but not tabled:** tokens per answer (folded into cost) and Hebrew-answer rate. Both stay in the logs for failure analysis.

## D8 — No GSM8K warmup (2026-09-27)

**Chose:** drop the GSM8K GRPO warmup. The pipeline smoke test becomes a short RL run on a slice of our own dev questions.

**Why:**
- Qwen3-4B already solves about 90% of GSM8K. When most GRPO groups get the same reward on every sample, the gradient carries almost no signal.
- Qwen models also improve on math under random rewards (Shao et al., 2506.10947), so a warmup gain would prove little.

## D9 — Both models, scaling on the winner (2026-09-27)

**Chose:** Qwen3-4B and DictaLM-3.0-1.7B both get a baseline eval, SFT, and one full RL run, so each is a point on chart 1. The scaling curves (charts 2–3) run on the stronger model. DictaLM gets its own curves (~+$250, rough) only if its chart-1 point lands close to Qwen's.

**Why:** a Hebrew-specialist vs generalist comparison at ~1.2× the cost instead of ~2×. The model pick is left to the phase-3 baseline eval, not a guess.

## D10 — Timeline (2026-09-27)

**Chose:** public report in May 2027; phase dates in `README.md`. A thin end-to-end slice (~30 questions) must run by ~Dec 2026, before heavy data collection continues.

**Why:** data work is where solo projects stall. The slice shows which data problems actually hurt, and the data-scaling chart (D6) shows when more data stops paying.

## D11 — Continued pretraining: parked, conditional (2026-09-28)

**Chose:** no continued pretraining on MAGNA text by default. Revisit in phase 4 only if the phase-3 failure analysis shows domain-language errors (e.g. confusing רווח כולל with רווח נקי), not math or table-reading errors.

**If triggered:** mix in ~20–30% general Hebrew text to limit forgetting, and exclude every test-period filing (after Aug 2026) from the corpus. Report it as an ablation (with vs without continued pretraining) on the same model. Estimated cost ~$50–100.

**Why:** the retrieval tool already puts the relevant page in context, so the expected gain is small. General base + SFT/RL + retrieval is the industry default; BloombergGPT (2303.17564) was matched by general models. Adding it upfront also costs time and confounds the Qwen vs DictaLM comparison.

## D12 — Task scope: lookup + computed metrics (2026-09-28)

**Chose:** narrow "financial report QA" to one analyst workflow, with per-axis accuracy reported:
1. **Grounded lookup** (core): a figure from the filing, with page/row citation, or "not in the report". Hebrew-specific hard parts: RTL tables, באלפי ש"ח scaling, parenthesized negatives, restated columns.
2. **Computed metrics** (core, headline claim): figures not printed in the filing, e.g. Q3 = 9-month − 6-month, YoY change, margins.
3. **Tie-out checks** (stretch): e.g. do segments sum to total revenue? Needs a separate pipeline of injected errors with balanced labels.

Avoid: forecasting, fraud judgment, narrative "why" questions, multi-year cross-company questions.

**Extra baseline rows:** a deterministic parser (pandas/regex), and GPT-5.5 with the full filing in context (report its best setup).

**Why:** a specialist is narrow by definition, and verifiable numeric answers give a clean RL reward. The frontier gap is largest when formulas are implicit (FinIndices, 2607.28661). Lookup alone is likely parity at lower cost, not a win. The parser row answers "would a script beat every LLM here?". Other citations from the scoping research (FinSheet-Bench 2603.07316, Fin-RATE 2602.07294, FinVerBench 2605.29586) came from search snippets and must be read before they're cited in the report.

## D13 — Slice first, parallel tracks, fixed exit criteria (2026-09-28)

**Chose:** replaces the D10 sequencing. First build a thin end-to-end slice in October: ~20 filings, ~50 hand-written dev questions, basic search + python tools, the harness, a grader, then GPT-5.5, Qwen3-4B and DictaLM scored on it (gap check, Nov). After that, data, tools and harness grow in parallel. The held-out test set is frozen ~Jan 15, 2027. Phase dates are estimates reviewed monthly; each phase's exit criterion is fixed (e.g. "SFT beats the untrained model on dev, CI excludes zero").

**Rules:** the slice uses dev questions only; they never move into the test set. The held-out set is written separately from what the slice revealed, then frozen. The slice's subprocess sandbox is dev-only and must be replaced before any RL rollouts.

**Why:** the biggest risk is the thesis, not the engineering. If the untrained small model already scores ~95%, or GPT-5.5 leaves no gap, or the small model is near 0%, we learn it in weeks and move the scope (D12) instead of in February. Cost: some slice code is rewritten, and parallel tracks are harder to juggle solo. 50 questions give a CI of roughly ±13 points, so the slice sizes the gap, not the final number.

## D14 — Model pick rule, set before any numbers (2026-09-28)

**Chose:** the Nov slice gap check scores four candidates in the same harness: Qwen3-4B, Qwen3-1.7B, Qwen3-0.6B, DictaLM-3.0-1.7B. Pick the smallest model that scores clearly above zero and is within noise of the best. If the gaps are unclear, carry two candidates to the Jan baseline. Amends D9: the fixed pair becomes the two survivors; DictaLM stays if it survives.

**Why:** written before any results so the choice can't drift toward a favorite. GRPO needs some correct rollouts to learn from, so near-zero models are out. Smaller is the stronger thesis claim and cheaper per 1K tasks. Qwen3-1.7B vs DictaLM-1.7B isolates Hebrew-specialist vs generalist at equal size. 50 dev questions give roughly ±13 points of noise, so only large gaps decide.
