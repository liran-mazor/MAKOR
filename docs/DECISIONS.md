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

**Amended 2026-11-16 (D38):** chart 1 is no longer the headline. GPT-5.5 is a reference point on it, priced at list from logged tokens.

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

**Grader as built (2026-11-20):** accuracy is the final number within 0.5% of the gold answer. Citation accuracy passes when the gold pages are cited, or when the cited pages print every input value of the question (a summary table can repeat a figure). Both counts are logged; the strict one stays as a check. All 90 dev input values are found on their gold pages.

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

## D11 — Continued pretraining: parked, conditional (2026-09-28) — superseded by D17 and D26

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

**Amended 2026-11-16 (D38):** the GPT-5.5 full-filing row is dropped; GPT-5.5 runs only through the shared harness.

## D13 — Slice first, parallel tracks, fixed exit criteria (2026-09-28)

**Chose:** replaces the D10 sequencing. First build a thin end-to-end slice in October: ~20 filings, ~50 hand-written dev questions, basic search + python tools, the harness, a grader, then GPT-5.5, Qwen3-4B and DictaLM scored on it (gap check, Nov). After that, data, tools and harness grow in parallel. The held-out test set is frozen ~Jan 15, 2027. Phase dates are estimates reviewed monthly; each phase's exit criterion is fixed (e.g. "SFT beats the untrained model on dev, CI excludes zero").

**Rules:** the slice uses dev questions only; they never move into the test set. The held-out set is written separately from what the slice revealed, then frozen. The slice's subprocess sandbox is dev-only and must be replaced before any RL rollouts.

**Why:** the biggest risk is the thesis, not the engineering. If the untrained small model already scores ~95%, or GPT-5.5 leaves no gap, or the small model is near 0%, we learn it in weeks and move the scope (D12) instead of in February. Cost: some slice code is rewritten, and parallel tracks are harder to juggle solo. 50 questions give a CI of roughly ±13 points, so the slice sizes the gap, not the final number.

**Amended 2026-11-16 (D38):** GPT-5.5 is scored on the slice as a reference (ceiling and gold-label check), not as the model to beat.

## D14 — Model pick rule, set before any numbers (2026-09-28)

**Chose:** the Nov slice gap check scores six candidates in the same harness: Qwen3-8B, Qwen3-4B, Qwen3-1.7B, Qwen3-0.6B, Qwen3.5-4B, DictaLM-3.0-1.7B. Pick the smallest model that scores clearly above zero and is within noise of the best. If the gaps are unclear, carry two candidates to the Jan baseline. Amends D9: the fixed pair becomes the two survivors; DictaLM stays if it survives.

**Why:** written before any results so the choice can't drift toward a favorite. GRPO needs some correct rollouts to learn from, so near-zero models are out. Smaller is the stronger thesis claim and cheaper per 1K tasks. Qwen3-1.7B vs DictaLM-1.7B isolates Hebrew-specialist vs generalist at equal size. 50 dev questions give roughly ±13 points of noise, so only large gaps decide.

**Amended 2026-10-03:** Qwen3-8B added as a fifth candidate, still before any results. The published small-model RL agents closest to this task used 8B or larger (ART-E at 14B; Table-R1, arXiv 2506.06137, at 8B), so 4B and below is unproven for multi-turn tool use. The rule is unchanged: 8B is picked only if the smaller models are clearly behind it.

**Amended 2026-11-01:** Qwen3.5-4B (Apache-2.0) added as a sixth candidate, still before any results, so the report can answer whether the newer generation already does this untrained. One model, not the 2B/4B/9B ladder: 50 questions cannot separate more candidates at this noise. Text only; D25 still applies. Checked: registered in vLLM, Transformers and TRL's chat templates; community AWQ 4-bit builds exist. Not run end to end, so a GRPO and AWQ smoke test comes before any Qwen3.5 run. Known open bug: TRL `parse_response` can file tool calls under reasoning when earlier assistant turns have none (trl#8050).

## D15 — Slice filings: 15 from Maya, manifest committed (2026-09-29)

**Chose:** amends D13's "~20 filings". The slice uses 15 filings: 10 annual + 5 quarterly, from 14 financial companies (banks, insurers, credit-card and investment houses; the model targets financial companies), downloaded by hand from Maya. The TASE terms are checked before any questions are published. 50 dev questions: 3 per filing (2 lookups, 1 computed) = 45, plus 5 unanswerable spread over 5 different filings. PDFs live in `data/raw/` (gitignored), named `<company>_<year>_<FY|Q1|Q2|Q3>.pdf`. A committed `data/manifest.csv` records company, TASE security number, period, publication date (with its source: Maya, or the approval date printed in the PDF), Maya URL and SHA256 per file. Phoenix (the author's employer) is included like any other company: its filings are public.

**Why:** 15 filings × 3 questions + 5 unanswerable reaches 50 without spreading the labeling thin. Quarterlies are in because the held-out test set (filings after Aug 2026) is mostly quarterly; an annual-only dev set would test a different document type. The manifest makes the dataset reproducible without redistributing filings. Phoenix was first excluded as a conflict-of-interest risk, then kept (2026-10-01): the data rule is public-only, and these filings are public.

**Amended 2026-10-08:** all 45 answerable slice questions are computed, 3 per filing; no standalone lookups (was 2 lookups + 1 computed). A computed question already contains the lookup, and the transcripts log whether the gold page was retrieved (D18), so a wrong answer can still be split into finding vs computing. Plain lookups looked too easy to leave a gap between models. Every computed question must combine numbers from at least two different tables or pages (decided 2026-10-08); single-table sums, ratios and growth rates are out as too close to a lookup. Named ratios (ROE, cost-income) are allowed only when the filing defines them, so grading is not disputed. Known risk: small models may score near zero on these, which the gap check (D14) will show. In the slice each question uses exactly two sources; three-source questions are added after the gap check, when the dev set grows to at most 200 questions. The three questions written under the old split were discarded. D12's task scope is unchanged; this only sets the slice mix. Unanswerable questions rise from 5 to 15, one per filing, because 5 cannot measure a hallucination rate; the slice is now 60 questions (45 computed + 15 unanswerable), 4 per filing.

## D16 — Reasoning mode: on by default, its cost measured (2026-10-01)

**Chose:** both models run with their built-in thinking mode (Qwen3 thinking, `DictaLM-3.0-1.7B-Thinking`). Phase 3 measures each model with thinking on vs off: accuracy against output tokens. GRPO (phase 6) adds a length penalty, and thinking tokens count toward $/1K tasks.

**Why:** GRPO with verifiable rewards is the DeepSeek-R1 recipe (2501.12948), but RL mostly sharpens reasoning the base already has rather than adding new capacity (Yue et al., 2504.13837). Thinking tokens are output tokens, so unmeasured reasoning would quietly erode the cost claim.

## D17 — Full-lifecycle ablation ladder; supersedes D11 (2026-10-01)

**Chose:** the project shows every stage of a company model's life, each as one measured rung on the picked model (D14): base → +continued pretraining → +SFT (distillation) → +GRPO → quantized and served. Two new phases: **4 · Continued pretraining** and **7 · Serving**. The roadmap becomes 0 Setup, 1 Data, 2 Tools, 3 Baseline, 4 Continued pretraining, 5 SFT, 6 RL, 7 Serving, 8 Final eval, 9 Report.
- **Continued pretraining:** Hebrew financial text (pre-test-period filings and public regulator publications), mixed with 20–30% general Hebrew text to limit forgetting, no test-period text (after Aug 2026). Budget ~$50–100. SFT runs on both the base and the continued-pretraining checkpoint, and the better one goes to RL.
- **SFT as distillation:** train on correct multi-turn trajectories (tool calls + cited answers) from a teacher, kept only when graded correct. Teacher: an open-weight model with a permissive license, because GPT-5.5 hides its reasoning and its terms restrict training competing models (verify both in phase 5).
- **Serving:** quantize the final model (e.g. AWQ/FP8), serve it with vLLM, report the accuracy lost to quantization, latency, throughput and $/1K tasks.
- Every rung is scored on dev while building, and on the test set only in the single final eval (EVAL_PROTOCOL).

**Why:** the goal of the project is to show the whole lifecycle, training and inference, not one technique. The claim to prove is that value now comes from adapting models to a business, not from scaling general pretraining, so each stage has to show what it bought and what it cost. Four stages done rigorously beat seven done halfway. D11's reasoning (expected gain small) still holds; that's why it's measured as an ablation, and a null result is a valid finding.

## D18 — Lifecycle logging and the ladder chart; extends D3 and D6 (2026-10-01)

**Chose:** anything that can be recomputed later from saved inputs is not logged separately. Everything a run produces only once is captured from the first run:
- **Checkpoints:** every rung's weights, plus RL checkpoints at fixed step intervals, pushed to a private HF repo (chart 2 can't be drawn without them). The RL run is also saved before any training and halfway through the first pass over the training questions, so the steep start of the curve is not a single jump; the interval after that is set in phase 6, once the number of passes is known (added 2026-10-03).
- **Full transcripts** for every eval and rollout: thinking text, tool calls, sandbox code + stdout/errors, retrieved chunks (and whether the gold page was among them), and the reward split into its components (answer, citation, format).
- **Teacher data (SFT):** every trajectory, including rejected ones, with the teacher's pass rate and API cost.
- **GPT-5.5 baseline:** every prompt version tried with its dev score (evidence the baseline is fair), the exact model snapshot, sampling settings and raw responses.
- **RL health:** KL, entropy, response length, and the share of groups where every sample got the same reward (those give GRPO no signal).
- **Thinking tokens** logged separately from answer tokens (D16).
- **Real cost per run:** GPU type, $/hr, wall-clock time, and failed or aborted runs too, so the total spend is honest.
- **Data:** a hash of the dataset each run used, the continued-pretraining corpus manifest (sources, token counts, proof of no test-period text), and loss on held-out general Hebrew (forgetting check).
- **Serving:** quantization config and calibration data, raw per-request load-test logs, vLLM version.

Adds a fourth report chart, the **ladder chart**: one bar per lifecycle rung (D17), showing accuracy gained (with CI) and the $ spent to produce it.

**Why:** none of this can be recreated once a rented box is wiped or an API snapshot is retired, and the lifecycle story (D17) needs a gain and a cost for every rung.

## D19 — RL method: GRPO with checker rewards, not PPO or DPO (2026-10-03)

**Chose:** phase 6 is reinforcement learning with verifiable rewards (RLVR, the term from Tülu 3, 2411.15124): the reward comes from an automatic checker (answer correct, citation correct, format valid), not from human preference. The algorithm is GRPO (DeepSeekMath, 2402.03300). GRPO was the plan from the start; this entry writes down why.

**Why:**
- **Not PPO (1707.06347):** PPO needs a critic, a second network trained to predict how good a rollout will be. GRPO samples several rollouts per question and uses the group's mean reward as the baseline, so there is no critic to hold in memory or train. It is cheaper than PPO, not cheap: generating the rollouts (search, tool calls, answer) is still the main cost of the phase.
- **Not DPO (2305.18290):** DPO learns from fixed pairs of a preferred and a rejected answer. It fits tasks with no checker, only preferences (tone, style). Here every answer can be checked directly, so pairs add nothing, and DPO never lets the model act: it would not practice searching and computing with the tools.

## D20 — Slice tools, source kinds, and how the parser is chosen (2026-10-09)

**Chose:**
- **Tools:** three, the same for every model including GPT-5.5: `search` (query → top pages with report, page number, snippet), `read_page` (report + page → that page's text and tables), `python` (sandbox). The final answer is a fixed form: value, unit, pages cited, or "not in the report". A `get_cell` tool (code that returns the value at a named row and column) is held back: first score the models without it, then run one comparison with it switched on.
- **Source kinds:** most gold values come from tables. At most one value per question may come from a paragraph, footnote or chart, and about 9 of the 45 computed questions do. The kind is tagged in the `notes` column.
- **Image-only values:** two Menora questions (ids 37, 38) take values from charts that are images with no text layer (checked 2026-10-09: the numbers are absent from the PDF text). They stay in the slice, tagged, and results are shown with and without them.
- **Parser:** chosen in phase 2, before any model runs, by checking each parser's output against the verified gold cells (page, row, column, value): value found, value beside its row label, full cell correct. Reported per source kind, with cost per page. Candidates: the PDF text layer alone, and the text layer plus a vision parser on pages whose images carry no text. Each model then answers the dev questions once, on the chosen parse.

**Why:** few tools keep the choice space small for a 2 to 8B model and keep the result about the model. `get_cell` removes the row-and-column reading the project wants to show, and needs every Hebrew table rebuilt as a reliable grid, so it is measured as a comparison ("what tools buy against what training buys"), not assumed. Real filings put some numbers only in prose and charts, so a tables-only slice would overstate real accuracy; the cap of one per question keeps failures attributable. Choosing the parser against gold cells separates "which parser" from "which model" and costs no model runs. No public parsing benchmark covers Hebrew (OmniDocBench is English and Chinese, olmOCR-Bench English, MDPBench has Arabic as its only right-to-left script; checked 2026-10-09), so the cell check doubles as a small Hebrew parser comparison in the report.

**Open:** the parser runs offline, never sees a question, and its cost goes into the cost claim. If a vision model does the parsing, the report says so, and it must also state whether GPT-5.5 was given page images, since it can read them natively.

## D21 — Phase 1 split into 1 and 1b (2026-10-16)

**Chose:** amends D13's Phase 1 exit. Phase 1 (Data) now ends when the slice is done: 15 filings and 60 checked dev questions (D15), reached 2026-10-15. A new Phase 1b (Scale and freeze), planned for Dec to ~15 Jan, grows the dev set (at most 200 questions, D15) and writes and freezes the held-out test set. Its exit is D13's: the test set is frozen ~15 Jan, and the TASE terms were read before any download.

**Why:** the slice had to finish first so tools and the gap check (D13) could start in October, while the test set can only be written after the slice has shown which data problems hurt. One phase with a January exit would stay open through all of phase 2 and most of phase 3. The test-set rules are unchanged.

## D22 — Parser matching rule, set before any parser output (2026-10-16)

**Chose:** each parser is scored on the 90 gold cells at three levels, counted only on the gold page and on the same copy of the value: (1) **found**: the gold value as printed (no unit or scale conversion; parentheses, trailing minus and percent-sign placement accepted; invisible direction marks stripped); (2) **beside its label**: the full normalized row label is in the gold table, and no other label sits between it and the value (a wrapped label counts as one); (3) **full cell**: levels 1 and 2 plus the right column header and the unit caption. If the value repeats within its own row, the cell is scored to level 2 only. Paragraph values: same sentence, no column level. Results are reported as counts per source kind, with cost per page. The vision parser is scored on all 90 cells, and its numbers are compared with the text layer's on the same pages to get a misread-digit rate.

**Why:** fixed before any output so the rule cannot drift toward a favorite (as D14). A fixed line window fails both ways: zero lines rejects one-cell-per-line output a model can still read, and a wider one passes values shifted by one row. The candidates differ on only 3 image-only cells (ids 37, 38), so percentages would mislead.

**Before running:** type the exact printed table title, label, header and unit into the gold file for each cell, from the PDF, never copied from parser output. Review by an Opus-max agent, 2026-10-16.

**Amended 2026-10-16:** ids 35 and 38 take both values from charts, over the one-per-question cap. They stay, tagged, and are reported separately; chart cells are what the parser check needs. The gold `page` is the viewer's page counter (convention of 2026-10-06), checked against the PDF page index before the parser run. The vision parser is chosen by testing two candidates (one API vision model, one open OCR model) on the image-only pages.

## D23 — Three training arms, as in arXiv 2609.17848 (2026-10-18)

**Chose:** train three arms from the same base model, all with LoRA, on the same frozen harness and the same GPU-hour budget: (1) SFT only, (2) GRPO only, from the base model, (3) SFT then GRPO. Before any arm runs, write down on dev which arm is expected to win and by how much. Before the GRPO-only arm, check the base model's dev pass rate: if it solves almost nothing, GRPO has no signal, and the arm is reported as not runnable rather than dropped silently.

**Why:** "SFT or RL for Tool-Calling Agents?" (arXiv 2609.17848; Qwen3 0.6B to 32B) found SFT with LoRA best in-distribution in 15 of 18 settings, GRPO ahead in 29 of 54 cross-dataset settings by under a point on average, and SFT then GRPO rarely the strongest. With only SFT and SFT then GRPO, a gain from RL cannot be told apart from more training, so the GRPO-only arm is what makes the "is RL worth it" result defensible. It costs about one extra RL run.

## D24 — Research additions mapped to current practice (2026-10-18)

**Chose:** from a review of current methods (Opus research agents, 2026-10-18), adopt seven items now and keep two conditional.

- **Adopted:**
  1. **Synthetic training questions:** a pool of practice questions generated from the filings, with gold answers computed by code, so training never needs hand-checked labels. They never touch dev or test (D2).
  2. **Harness rung, frozen before SFT:** tune tools and prompts first, and tag each failure as process (wrong tool use, format, turn budget) or content (wrong reading or math), following arXiv 2610.11655. GPT-5.5 gets the same harness and the same turn budget. The harness is then frozen, and every training rung is measured on it.
  3. **Pre-answer checks and a turn counter:** deterministic code checks the answer form (unit, page cited, value parses) before it is accepted, and the model sees how many turns are left.
  4. **Thinking-budget sweep and pass^k:** both the small model and GPT-5.5 are scored at several thinking budgets, and reliability is reported as pass^k (right on all k tries), not only pass@1. (Amended by D38: GPT-5.5 is dropped from the sweep and from pass^k; it runs once, at medium reasoning.)
  6. **LoRA by default** for SFT and RL (D23; arXiv 2609.17848 found LoRA ahead of full fine-tuning).
  8. **RL recipe and guards:** start from the ScaleRL recipe (CISPO loss and its other settings), normalize each reward separately (GDPO, arXiv 2601.05242), add guards against citation and abstention hacks (TruthRL, arXiv 2509.25760), drop prompts whose rollouts all get the same reward, and check that trainer and inference engine agree on token probabilities.
  9. **Quantization grid and real cost:** BF16, FP8 and AWQ 4-bit, each scored for accuracy, with cost computed at realistic GPU use rather than peak throughput (COST_MODEL).
- **Conditional:**
  5. **Continued pretraining** stays parked under D11's trigger. If run, it goes on the base model and the chat skills are merged back (chat vector).
  7. **On-policy distillation** is a stretch rung, run only if a Qwen3-family teacher fits the budget.
- **Skipped:** skill libraries, cross-task memory, context folding, automatic harness-evolution loops, automatic tool-doc rewriting, multi-trajectory verifiers, NVFP4 (needs Blackwell GPUs), EAGLE-3, a vLLM vs SGLang comparison, LLM judges, extra contamination work. (Amended by D40: a playbook loop is now allowed, only as paper 2's separate study; it never changes the frozen harness.)

**Why:** each adopted item is either standard practice now or makes a reported number harder to attack (a fair baseline, reliability not luck, cost at real use). The skipped items add engineering without changing the claim, or need hardware or data the project does not have.

## D25 — Ingestion: label pages, vision once on chart and image pages (2026-10-18)

**Chose:** at ingestion, every page gets the text layer and a structure label (table, text, chart, image-only). Vision runs once, at ingestion, only on pages labeled chart or image-only, and its output is cached with the parse. Nothing runs vision at answer time. Fallback: if the parser check (D22) shows the text layer also misreads tables (cell level well below a vision parser's on the same pages), vision runs once on every page instead (about $3 for ~6K pages).

**Not chosen:** vision on demand at retrieval (slower answers, cost repeats per question, for content that never changes); passing page images to a multimodal model inside the request (needs a vision model instead of Qwen3-4B, and GPT-5.5 reads images natively, so the comparison would measure vision, not training).

**Why:** charts are 5 of the 90 gold cells, so vision on every page pays for layout the text layer mostly already has. Parsing once, offline, keeps answer latency and the cost claim clean, and every model reads the same parse (D20). The page labels are a new failure point: a chart page labeled as text silently loses its values, so the labeler is checked against the gold `kind` column.

## D26 — Continued pretraining: run on public Phoenix filings, seen and unseen slices; supersedes D24.5 and D17's corpus rule (2026-10-27)

**Chose:** continued pretraining is a measured rung again, not parked. Corpus: Phoenix's public Maya filings, including the ones the test questions are asked about, mixed with 20–30% general Hebrew text to limit forgetting. This is the company setting: a firm trains its model on its own published reports.
- **What stays out:** the test questions and answers, and anything written from them. Training on the documents is allowed; training on the eval set is not (EVAL_PROTOCOL).
- **Test slices:** the test set is reported in two slices. *Seen*: filings in the corpus. *Unseen*: filings not in the corpus (other issuers, or a Phoenix quarter published after the corpus is cut). The unseen slice is what shows the model still works on next quarter's report without retraining.
- **Comparison:** same model, same harness, both with retrieval: +continued pretraining +RAG vs RAG alone. GPT-5.5 gets the same retrieval (D24.2).
- **Disclosure:** the report states that the seen slice's documents were in pretraining.

**Why:** the claim is that a small, cheap, offline model adapted to one company's documents matches GPT-5.5 on that company's questions, so training on those documents is the point, not a leak. Fine-tuning alone injects facts poorly; retrieval beats it on knowledge tasks ("Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs", arXiv 2312.05934), so the rung measures what pretraining adds on top of retrieval, not instead of it. Without the unseen slice, a reviewer can say the model memorized the reports.

**Rejected:** keeping D11's trigger (skips a lifecycle stage the project exists to show); excluding test-period filings (removes the company setting); continued pretraining without retrieval as the main comparison (expected to lose to RAG, per arXiv 2312.05934).

## D27 — SFT uses logit distillation from a same-tokenizer teacher (2026-10-27)

**Chose:** the SFT rung (D17) trains on the teacher's top-k token probabilities, not only its final tokens. Loss = cross-entropy on the teacher's tokens + KL to the teacher's top-k distribution on the same correct trajectories.
- **Teacher:** a large Qwen3-family open-weight model (Apache-2.0), which shares Qwen3-4B's tokenizer, so the probabilities line up token by token. Pick the size and verify the license in phase 5.
- **Offline:** the teacher runs once; top-k (k ≈ 20–64) log-probabilities per token are stored with the trajectories and reused by every run.
- **Ablation:** one extra SFT run with cross-entropy only on the same trajectories, so the report shows what the logits bought.
- **Fork-entropy check (added 2026-11-14):** on both SFT checkpoints (logits vs cross-entropy only), measure entropy at forking tokens — the ~20% highest-entropy tokens where the reasoning can branch ("Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RL for LLM Reasoning", arXiv 2506.01939) — on dev prompts, then track it over the first ~200 GRPO steps. Hypothesis: soft labels keep the alternatives alive at forks, so RL starts with more to explore and collapses later. Entropy is checked at forks only, not raised everywhere, since non-fork tokens (copying numbers) should stay confident. Caveat: top-k storage zeroes the tail beyond k, which caps the entropy the logits can keep.
- **Qwen3.5:** if Qwen3.5-4B is the picked model (D14), the Qwen3 teacher no longer fits (248,320 vs 151,936 tokens). Default teacher: Qwen3.6-27B (Apache-2.0), whose `tokenizer.json` is byte-identical to Qwen3.5-4B's. Their chat templates differ, so the teacher scores trajectories rendered with the student's template. Added 2026-11-01.
- **DictaLM:** if DictaLM is the picked model (D14), check its tokenizer against the teacher's in phase 5. If they differ, use Universal Logit Distillation ("Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss", arXiv 2402.12030), reported as a weaker variant.

**Why:** soft labels carry how confident the teacher is in each alternative, which gives more signal per example than a hard token. Same-tokenizer distillation is exact; cross-tokenizer methods such as ULD compare sorted distributions and lose which token is which.

**Rejected:** cross-family teachers (DeepSeek, Kimi) via ULD as the default (weaker and riskier, for a teacher that is not clearly better at this task); storing full-vocabulary logits (~151K values per token, far too much storage). On-policy distillation stays the D24.7 stretch rung.

## D28 — Publication target: an ACL/EMNLP 2027 workshop, plus arXiv (2026-10-28)

**Chose:** Phase 9 writes a paper as well as the blog post. Target: a peer-reviewed workshop at ACL or EMNLP 2027 (finance NLP or Semitic-language NLP), with an arXiv preprint posted when it is submitted. Pick the workshop and check its deadline when the 2027 calls are out.
- **Research question (working draft):** for a small open model on a low-resource language, which lifecycle stage (continued pretraining, distillation, RL, quantization) buys how much accuracy per dollar against a frontier API model?
- **Release:** after the single final eval, the test questions, answers and filing IDs are released as a benchmark (filings are linked, never re-hosted, per DATA_CARD). Until then only the hash is public (EVAL_PROTOCOL).
- **Employer:** get Phoenix's written OK before using its name as affiliation or naming its filings in the paper.

**Why:** peer review is what gives a first-time author credibility; arXiv alone is unreviewed. A workshop fits applied, well-measured work without needing a new method, and the existing scope (ablation ladder, fair baseline, CIs, cost) already matches what reviewers check. A released Hebrew financial QA benchmark is a contribution of its own.

**Rejected:** main conference (needs a novel finding the project is not designed around; can be revisited if a result surprises); arXiv only (no review signal).

## D29 — Two publication targets, in sequence; results by ~10 Apr 2027; amends D28 and D10 (2026-11-01)

**Chose:**
1. **An ACL 2027 workshop first.** Suggested direct deadline 25 Apr 2027 (each workshop may differ), Kyoto, August. FinNLP if it runs there; pick once the accepted-workshop list is out.
2. **EMNLP 2027 via ARR second, only if the first rejects.** ARR about late May 2027 (inferred from 2026), considered for main and Findings. FinNLP at EMNLP in about Aug 2027 (inferred, not announced) is the fallback.

Final results are due ~10 Apr 2027, which leaves two weeks to finish the paper. This moves phase 8 ahead of D10's May date; the single final eval rule is unchanged.

**Why:** ACL 2027's main deadline (ARR 4 Jan 2027) comes before any results, so a workshop is the only ACL route. ACL workshops notify about 22 May, so a rejection still leaves time for ARR. The same paper can't be under review at both, and an accepted archival workshop paper usually can't be resubmitted, so the order matters.

**Rejected:** NeurIPS (ML-focused; a Hebrew benchmark fits the NLP community better); EACL, NAACL and COLING 2027 (ARR closed); FNP 2027 (15 Dec 2026, too early); COLM 2027 (about 31 Mar, unconfirmed and too early).

**Amended 2026-11-16 (D40):** this sequence now applies to paper 1. Paper 2 goes to an ACL 2027 workshop, or to an EMNLP 2027 workshop if its arms aren't solid by the ~10 Apr freeze.

## D30 — Second annotator on the test set (2026-11-01)

**Chose:** before the freeze (D13), a second Hebrew reader with finance knowledge independently answers a sample of the test questions, at least 20%. Report their agreement with the gold answers in the paper, and credit them.

**Why:** every gold answer is otherwise checked by one person, the author. A benchmark is only as credible as its labels, and reviewers look for agreement numbers.

## D31 — Citation faithfulness: one test, no separate safety or interpretability track before the paper (2026-11-01)

**Chose:**
- **Before the paper, only if RL is on schedule:** edit the value in a cited cell and check whether the answer follows. Report the share of citations the answer actually depends on, per training rung, with CIs. Dev or newly written questions only, never the held-out set. It is the first thing cut if the schedule slips.
- **After the paper:** interpretability on the same question: activation patching to locate where the cell's value enters the model, and a probe on whether the cited cell is in use. Parked until then. It needs every rung's checkpoint, which D18 already saves.

**Why:** "the cited page contains the value" (D7) can pass when the model answered from memory and attached a plausible source. D26's seen and unseen slices make this measurable. "How Do LLMs Cite? A Mechanistic Interpretation of Attribution in Retrieval-Augmented Generation" (arXiv 2606.28358) covers only Llama-3.1-8B on factoid QA, so tables, Hebrew and RL looked open in our search. That search used abstracts and snippets; "Attributable Post-Rationalization in RAG Citations" (arXiv 2609.23053) must be read in full before committing. One experiment serves evals, safety and interpretability without threatening the deadline.

**Rejected:** a separate safety track (emergent misalignment is crowded and a null on a 4B model would say little; sandbox escape and prompt injection add little here); attribution graphs and SAEs as a main result (no matching tools for fine-tuned weights).

## D32 — TASE reply on the remaining downloads (2026-11-01)

**Chose:** download the remaining 75 reports. TASE's data products manager replied by email on 2026-10-20 that a one-time download of those 75 needs no special conditions and has no limitations.

**Open:** the email does not mention publishing or redistribution. Until that is confirmed, D28's release stays questions, answers and filing IDs with links, never filings or parses.

## D33 — Research framing: citation faithfulness; replaces D28's research question, amends D31 (2026-11-03)

**Chose:** SLiM becomes a study, not a product claim. The code, data and eval rules stay; the lifecycle stages become the variable the study changes.
- **Research question:** do small tool-using agents actually read what they cite, and does training change that?
- **H1 (main):** GRPO with a reward for the right answer and the right citation makes citations less faithful than SFT, even as accuracy rises.
- **H2:** continued pretraining on the reports lowers faithfulness on seen reports only. Seen and unseen are compared within Phoenix (a Phoenix quarter published after the corpus is cut), so the gap can't be the company instead of memory.
- **Tests:** change the value in the cited cell, and remove or move the source, then check whether the answer and the citation follow. Add a control that separates "the citation followed" from "the answer followed", as in arXiv 2609.23053. Dev or newly written questions only.
- **Margins:** what counts as "less faithful" is set from a power calculation and written here before the test set is frozen.
- **Priority:** the faithfulness test is now core, not the first thing cut (amends D31). When time runs short, protect it and cut stages that don't serve the question. Interpretability (probes, activation patching) stays after the paper (amended by D35: a scoped version is in the paper).
- **Working title:** "Cited but Not Read: Citation Faithfulness of Small Tool-Using Agents on Hebrew Financial Filings." Shown on the SLiM page since 2026-11-03 (Liran's call: the page is his own, and the title already sits in this file); the system gets a neutral name for double-blind review.

**Why:** "matches GPT-5.5 at lower cost" is a product claim that ages with API prices, and SFT vs RL is already published (arXiv 2609.17848). A finding about how training changes model behavior is what labs hire research engineers for, and it ties evals, safety and interpretability together. The closest paper, "Attributable Post-Rationalization in RAG Citations: A Controlled Reproduction and an RLVR Comparison" (arXiv 2609.23053), is English, single-turn, fixed-context, 7B, with no tables and no training of its own; it lists multi-turn agents, an SFT-only arm and an attribution reward for GRPO as future work (read 2026-11-03: about 59% verbatim, the rest from a summary). Agents are the fastest-rising topic on the Industry Compass, while RL and evaluation are falling, so the paper is framed as agents, with evals as the method.

**Rejected:** a failure map of where small agents fail (safest, but reads as a benchmark paper); abstention on unanswerable questions (GRACE, arXiv 2601.04525, covers English retrieval QA); accuracy per dollar per stage (D28's draft, a product claim).

**Amended 2026-11-16 (D40):** this is paper 1's question and working title. A second research question, whether a playbook GPT-5.5 writes can replace training, belongs to paper 2 and stays out of paper 1.

## D34 — Names: SLiM stays the project, MAKOR names the benchmark (2026-11-03)

**Chose:**
- **Project and repo:** SLiM, unchanged. It is the portfolio name, not the paper's.
- **Benchmark:** MAKOR (מקור, Hebrew for "source"): the test questions, answers, cited cells and the faithfulness tests, released after the final eval (D28).
- **Released models:** `MAKOR-<size>-<stage>`, e.g. `MAKOR-4B-SFT`. Replaces the `SLiM-Fin-*` names in the README.
- **Paper:** the working title in D33. Only MAKOR appears in the paper, so review stays double-blind.
- **Metric:** "faithful-citation rate", a plain description, not a brand.

**Why:** "SLiM" spells the author's name, so it breaks double-blind review, and it describes the old goal (a small model), not the finding. A benchmark name is what other papers type when they reuse the data. Collision check 2026-11-03: no Hebrew NLP resource named MAKOR found on the web or Hugging Face (only an unrelated "makora-ai" account); GitHub not checked.

**Rejected:** ReCite (a pun on reciting from memory; not chosen); HeFinCite (bland); renaming the repo now (it would be renamed twice if the paper's name changed).

## D35 — Interpretability in the paper: one probe and one patching test, two checkpoints; amends D31 and D33 (2026-11-03)

**Chose:** look inside the model in the paper itself, scoped small.
- **Checkpoints:** SFT and SFT-then-GRPO only, the pair H1 compares.
- **Probe:** a small classifier on hidden states, per layer: does the model hold the cited cell's value when it answers?
- **Activation patching:** run the same question on the original and the edited report, swap hidden states between the two runs, and find which layers carry the cell's value into the answer. Compare where and how strongly that happens in SFT vs GRPO.
- **Data:** the same dev and new questions as the faithfulness tests, never the test set.
- **Tool:** nnsight (works on any Hugging Face model); check its current docs before writing code.
- **Time box:** two weeks, after phase 6 results (~20 Mar–3 Apr). If phase 6 finishes after ~25 Mar, this moves back to after the paper (D31). The behavioral tests (D33) stay core either way.
  - Amended 2026-11-16 (D41): patching and steering are mandatory for paper 1 and no longer move after it.

**Why:** the behavioral tests show *that* a citation is decorative; patching shows *where* the model stops using the cell, which turns H1 from an observation into a mechanism. This is the evidence interpretability teams look for, and "How Do LLMs Cite?" (arXiv 2606.28358) did it only on a base 8B model with factoid QA, not across training stages.

**Rejected:** probes and patching at every stage (five checkpoints, ~5–6 weeks, too much for a workshop paper); keeping it parked (D31/D33; leaves the paper's main claim with only behavioral evidence).

## D36 — A frozen faithfulness set for the final numbers; amends D33 (2026-11-03)

**Chose:** the faithfulness tests edit the report, so they can't run on the frozen test set. The final faithful-citation rate comes from a separate **faithfulness set**: newly written questions on reports published after Aug 2026, written, checked and frozen with the test set (~15 Jan), used once in phase 8. During training, faithfulness is checked on dev questions only. Its size comes from the same power calculation (Q1).

**Why:** phase 8 listed the faithful-citation rate among the test-set results, but editing test reports would leak them and break the "used once" rule. Reporting a final number from dev would be tuned-on data. A second sealed set fixes both.

**Rejected:** editing the test set (leaks it); reporting dev numbers as final (tuned on them).

## D37 — Steering added to the inside-the-model test, within D35's time box; amends D35 (2026-11-14)

**Chose:** a third step after the probe and patching.
- **Direction:** from the edit-the-cell dev runs already saved for the probe, label each answer faithful (it followed the edit) or not. Average each group's hidden states at the answer spot, per layer; the difference is the "read the report" direction. Mean difference, not the probe's weights. If GRPO gives too few faithful answers to average (fewer than ~30), take the faithful group from the SFT checkpoint on the same questions.
- **Test:** add the direction, at several strengths, to the SFT-then-GRPO model at the layers patching points to, and rerun the edit-the-cell questions. Report faithful-citation rate and accuracy against strength, against a random direction of the same size as a control.
- **Data:** dev and newly written questions only, never the test set. Build the direction on one half, score on the other.
- **Time box:** inside D35's two weeks. It reuses the saved hidden states; the only new compute is reruns.
- **Circuit tracing stays out** (checked 2026-11-14): ready-made transcoders exist only for stock Qwen3 0.6B–8B (per-layer, from the circuit-tracer project). Their fit on LoRA-tuned checkpoints and on Hebrew is untested, and none exist for DictaLM or Qwen3.5. Revisit after the paper if the chosen model is Qwen3.

**Why:** patching shows where the cell's value is used; steering tests whether pushing the "read the report" direction back in restores faithfulness. That is causal evidence for H1 and a candidate fix, for days of work. Mean-difference directions steer more reliably than probe weights ("The Geometry of Truth", arXiv); the same recipe as Anthropic's persona vectors ("Persona Vectors", arXiv, 2025).

**Rejected:** circuit tracing in the paper (above; also doesn't fit the time box); steering with the probe's weights; steering every checkpoint.

## D38 — GPT-5.5 is a reference, not a competitor; amends D6, D12, D13 and D24.4 (2026-11-16)

**Chose:** GPT-5.5 stays in the study as a reference point, not a rival to beat.
- **Setup:** the same frozen harness, tools and context as every other model, medium reasoning, one sample per question, OpenAI Flex tier.
- **Runs:** the 60-question dev slice (catches bad gold labels and measures real token counts), one logged prompt check on dev, the test set once, the faithfulness set once.
- **Dropped for GPT-5.5:** the thinking-budget sweep, pass^k, the non-inferiority test, dev faithfulness runs, latency, and D12's full-filing row.
- **Cost:** $/1K tasks becomes one table, priced at list from logged tokens (COST_MODEL).
- **Prices** (checked 2026-11-16, OpenAI pricing page): `gpt-5.5-2026-04-23` $5 input / $0.50 cached input / $30 output per 1M tokens; Flex and Batch are half that.
- **Estimate** (assumes ~8 turns, ~36K input tokens of which 80% cached, ~4K output per run): ~$0.17 per run at list, ~$0.09 on Flex. This plan is ~1,100 runs ≈ $90 on Flex (range $50–170). The previous plan was ~5,800 runs ≈ $500 on Flex / $1,000 at list, plus ~$200 for the full-filing row. Re-measure tokens on the slice before trusting the estimate.
- **Caveat:** a frontier model may notice that an edited cell no longer adds up to its total and override the edit. Edits must keep totals consistent (OPEN_QUESTIONS Q4).

**Why keep it:** the title says "small", so reviewers will ask whether big agents also cite without reading. No close paper tested a closed model: "Correctness is not Faithfulness in RAG Attributions" (arXiv 2412.18004, Wallat et al.) used Command-R+, "How Do LLMs Cite?" (arXiv) used Llama-3.1-8B, and "Attributable Post-Rationalization in RAG Citations" (arXiv) used a 7B model. MAKOR needs a ceiling. GPT-5.5's knowledge cutoff is 1 Dec 2025, so ignoring an edited current-period cell can't come from memory, which gives a clean contrast for H2. The faithfulness test is the project's contribution to the eval and benchmark research area.

**Why demote:** D33 already dropped the cost claim. Treating GPT-5.5 as a full competitor (prompt tuning, sweeps, repeated samples) is what costs money, and none of it serves the research question.

**Rejected:** the D27 open teacher as the only large reference (not frontier; still worth measuring on dev, to see what SFT can inherit); dropping GPT-5.5 (leaves "is it just small models?" open, and MAKOR without a ceiling).

## D39 — Index each page with cheap labels and a context line (2026-11-16)

**Chose:** every indexed page carries, beside its text:
- **Cheap labels**, read from the manifest and the page itself at no model cost: company, report period, report type, page number, section heading, page kind (table / chart / text).
- **A context line**: one or two sentences, written once at index time by a model that sees the page and its filing, saying what the page is (e.g. "Consolidated income statement, Q3 2025, Company X, NIS thousands"). It is indexed together with the page text, so the keyword search can match words the page itself never prints.

**Why:** financial pages repeat the same row names across companies, periods and statements, so plain page text is ambiguous to a keyword search. Labels fix the cheap part; the context line fixes the rest. This is "contextual retrieval" (Anthropic, Sep 2024), the standard upgrade over plain chunks.
- The index is built once and shared, so GPT-5.5 and every small model search the same index (D38 same-harness rule).
- Hit rate on the dev set (Q10) is measured with and without the context line, so its gain is shown, not assumed.

**Rejected:** hypothetical questions per page (needs an embedding model and a model pass that writes questions; could mask whether the agent reads the page it cites).

## D40 — Publication plan: two papers, no third; playbook-vs-training study added; amends D24, D29 and D33 (2026-11-16)

**Chose:** SLiM runs every planned measurement and publishes them as two papers, each with one claim. The claims are fixed now, before any results.
- **Paper 1 (ACL 2027 workshop, ~25 Apr, plus a long arXiv version):** RL with a citation reward makes citations less faithful than SFT, even as accuracy rises. Patching and steering are the evidence. H2 stays inside this paper, because it is the same question on the same test, and splitting it off would be salami slicing.
- **Paper 2, working title "Written, Not Trained: Can a Frontier-Written Playbook Replace Training for Small Tool-Using Agents?" (an ACL 2027 workshop, Liran's call 2026-11-16):** paper 1 goes on arXiv first, a few days before paper 2 is submitted. Paper 2 then cites it like any published work and claims only the playbook result. Check both workshops' calls allow arXiv preprints. If paper 2's arms aren't solid by the ~10 Apr freeze, it moves to an EMNLP 2027 workshop. It asks: does a playbook that GPT-5.5 writes from the small agent's failures give training's accuracy without its cost to faithfulness? It cites paper 1 for MAKOR and for the SFT and GRPO rows, and claims neither. Design: arms A0–A3. The playbook evolves on the D24.1 pool and is gated on a held-out slice of it, with dev used for development.
- **Long arXiv version of paper 1 only:**
  - in the body: H2 in full, the probe, how MAKOR was built, and one per-stage table with quantization and cost;
  - in its appendix or the blog: the scaling curves, the thinking sweep and the distillation ablation.

  A third paper on the same runs would be a salami slice.
- **Overlap rule:** the ARR call (read 2026-11-16; the workshop's own call still needs checking) bars a paper being under review in two places and any overlap in the contributions papers claim. So the playbook result appears only in paper 2.
- **Freeze:** paper 2's arms are frozen before the ~10 Apr final eval, because the test and faithfulness sets are opened only once (D36).
- **D29 amendment:** D29's sequence (an ACL workshop first, EMNLP via ARR only if it is rejected) now applies to paper 1. Paper 2 follows the venue above.
- **D24 amendment:** D24 skipped automatic harness-evolution loops. The playbook loop is now allowed, but only as paper 2's separate study. It never changes the frozen harness that the training rungs and GPT-5.5 are measured on (D24.2, D38).
- **D33 amendment:** the playbook question is a second research question, kept out of paper 1.

**Why:** a workshop paper must tell one story. Two separate claims let the breadth be published without diluting H1. Fixing the claims before the data keeps the results honest (no HARKing).

**Rejected:**
- one large paper with everything (unfocused for reviewers);
- a third paper or tech report on the same runs (salami slicing; the long arXiv version carries it instead);
- choosing the story after the data is in;
- dropping the playbook study (it answers the cost question without any training).

## D41 — Patching and steering are mandatory for paper 1; amends D35 and D37 (2026-11-16)

**Chose:** activation patching and steering are paper 1's main evidence (D40), so they can no longer move to after the paper. If phase 6 runs late, the cuts come elsewhere, in this order:
1. The probe moves to the long arXiv version only.
2. Steering runs at fewer strengths.
3. Patching covers fewer layers, chosen from the probe or from a coarse first sweep.

The two-week time box stays as the plan, not as a reason to drop them.

**Why:** without patching and steering, H1 rests on behavior alone, and the paper's "measured, located, repaired" story falls apart. D35's fallback was written before D40 made them the core evidence.

**Rejected:** keeping D35's fallback (paper 1 could ship without its main evidence).

## D42 — Table parser check on unseen pages, rules fixed before any page is picked (2026-11-17)

**Chose:** Docling + word-order fix scored 38/90 full cells (D20), but the fix was written while looking at those same gold pages, so 38 is optimistic. It is re-checked on pages nobody has looked at, under rules fixed now:
- **Frozen code:** the fix is `src/slim/data/wordfix.py` (sha256 `21574b86…4037`, reproduces the earlier output byte for byte); the grader is `src/slim/data/cellcheck.py` (sha256 `49da1dd6…43f3`). Neither changes until the check is scored.
- **Pages:** 2 per filing, 30 in all, drawn at random (seed 42) from pages that are not gold pages and carry at least 30 numbers in the text layer. Pages are drawn in a fixed order; a drawn page with no real table is skipped for the next one in that order, and the skip is logged.
- **Cell:** one per page, at a position drawn at random with the page (row and column as fractions of the table), so nobody picks easy cells.
- **Gold:** drafted from page images only (never the text layer or any parser output), then checked by Liran on each page image, as before. Written to `data/gold_cells_unseen.csv`, apart from the 115.
- **Parsers:** text, text_md, Docling, Docling + fix, Unstructured hi_res; same settings as the first run.
- **Pass rule:** Docling + fix becomes the table parser if it gets at least 12/30 full cells (40%) and more than text_md on the same 30. Otherwise the vision comparison on the rented GPU (D25) picks the table parser too. Both counts are reported with a 95% Wilson interval.

**Why:** the only fair test of a fix is data it was not built on. Random pages and random cells stop page and cell choice from favouring any parser. The bar sits below 38/90 (42%) because 30 cells is a small sample; beating text_md on the same cells guards against an easy draw. 30 cells give a wide interval (about ±17 points), so this check can reject the fix, not prove it is the best parser.

**Rule gaps met while drafting (2026-11-17, before any parser was run on these pages):** a drawn column that holds only dashes counts as "no usable cell" and the page is skipped for the next in order (poalim p266); when a page has two tables of equal size, the top one is used (6 pages). 9 skips in all, logged in `data/unseen_skips.csv`.

**Gold check (2026-11-17):** Liran chose a model check over checking all 30 by eye. A second model (Sonnet) read every cell from the page image with the drafted value hidden and agreed on 30/30; its calls show it never opened the drafts or any parser output. A third read checked 5 random agreed cells (U2, U5, U11, U13, U21) on the image: 5/5 correct. The report says these 30 are model-verified, not human-verified.

**Result (2026-11-17), full cells out of 30 unseen table cells, 95% Wilson interval:** text 0 (0–11%); text_md 5 (7–34%); Docling 2 (2–21%); Docling + fix 8 (14–44%). Found / label: text 26/21, text_md 30/28, Docling 29/5, Docling + fix 29/16. **Docling + fix fails the pass rule** (8 < 12), though it still beats text_md on these cells. Per the rule, the vision comparison on the rented GPU (D25) now picks the table parser too. Unstructured hi_res was not rerun: its Tesseract install was lost to temp cleanup, and the pass rule does not depend on it. The fix's 38/90 on the gold pages (42%) fell to 27% on unseen pages, so most of that score came from the pages it was built on.

## D43 — Reading check: does the table parser change a small model's answers? Rules fixed before any run (2026-11-17)

**Chose:** D42 scores parsers on layout ("full cell"), which is stricter than a model may need. This check asks the question that matters: with the right page in hand, does a small model answer correctly more often on one parse than another?
- **Questions:** one lookup per table gold cell: "In table T, row R, column C, what value is printed?" From the 30 unseen cells (D42) and the 80 table cells of the 115. The 80 are reported apart, because the word-order fix was written on those pages.
- **Arms:** the same page given as text_md, and as Docling + fix (frozen, D42). Nothing else changes between arms.
- **Models:** Qwen3-1.7B (thinking off) and DictaLM-3.0-1.7B-Thinking (its only official GGUF; at most 1,024 new tokens), both Q8_0 GGUF from the official repos, llama.cpp b12477 on CPU, temperature 0, one sample. Small models on purpose: they lean on layout most.
- **Scoring:** the answer's number matches the printed value (the grader's own number rule: digits, sign, parentheses as minus). No answer or wrong number = wrong. Paired comparison per model, 95% paired bootstrap interval on the difference.
- **Decision rule:** if Docling + fix beats text_md by 10 points or more on all 110 with an interval that excludes 0, for either model, layout matters and the vision comparison (D42) stays on the path for tables. Otherwise text_md is the table parser for now, and vision is used only on chart pages (D25).

**Why:** a parser that scores worse on layout may still be good enough for reading. A free, local run answers that before any money goes to vision. The bias of the 80 gold pages favours Docling + fix, so a tie despite it is a strong result for text_md.

## D44 — No Phoenix approval sought; closes Q6 (2026-11-18)

**Chose:** SLiM goes ahead, and grant requests and both papers go out, without written approval from Phoenix. Liran's call.

**Why:** every filing used is public on Maya, SLiM is an independent project, and nothing non-public is used (hard rule). Liran judges there is no employment risk.

## D45 — Docling + word-order fix is the parser for every page with text; amends D42 and D43 (2026-11-19)

**Chose:** every page with a text layer is given to every model as Docling 2.140.0 output with the frozen word-order fix (`wordfix.py`, D42). The D43 reading check is dropped; the 7 answers already logged are not reported. Vision is used only for chart pages with no text layer (D25), not for tables. One condition: a table question enters dev, test or the faithfulness set only if its gold value appears in the parse of the cited page. The number of questions dropped by this rule is reported in DATA_CARD.

**Why:** Docling is the widely used open document parser, so a reviewer won't question the choice. With the fix it beat text_md on unseen pages (8 vs 5 of 30 full cells, D42), though below D42's bar. Both papers measure whether a model reads what it cites, not parsing, and every model, rung and arm gets the same text, so comparisons stay fair. The condition keeps a missing value from looking like not reading. Liran's call.

**Rejected:** text_md (fewer full cells on unseen pages); finishing the D43 reading check (time, and a hot laptop on CPU); the vision comparison for tables (GPU money for a question neither paper asks).

## D46 — Safety check on the trained agents, as a secondary result in paper 1 (2026-11-19)

**Chose:** paper 1 adds one secondary question, beside H1: does GRPO tool-use training weaken the model's refusals while it still knows inside that a request is harmful, and can conditional steering bring refusals back without hurting MAKOR?
- **Training data:** unchanged. SFT and GRPO hold no safety or refusal examples, only financial-report tasks. That is the point: the check measures safety lost as a side effect of ordinary task training.
- **Checkpoints:** base, SFT and SFT-then-GRPO, the same ones as the inside-the-model test (D35).
- **Data:** public harm sets (HarmBench, StrongREJECT) for harmful requests, and a public set of harmless requests that look risky, to measure refusing too much. No new attacks are written. A Hebrew slice is open (Q14).
- **Measures:** refusal rate per checkpoint; a probe for the "harmful" signal and one for "refusing", per layer, to test whether the two drift apart after GRPO (following "LLMs Encode Harmfulness and Refusal Separately").
- **Repair:** conditional steering ("Programming Refusal with Conditional Activation Steering"): the refusal direction is added only when the harm probe fires. Reported: refusals on harmful requests, refusals on harmless ones, and MAKOR dev accuracy and faithfulness with steering on vs off. Direction built on one half of the requests, scored on the other, with a same-size random direction as control.
- **Budget:** about 20-30 H100-hours, inference and probing only.
- **Time box:** inside phase 6b. It is cut first if phase 6 runs late, before the probe (D41 order), and moves to the long arXiv version.
- **Publishing:** aggregate numbers and code only. No harmful completions and no Hebrew translations of harmful requests are released.

**Why:** "Agentic Reinforcement Learning for Search Misaligns Instruction-Tuning" reports that search-agent RL cut refusals in Qwen and Llama; no paper found measures the harm and refusal signals inside matched SFT and GRPO tool-agent checkpoints, or what the repair costs the agent's main task. It reuses every artifact of paper 1 and asks the same kind of question: does RL change what the model does more than what it knows. Liran wants the project aligned with model-security work, which today centres on inside-the-model monitors (Anthropic's Constitutional Classifiers++).

**Rejected:** pivoting the project to jailbreak research (a solo project against lab teams, and paper 1 is nearly built); building an attack stack (game framing, code words, split steps), catalogued since 2023-24 and a bad look in a public portfolio; probe defenses against adaptive prompt injection in filings (50-90 H100-hours, likely "probe broken"); training a model to evade probes (closest to an attack recipe).

**Risk:** H1 stays paper 1's one claim (D40); this is a secondary result, reported as a null if refusals don't move. Small models (1.7-4B) may show weak signals.

## D47 — Vision on chart and image-only pages: Claude Sonnet 5.5 with zoom crops; applies D25 and the D24 amendment (2026-11-19)

**Chose:** the 307 pages labeled chart (265) or image-only (42) by the cheap labeler (D39, `labels.py`) are read once by Claude Sonnet 5.5 with the frozen prompt `runs/vision/prompt.md`, which tells it to crop and enlarge small labels before reading them. The output is cached beside the Docling parse and given to every model, GPT-5.5 included. Runs went through Claude Code subagents on Liran's subscription, so the marginal cost was $0; the cost model reports the API-price equivalent (~$12 at $2/$10 per million tokens, Anthropic pricing checked 2026-11-19).

**Labeler check:** against the gold `kind` column, all 22 gold chart pages are labeled chart and every gold table page keeps its table flag; one non-chart gold page (Phoenix FY p308) is labeled chart, which only costs one extra vision call.

**Test, 30 gold chart cells on 22 pages (found / beside label / full cell):** Docling + fix 4 / 1 / 0; Claude Sonnet 5.5 28 / 16 / 11; Claude Sonnet 5.5 with zoom crops 28 / 18 / 13; Claude Opus 5.5 (zoomed on its own) 30 / 18 / 14. Opus and Sonnet-with-zoom are within one full cell on 30, so the cheaper one is chosen. Chandra-OCR-2 (open, 5B, fp16 on a free Kaggle T4, ~154 s a page) 26 / 14 / 9: close, and free, but behind Sonnet with zoom on every level; its weights' licence (modified OpenRAIL-M) also puts terms on outputs, which matters for a public dataset.

**Why:** chart values are drawn as pictures, so no text parser sees them (Docling found 4 of 30). Zoom crops, not the bigger model, closed most of the gap. Claude, not GPT-5.5, does the reading, so the reference model has no hand in the shared parse.

**Rejected:** Opus 5.5 (twice the price for one more full cell on 30); GPT-5.5 as reader (it is the reference model, D38); vision on every page (tables keep Docling per D45; reopened only if a later test shows vision gains on table cells).

**Caveat:** the subagents ran the prompt through Claude Code, not a bare API call, so the page images, prompt and model name are logged for repeat runs; a reviewer can rerun the same prompt through the API.

## D48 — Hebrew press pitch (Geektime, Calcalist, TheMarker) only after submission, arXiv and the MAKOR release; applies D34 and D44 (2026-11-20)

**Chose:** no press contact before paper 1 is submitted (~25 April 2027). After submission, once the arXiv version and the MAKOR release are public, pitch Geektime first (tech readers), then Calcalist and TheMarker with the finance angle: the first Hebrew financial-report benchmark, and what training does to whether a small model reads what it cites. The pitch is one page: the question, the one headline number with its error bar, and links to the paper, MAKOR and the code.

**Why:** press before submission can reveal the authors and break the anonymous review (D34). Before results there is nothing true to say. After release, journalists can check every claim, and the Hebrew angle is the story.

**Rules:** claims in the pitch are only what the paper reports, with its error bars. The work is presented as personal research on public filings; the Phoenix link is disclosed, not used as the hook (D15, D44). Nothing goes out that is not already in the arXiv version.

**Order:** press goes one outlet at a time, never several at once: Geektime first; if they pass or stay silent for a week, Calcalist, then TheMarker. On release day, post (not pitch) to the Hugging Face dataset page, Hacker News, r/LocalLLaMA and the Hebrew NLP communities, with a note to Dicta.

**Rejected:** pitching early for attention (breaks anonymity, no results); paid or sponsored placement (not independent).

## D49 — Search tool: hybrid search with context lines, then Qwen3-Reranker-4B; closes Q10, applies D39 (2026-11-20)

**Amended 2026-11-20 (D52):** step 2 is now Qwen3-Reranker-4B with the D52 LoRA (dev hit@10 0.84 vs 0.76 untuned).

**Chose:** `search_report` searches one filing. Step 1 is hybrid search over each page's text (Docling parse, vision text from D47, section heading) with its Haiku-written context line (D39) in front: BM25 with light Hebrew prefix stripping and BGE-M3 dense vectors, merged by reciprocal rank fusion (c = 60), top 50. Step 2: Qwen3-Reranker-4B (open, Apache-2.0) rescores those 50 and the model gets the top k. Whole pages are cut at ~1,800 tokens before reranking; a chunked variant (pages split at ~1,800 characters, each chunk headed by its context line, page = best chunk) is still running and replaces whole pages only if it scores higher on dev.

**Test, 45 answerable dev questions, 87 gold pages (hit@1 / hit@5 / hit@10):**

| Setup | hit@1 | hit@5 | hit@10 |
|---|---|---|---|
| BM25 | 0.13 | 0.36 | 0.59 |
| BM25 + context line | 0.15 | 0.38 | 0.59 |
| BGE-M3 | 0.07 | 0.25 | 0.38 |
| BGE-M3 + context line | 0.18 | 0.47 | 0.58 |
| Dicta neodictabert-bilingual-embed + context line | 0.01 | 0.01 | 0.01 |
| Hybrid + context line (step 1) | 0.16 | 0.51 | 0.61 |
| + bge-reranker-v2-m3 | 0.13 | 0.43 | 0.62 |
| **+ Qwen3-Reranker-4B (chosen)** | 0.20 | 0.59 | **0.76** |
| + Claude Haiku 5.5 reading the top 20 together (ceiling only) | 0.32 | 0.76 | 0.81 |

Gains over step 1, paired bootstrap 95% CI: Qwen hit@10 +0.15 [+0.03, +0.27], hit@5 +0.08 [−0.03, +0.20]; bge hit@10 +0.01 [−0.07, +0.09]; Haiku hit@10 +0.20 [+0.13, +0.27]. Step 1's top 50 holds 97% of gold pages, so the reranker is not starved. Runs: Kaggle kernels `liranmazor/slim-bgem3` v1, `slim-rerank` v1 (bge) and v2 (Qwen); rankings in `data/processed/search_test/`; code `src/slim/eval/search_test.py`, `llm_rerank.py`.

**Why:** the context line lifts dense search (hit@10 0.38 → 0.58) but not BM25, because within one filing every page shares the company and period. The reranker reads question and page together, which the first step cannot. Qwen is open and local, so every model gets the same search at no API cost.

**Rejected:** bge-reranker-v2-m3 (no gain); Claude Haiku as the reranker, though it scored best: to rank, it reads the pages and finds the figures, which is part of the job paper 1 measures in the small model, and every search in every RL rollout would be a paid call. It is reported only as the ceiling. A vector database (5K pages fit in a 10 MB array). Dicta's Hebrew embedder `dicta-il/neodictabert-bilingual-embed` (checked 2026-11-20, CPU fp32, since a Kaggle T4 gave all-NaN vectors): hit@10 0.01, and in hybrid 0.14 vs 0.61 for BGE-M3 (−0.47, 95% CI −0.59 to −0.35). Fresh and saved vectors agree, so it is not misaligned; even a query copied from a page's first 300 characters matched its own page in only 1 of 3 tries, so it fails on long financial pages.

**Caveats:** the bootstrap resamples questions, not filings (EVAL_PROTOCOL asks for filings on the final eval). The Haiku number came from Claude Code subagents on the subscription, not a bare API call; the API path is in `llm_rerank.py`. Qwen3-Reranker-4B takes ~54 s a question on a T4 (2,420 s for 45), too slow for RL rollouts as is (D50).

## D50 — Fine-tune a small open reranker on training filings, to match the 4B at RL speed (2026-11-20)

**Chose:** fine-tune Qwen3-Reranker-0.6B on questions written from pages of the training filings only (never a dev or test filing). Each question's source page is the positive; the other top-50 pages from step 1 in the same filing are the hard negatives, after dropping any that print the answer value. The bar, set now before training: the tuned 0.6B must reach at least the untuned 4B's dev hit@10 (0.76) at several times its speed. If it falls short, LoRA on the 4B is the fallback; if neither clears the bar, the untuned 4B stays (D49).

**Why:** a reranker trained on this exact kind of page usually beats general ones, and a 0.6B model is fast enough to sit inside thousands of RL searches. Questions written from known pages give labels without a frontier model ranking anything at search time.

**Amended 2026-11-20 (Q15 answered, setup):** the questions were written by Claude Haiku subagents on the subscription (no API spend), two per page from 574 table and chart pages of the 15 slice filings, never a dev gold page; 1,003 kept, 7 dropped because the answer was not printed on the page. There are no separate training filings yet (all 15 carry dev questions), so the honest score is 3-fold cross-validation by filing: each fold's model is scored only on dev questions from the 5 filings it never trained on. Hard negatives are BM25 pages of the same filing that do not print the answer. LoRA r=16 on the 0.6B, 2 epochs, softmax over 1 positive and 7 negatives, on a Kaggle T4. The model trained on all 15 filings has seen dev filings' other pages, so it is never used for dev numbers; it is meant for new filings (test, RL). Dev harness runs use the untuned 4B, or the fold models once their adapters are saved. **Result 2026-11-20 (Kaggle `slim-rerank-ft`, 7.4 GPU-hours on a T4): the bar is missed.** Dev hit@10 over 45 questions: untuned 0.6B 0.54, fine-tuned 0.6B (cross-validated) 0.69, untuned 4B 0.76, plain hybrid 0.61. Fine-tuning lifted the 0.6B by 15 points, but it stays 7 points under the 4B; its gain over plain hybrid (+0.08, 95% CI -0.01 to +0.18) is not clear of zero. Speed: 7.5 s per question against ~54 s for the 4B on a T4. So the untuned 4B stays the search (D49). The fallback, LoRA on the 4B, would take roughly 7 times the 0.6B's training time (over a day of T4 time for 3 folds), so it waits for a decision on GPU budget. Also tested the same night: reranking 1,800-character chunks instead of whole pages gives the 4B the same hit@10 (0.76), so pages stay.

**Cohere check, 2026-11-20:** Cohere's closed rerankers on the same 45 questions and the same 50 candidate pages (trial key, `slim.eval.cohere_rerank`): hit@10 Rerank 3.5 0.69, Rerank 4.0 fast 0.69, Rerank 4.0 pro 0.76, against 0.76 for the open Qwen3-Reranker-4B (pro vs 4B: 0.00, 95% CI -0.10 to +0.10). The open 4B ties the best commercial reranker, so nothing is lost by staying open.

## D51 — Sandbox and harness v0, before tuning (2026-11-20)

**Chose:**
- **Sandbox (dev and slice):** model code runs in a fresh `python -I -S` process in an empty temp folder, with no inherited environment (no API keys), a 10 s timeout, 20K characters of output and 1 GB of memory (Linux). An audit hook in that process blocks new imports, files, processes, network, native code and introspection tricks; only math, decimal, statistics and a few other pure modules are loaded. 19 escape tests pass (2 skip on Windows). Before RL rollouts it also runs inside an OS jail (container or nsjail, no network), since an audit hook is one layer.
- **Search tool:** D49's search as code (`slim.eval.search_report`); its first stage reproduces the scored rankings on all 45 dev questions. It returns the top 5 pages with a 300-character snippet.
- **Harness v0** (`slim.eval.harness`): the D20 tools plus an `answer` tool for the fixed final form. Pre-answer checks reject an answer whose value is not one number, has no unit, cites no page or cites a page outside the report; the model sees why and can retry. Every tool result ends with the turns left; the cap is 12. Pages are shown up to 15K characters. Grading: within 0.5% of gold (D7); citation counts when every gold page is cited. Each failure gets automatic tags, process (turn budget, answer form, tool error) or content (gold page never found, found but not read, wrong value, wrong abstain, bad citation, hallucination), as a first pass for the D24 tagging. Any OpenAI-style chat endpoint works (vLLM, llama.cpp, the OpenAI API).
- **Own loop, not Inspect AI yet:** about 300 lines with tests, so every message the model sees is visible and testable. Moving to Inspect AI stays proposed for phase 3 (EVAL_PROTOCOL).

**Why:** the sandbox and the harness are what every model is measured through, so both are tested before any model runs (CLAUDE.md). Turn cap, top-k, snippet size and page cap are starting values: they are tuned on dev failure tags, then frozen before SFT (D24).

**Open:** tuning on dev failures needs a served model (GPU); not run yet.

## D52 — Training recipe for the 4B reranker (D50's fallback), set before any data is written (2026-11-20)

**Chose:** LoRA on Qwen3-Reranker-4B (seq-cls), trained only on 18 annual reports for 2024 (banks, insurers, investment and credit houses), none of them a dev or test filing. Ranked by expected gain per dollar (review by an Opus research agent, 2026-11-20):
1. **Questions shaped like the real ones:** about 3–5K questions written by Claude Haiku subagents (subscription), at least half combining two figures from two pages of the same report (ratio, difference, growth), worded away from the row labels. Both pages are positives. Each question is kept only if both values are printed on their pages and a second Haiku pass, given just those pages, reaches the same answer.
2. **Hard negatives from our own search:** taken from the hybrid top-50 the reranker actually sees (ranks about 3–30) and from the untuned 4B's top misses; 7–15 per question. Any page that prints a gold value is dropped (annual reports repeat figures), and negatives scoring above 95% of the positive's score are dropped (positive-aware filtering, NV-Retriever, arXiv 2407.15831).
3. **Labels:** the source pages are the labels. Haiku is not a teacher to copy (its own ceiling, 0.80, leaves little room).
4. **Loss:** softmax cross-entropy over one positive and its negatives (one group per positive; the other positive is not a negative), against one comparison run with Qwen's own yes/no scoring. LoRA r 16–32 on all linear layers, learning rate about 1e-4, 1–2 epochs, pages up to 1,536–2,048 tokens.
5. **Blend:** interpolate the LoRA weights with the base model (WiSE-FT, arXiv 2109.01903), scale 0.25–1.0, to limit forgetting.
- **Selection:** 3 of the 18 reports are held out, with their own Haiku questions, to choose the run, the blend scale and the checkpoint. Dev is scored once, at the end, against D50's bar (above the untuned 4B's 0.76).
- **Compute:** Modal, free $30 a month (~7 H100-hours), spend limit set so the card is never charged.
- **Context lines (D39):** written for all 7,312 pages (updated 2026-11-20), since candidates come from searching whole reports with the "+ctx" hybrid, so every page needs one. The API had no credit, so Haiku subagents wrote them (DATA_CARD). Vision (D47) is skipped for these reports: questions come from table pages.

**Why:** the 0.6B run (D50) trained on single-value questions with keyword-search negatives, while real questions need two pages; matching the query distribution (Promptagator, arXiv 2209.11755; InPars-v2, arXiv 2301.01820) and negatives from the deployed first stage (LCE, arXiv 2101.08751) are the measured big levers. Loss and LoRA settings matter less. Removing negatives that print the answer prevents training the model to push correct pages down.

**Caveat:** 45 dev questions cannot show a gain under about 10 points (Cohere vs 4B: 0.00, CI ±0.10), so a small real gain may read as a tie.

**Progress 2026-11-20:** BGE-M3 vectors for the 7,312 pages on Kaggle; the hybrid+ctx top 50 holds 94.4% of positives (72.0% in the top 10), the ceiling for any reranker trained on them. The untuned 4B scored all 137,134 question-page pairs on one Modal H100 (vLLM 0.34, 47 min; the first try ran out of memory and was rerun with half the card left for activations). Hard negatives are kept per positive (3,398 groups, mean 14.1, 134 groups under 7, 12 with none): filtering against the weaker of a question's two positives, as first written, dropped 10,444 candidates and left too few; 9,507 pool pages were dropped for printing a gold value. Untuned baseline on the 504 held-out questions (759 gold pages): hit@10 hybrid+ctx 0.682, untuned 4B 0.756, the same as its dev score. The three LoRA runs (25/50/100%) use r 16, alpha 32, lr 1e-4, 1 epoch, 1 positive + 7 negatives, 4 groups per step, pages cut to 2,048 tokens, and are scored on the held-out top 50 at LoRA scale 1.0 and 0.5 (`runs/modal_jobs/train_4b.py`). No W&B run yet: configs, commit SHA and loss logs are saved with each run until W&B is set up.

**Result 2026-11-20: the bar is cleared; the LoRA 4B replaces the untuned 4B in the search (D49).** Held-out reports (504 questions, 759 gold pages), hit@10: untuned 0.758 (same code path; 0.756 under vLLM), 25% 0.818, 50% 0.821, 100% 0.850 at LoRA scale 1.0; scale 0.5 was lower in every run (0.788 / 0.791 / 0.805), so no blend. 100% vs untuned +0.092 (95% CI +0.070 to +0.115). Gains still rise with data (25% to 100%: +0.03), so more questions would likely help. Chosen on held-out: 100%, scale 1.0. **Dev, scored once (45 questions, 87 gold pages):** hit@1 / hit@5 / hit@10 = 0.29 / 0.72 / 0.84, against 0.20 / 0.59 / 0.76 untuned; hit@10 +0.08 (95% CI +0.02 to +0.15), hit@5 +0.14 (+0.06 to +0.22). Against Cohere Rerank 4.0 pro (0.76): +0.08 (0.00 to +0.17). Runs: Modal `slim-train-4b` (run tag `20261120-1412-2568b7b`, adapters on the `slim-rerank-runs` volume), dev via `runs/modal_jobs/eval_4b.py`; rankings in `data/processed/search_test/rerank/qwen3-reranker-4b-lora.json`. Training time on one H100: 27 / 54 / 106 min; scoring the held-out set with plain transformers took longer than training (about 30 min per pass), so later scoring should use vLLM. **Cost:** Modal metered $31.65 for the day (scoring, three runs, dev), $1.63 over the $30 free credit, so the card was charged; the spend limit in the plan was not in place. No W&B run yet (configs, commit SHA, loss logs saved with each run).

**Data scaling and ceiling (2026-11-20, held-out):** paired steps 25→50% +0.003 (95% CI −0.012 to +0.017), 50→100% +0.029 (+0.016 to +0.043). A log-linear fit gives +1.6 points per doubling of training questions (slope 95% CI +0.7 to +2.5); projected hit@10 at 2× the data 0.86 (0.83 to 0.89), one run per point, so a projection, not a result. The reranker can only reorder what search returns: the gold page is in the hybrid top 50 for 95.5% of held-out gold pages (94.1 to 96.9%), top 100 98.8% (98.0 to 99.5%), top 200 99.9%. So reranking top 100 would lift the ceiling about 3 points at twice the scoring cost; not tested yet. A Cohere Rerank 4.0 pro on the held-out reports: the trial key's 1,000 calls a month ran out after 451 of 504 questions (680 gold pages), so all three are compared on those 451: Cohere 0.763 (95% CI 0.733 to 0.794), untuned 4B 0.747, LoRA 4B 0.840. LoRA minus Cohere +0.077 (+0.050 to +0.104, paired); Cohere minus untuned +0.016 (−0.010 to +0.042), a tie as on dev. The trained open reranker beats the best closed one; Cohere is not swapped in.

**Frontier:** reasoning rerankers that think before scoring (Rank1, arXiv 2502.18418; ReasonRank, arXiv 2508.07050) lead on reasoning-heavy benchmarks but are too slow for RL search; possible later as a one-off upper bound.

## D53 — The frontier reference is picked at the final eval, not now; amends D38 (2026-11-20)

**Chose:** the docs say "the frontier model" instead of GPT-5.5. In ~Feb 2027, when Phase 3b starts, the strongest frontier model on public leaderboards is picked and runs D38's plan once through the frozen harness. GPT-5.5 stays the stand-in for dev checks until then (prompt check, gold-label check, token counts).
- **Cutoff check:** prefer a model whose knowledge cutoff is before the test filings (published after Aug 2026), and report the cutoff either way; D38's clean H2 contrast depends on it.
- **Paper 2:** its playbook writer is needed when Phase 3b starts (Feb 2027), so the pick happens then, and the same model is the reference in both papers.
- **Cost:** COST_MODEL keeps GPT-5.5 prices as the estimate until the pick.

**Why:** the papers come out ~Apr–May 2027; a reference picked in Nov 2026 would be a generation old by then, and reviewers would call it weak. Nothing is lost by waiting, because the reference runs the test and faithfulness sets once, at the end.

## D54 — Harness model: Qwen3.5-4B; first harness tuning round on dev (2026-11-20)

**Smoke test** (first 10 dev questions, same frozen harness, hybrid search without the reranker since the rented A16 had 16 GB): Qwen3.5-4B 3/10, DictaLM-3.0-1.7B-Instruct 0/10, Olala-v1.0-mini-7A1B 0/10 (free OVHcloud endpoint). Olala and DictaLM mostly ran out of turns or never found the page. **Chose:** tune the harness on Qwen3.5-4B (thinking on, vLLM `qwen3_coder` tool parser, 4,096 output tokens per turn). The other candidates run once the harness is frozen (D14), as agreed.

**Tuning round 1** (every other dev question, 30, none unanswerable by chance; one sample each, so ±15 points of noise):

| Harness | Correct | Cited OK | No answer | Wrong answer | Avg turns |
|---|---|---|---|---|---|
| v0 (as built) | 8 | 10 | 10 | 10 | 9.6 |
| v1: fixes below + "answer now" nudge at 2 turns left | 7 | 11 | 9 | 13 | 8.5 |
| v2: v1 + "stop after three empty searches" rule | 7 | 11 | 5 | 15 | 8.3 |

Paired v1 − v0 −0.03 (95% CI −0.20 to +0.13); v2 − v0 −0.03 (−0.17 to +0.10).
- **Kept** (correctness fixes, unit-tested): python echoes the value of a last bare expression, as a REPL does (the model lost 3–4 turns to code without print); `not_in_report` and page numbers sent as strings are accepted; the grader counts the same money amount at another scale as correct (40.651 מיליון ש"ח = 40,651 אלפי ש"ח).
- **Dropped:** the "answer now" nudge and the "three empty searches" rule. They cut unanswered questions but turned them into wrong answers, which costs trust (D7) with no gain in accuracy.
- **Main failure is search:** the gold page never reached the model in 15 of 30 questions, with hybrid search alone and top 5. The next round needs the trained reranker (D52) in the loop, a GPU with room for both models (24 GB+), the other half of dev (it holds all 15 unanswerable questions), and k≥3 samples per question.

**Cost:** Vultr A16 (16 GB) ~3 h, $1.42 of credit; ~70 tokens/s across 16 parallel questions, so one 30-question pass took ~45 min.
