# Paper 2: what to add to the sealed run, and what more money would buy

2026-11-26 · research note (not a decision) · dev and held-out data only; nothing under `data/processed/test/` or `test_drafts/` was opened. Sources: D52, D65, D70, D72, D73, D75, FINDINGS, COST_MODEL, DATA_CARD, `data/processed/stage2/*`, `src/slim/eval/{stage2,harness_job}.py`.

## 0. Two facts that shape everything below

- **The sealed search-only set is small.** 220 questions: 42 one-page, 82 two-page, 56 unanswerable, 40 cross-company (DATA_CARD). Search recall as on dev uses the 124 single-filing answerable ones (~206 gold pages), a quarter of held-out's 504. Scaling held-out's paired CIs by √(504/124) ≈ 2:

| Headline comparison | Held-out effect | Expected sealed 95% CI half-width | Power to clear zero |
|---|---|---|---|
| MAKOR stack − untrained | ~+17 pts (dev) | ~±5 | ~100% |
| MAKOR-Embed − Gemini Emb 2 (r@10) | +7.1 | ~±6.0 | ~60% |
| MAKOR-Rerank − Cohere rerank | +4.7 | ~±4.0 | ~60% |

  With clustering by filing (24 filings) the CIs widen further. So two of the three headline comparisons are a coin flip on the sealed set even if the held-out effect is real. This must be said before the look (see A3), and it is also why "more data" gains of 1–2 pts could never show on this set.
- **The harness drops most of the search evidence.** `harness_job.safe_search` keeps `search.rerank(q, cands)[:k]` (top 5) and one total time per call; the full first-stage list, the 20 reranker scores and the per-stage timings are thrown away. Fixing that is a logging-only code change, but D75 freezes "the commit that adds this note", so it needs a one-line amendment.

## 1. What to measure or log in the single sealed run

Rule of thumb: **log raw rankings and scores, decide metrics and subgroups now.** Anything computable from logs can wait; anything that is a *choice* (primary CI method, which subgroups are confirmatory, depth 50) must be in a D75 amendment before the look, or a reviewer reads it as post hoc.

### 1a. Log now, compute later (no amendment needed unless code changes)

| Item | Worth it | Cost | Later from logs? |
|---|---|---|---|
| Full ranked lists with scores per question per arm per stage: BM25 top 100, dense top 100 (cosine), RRF top 100, reranker score on every page it read | Yes, the single most important log; gives recall/hit/nDCG/MRR at any k, BM25-alone and dense-alone rows, any fusion, depth sweeps | ~MBs | That is the point |
| Query and page vectors for every open embedder (and Gemini) | Yes: any fusion or k offline, no API re-call | ~20 MB per model | Yes |
| Raw API responses (Gemini vectors, Cohere scores) with model id, response id, date, tokens billed | Yes: commercial models can change silently (D75 already worries about this) | 0 | Only if logged |
| Run unanswerable questions through search-only too, log scores | Yes: max reranker score vs answerable is an abstention-calibration story (ties to FINDINGS "helps the agent stop" and `docs/notes/novelty_abstention.md`) | minutes | Yes |
| E2E per search call: query string, full top 20 with first-stage and reranker scores, which 5 were shown, per-stage latency | Yes: "time to first gold", "was gold at rank 6–20" (would top 10 have helped?), and query replay | code change (A5) | Only if logged |
| E2E per try: turns, searches, tokens in/out incl. reasoning, stop reason (answer / abstain / turn limit / tool error), sandbox calls, sampling seed | Yes; most already in the record, check stop reason and seed | 0 | Yes |
| Environment: commit SHA, `uv.lock` hash, GPU type, vLLM/transformers versions, SHA-256 of the two test files, bootstrap seed | Yes (ARR C2/C4) | 0 | Only if logged |
| Page metadata joined per gold page: page kind (table/text/chart, the D47 labeler), main-statement flag, word overlap with question, company, sector, period type | Yes; joins are offline but freeze the definitions (A4) | 0 | Yes |

### 1b. Measure, but not on the sealed set

| Item | Why not sealed | Cost |
|---|---|---|
| Latency per query per arm (batch 1 and batched), per stage, same card; 0.6B on CPU | Latency doesn't depend on which questions; D70's same-card timing and D65's CPU latency are still open | ~$2 on dev, any time |
| Index size, build time, encode throughput (pages/s) per embedder | Same | free, from existing runs |
| $ per 1K queries per stack (GPU $/hr × time; API tokens × price, dated) | Same; COST_MODEL format | free |
| Seed variance | Already planned: embed seeds 13/14/15 and rerank s0/s1/s2 in the search-only tables (D75). Extend to all 9 seed pairs for the trained+trained cell; minutes of GPU | minutes |

### 1c. Decide now, in a D75 amendment (before the look)

- **A1. Score the reranker on the top 50 too**, and report the 2×2 at 20 and 50 pages. D65's second claim ("a trained first stage lets the reranker read 20 instead of 50 with no loss") is not in D75's arms, which fix 20 only. Cost: 2.5× reranker scoring, minutes on GPU, cents for Cohere. Score the union of top-50 lists once and re-sort per cell, as `stage2.grid_cands` does.
- **A2. Add the missing baseline rows.** BGE-M3 multi-vector (untrained), which D65 promised as "a stronger untrained baseline" but D75 omits; BM25 alone (every retrieval reviewer asks for it; free from the logs). Optional: the LoRA 4B reranker as a "does it hold at 4B?" row (~15 min of GPU).
- **A3. The statistics.** Primary CI: a paired bootstrap clustered by filing (as D70 did), with the question-level one beside it. Holm correction across the three headline comparisons (paired bootstrap plus Holm within families is current practice, e.g. "When Do Anchor-Based Pointwise LLM Rerankers Help? Retriever Quality, Statistical Scope, and Anchor Design" (arXiv 2608.10528); uncorrected multiple tests inflate type-I error, Otero et al., ECIR 2025 (arXiv 2501.03930)). State the expected CI width from §0, and that a comparison that does not clear zero is reported as "not shown on this set", not as "no difference". Held-out and sealed are reported side by side, never pooled as primary.
- **A4. Turn the dev stories into tests.** Pre-register as confirmatory, from the dev error analysis: (1) training helps more on the main financial statements than elsewhere (dev gap +22.5, CI 6.3 – 39.9); (2) more on low word-overlap pages. Everything else (per company, sector, page kind, period type, question length, numeric density, seen vs unseen company) is exploratory and labelled so. A dev finding that replicates on a sealed set is worth more to a reviewer than any new number.
- **A5. The logging commit.** One amendment line: "the code changes only what is logged (full ranked lists, scores and per-stage timings per search call); scores and outputs are unchanged", plus a test that the top 5 shown are identical before and after.
- **A6. Metric definitions.** Name the secondary metrics now so nobody can shop: nDCG@10 and MRR@10 (the BEIR/MTEB convention reviewers expect), all-gold@10 (both pages of a two-page question in the top 10; the second page is where both stacks fail on dev), and a relaxed "value found@10" (a top-10 page prints the gold value; filings repeat numbers, FINDINGS 2026-11-24). Also fix how `page_k` alternatives (`7|29`) count and whether the 40 cross-company questions enter search-only as per-filing searches (it would add ~200 searches and raise power; say yes or no now).
- **A7. Failure analysis without reading failures.** Automatic stage attribution only: gold not in the top 100 / in 100 but not 20 / in 20 but reranked out of 10, crossed with page kind. No human reads sealed failure texts (protects paper 1's rule (2) in D75).
- **A8. Query replay.** After the e2e run, replay every logged agent query through all three stacks (the D73 query-style check, on sealed). It reuses sealed questions after the look, so it is only clean if declared now.
- **A9. Seen vs unseen company.** The 2024 training reports and the Q3 2026 sealed reports share issuers; the honest framing is "unseen filings and period", with a seen/unseen-company split. Training is all annual reports and the sealed set is all quarterly: name the period-type shift now.

Skip: reasoning or LLM rerankers as arms (slow, out of the 2×2), multiple query rewrites, extra sampling seeds for the agent (3 samples already).

## 2. Data curves and "more money"

### 2a. What exists (held-out, 504 questions)

- **Embedder** (D65 step 10, run b, 3 seeds, W&B 957dc9a197ed): alone r@20 90.3 / 92.9 / 93.9% at 25 / 50 / 100% of the 2,234 questions; alone r@10 77.7 / 81.1 / 83.0; BM25 hybrid r@10 78.9 / 80.8 / 81.5.
- **Reranker**: the 81.8 / 82.1 / 85.0% curve is the **4B** LoRA (D52, one seed, base top 50), not the 0.6B. The 0.6B has no curve; its only data point is D65 step 9: +356 questions (+16%) moved it +0.3 / +0.5 pts (CIs span zero).

### 2b. Fits and projections

Script: `scratchpad/fit_curves.py` (session scratch, not committed). Per-question hits averaged over seeds; 5,000 question bootstraps. Two fits: **log-linear** (constant gain per doubling, an upper bound since recall saturates) and **decay** (each doubling adds the last doubling's gain × r, r = Δ(50→100)/Δ(25→50) fitted). CIs cover question sampling only; with three points the choice of curve is the bigger uncertainty, so read the two columns as a range.

Embedder alone r@20 (D65 metric; 93.9% today, r = 0.38):

| Training questions | Decay fit (95% CI) | Log-linear fit (95% CI) |
|---|---|---|
| 2× (4,468) | 94.3% (92.5 – 96.3) | 95.8% (93.9 – 97.5) |
| 4× | 94.5% (92.6 – 97.2) | 97.6% (95.5 – 99.6) |
| 8× | 94.5% (92.6 – 98.1) | 99.4% (96.9 – 100) |

Embedder in the BM25 hybrid, r@10 (how it is used; 81.5% today): 2× 81.7% (79.0 – 84.9) decay vs 82.7% (79.9 – 85.5) log-linear; 8× 81.8% vs 85.3%. Slope 1.3 pts per doubling (0.7 – 1.9) under log-linear.

4B reranker r@10 on base top 50 (85.0% today; one seed; decay fit not usable since the curve rose more in the second step):

| Training questions | Log-linear fit (95% CI) | Hard ceiling |
|---|---|---|
| 2× | 86.6% (83.5 – 89.5) | gold in top 50: 95.5% |
| 4× | 88.1% (84.4 – 91.7) | same |
| 8× | 89.7% (85.3 – 93.9) | same |

Slope 1.6 pts per doubling (0.7 – 2.5), as D52 found.

**Pushback on FINDINGS 2026-11-25 ("the reranker looks data-saturated").** Step 9 added 16% more questions, which is 0.21 of a doubling; at the 4B's 1.6 pts per doubling that predicts +0.34 pts, and +0.3 / +0.5 is what was measured. Step 9 had no power to see the slope, so it is consistent with *not* saturated. What it does show cleanly is targeted = random. Worth correcting the FINDINGS wording (and the "reranker looked the same" line in the embedder entry) before it reaches the paper.

**Reading:** the embedder is near its ceiling for this recipe (decay fit: +0.4 pt for 2×, +0.6 pt for 8×; the hybrid hides even that). The reranker probably still gains ~1.5 pts per doubling, so 8× might reach ~88–90%, but on a 124-question sealed set (±4 pts) none of these gains would be *clearly* visible.

### 2c. What 2× / 4× / 8× would cost (prices as of 2026-11-19 to 2026-11-25, COST_MODEL)

Assumptions: per kept question ~8K input + 1K output tokens (writing, code checks, round trip, ~15% rejected); 15 reports gave 2,234 questions after two rounds, so new questions need new reports (~150 per report); GPU at ~$2.2–2.7/hr (A100 SXM $2.19/hr, RTX PRO 6000 $2.69/hr, 2026-11-25); per 1× of data and 3 seeds: embedder ~2.3 GPU-h, 0.6B reranker ~4.7 GPU-h, teacher scoring and negatives ~1.3 GPU-h.

| Scale | Extra questions / reports | Writing: Haiku 5.5 – Sonnet 5.5 API | GPU, 3 seeds, both models |
|---|---|---|---|
| 2× | +2,234 / ~15 | $3 – $70 | ~$40 |
| 4× | +6,702 / ~45 | $10 – $200 | ~$80 |
| 8× | +15,638 / ~105 | $25 – $470 | ~$165 |

Dollars are not the constraint (8× fits the $1,200 cap); finding ~105 more pre-2025 filings without touching dev/test periods, parsing them, context lines, and checking the questions is. On the subscription the writing is $0 marginal.

### 2d. Other levers, ranked by expected gain per dollar

| Lever | Expected gain | Cost | When |
|---|---|---|---|
| 1. Train on agent-style queries (harvest the agent's own queries on training-report questions, label with the question's gold) | Largest headroom: every stack loses 9.5 – 16.3 pts r@5 on agent queries (FINDINGS D73); recovering a third would beat any data doubling. Promptagator (arXiv 2209.11755) and diverse query generation (Tamber et al., arXiv 2502.19712) show matching the query distribution is the measured lever | ~$10–20 | Future work (changes both models) |
| 2. Quarterly reports in training | Unknown; the sealed set is all quarterly, training all annual. Measure first: annual vs quarterly recall on the dev logs that already exist (free) | report work + ~$40 | Diagnostic now, training later |
| 3. Stronger teacher for the reranker (LLM listwise labels, distilled: "Rank-DistiLLM: Closing the Effectiveness Gap Between Cross-Encoders and LLMs for Passage Re-Ranking" (arXiv 2405.07920)) | Only if there is headroom: first run a frontier listwise reranker on held-out top 20 as a ceiling (~$20). The 4B teacher can't help: LoRA 0.6B already ≈ LoRA 4B (85.3 vs 85.6%) | $20 check, ~$50–150 to distill | Ceiling check now (reference row only), distillation later |
| 4. More questions on more reports (2b–2c) | Reranker ~+1.6 pts per doubling (0.7 – 2.5); embedder +0.4 – 1.8 alone, ≤1.3 in the hybrid. Query-type diversity, not count, predicts gains ("On Correlating Factors for Domain Adaptation Performance" (arXiv 2501.14466)) | $45–635 per 2×–8× | Future work |
| 5. Bigger embedder fine-tuned (e.g. Qwen3-Embedding-4B) | Scaling-law work says model size is ~1.46× as compute-efficient as unique data ("Scaling Laws For Data-Constrained Dense Retrieval" (arXiv 2611.04979); "Scaling Laws For Dense Retrieval" (arXiv 2403.18684)), but r@20 is already 94% and the untrained 4B lost on dev | ~$30–60 | Future work, low |
| 6. Bigger reranker | Measured ~0: LoRA 4B 85.6 vs 0.6B 85.3% | — | Drop |
| 7. Harder or re-mined negatives, teacher KL for the embedder | Measured 0: runs a ≈ b ≈ c (D65) | — | Drop |
| 8. Rerank deeper (50 instead of 20) | Measured +0.4 pt (86.0 vs 85.6%); deeper can hurt cross-encoders ("Drowning in Documents: Consequences of Scaling Reranker Inference" (arXiv 2411.11767)) | 2.5× scoring | Report as A1, don't adopt |

### 2e. Before the sealed run, or future work?

- **Retrain nothing before the sealed run.** The paper's claim is "does training each stage help, and do the gains add up", not the best score. Any retrain needs new dev and held-out runs, a re-freeze, and gives ≤1–2 pts that the sealed set cannot resolve, while costing the "frozen before the look" story.
- **Do before the look, no model change:** the D75 amendment (A1–A9) and the logging commit; latency, index size and $/1K queries on dev; the annual-vs-quarterly gap on dev logs; optionally the frontier listwise reranker ceiling on held-out (as a reference row, declared in the amendment if it should also run on sealed).
- **Future work (say so in the paper):** agent-query training, quarterly and other-sector training data, LLM-teacher distillation, 2×–8× data. The data curves themselves are a result: the embedder flattens, the reranker does not yet.
