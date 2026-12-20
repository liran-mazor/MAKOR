# D88 check B4: does the MAKOR-Embed gain follow the training pipeline?

2026-12-05. Plan: `docs/notes/human_checks_plan.md` (B4), declared before any question was written and followed as written. Code: `slim.data.pipeline_dev` (set P), `slim.eval.analyst_ranking` (`b4_*` steps), `runs/modal_jobs/analyst_rank.py` (`--work work_b4`), all uncommitted. Results: `data/processed/analyst_qs/b4_result.json`. W&B makor-search run `082fdd451a9f` (tags b4, dev, pre-declared), at commit 9bc5543 plus uncommitted changes. Set P was frozen (SHA-256 `a754f448…ffd18b1`, appended to the plan) before any system ran; A's SHA-256 `ff149aad…b8cafb` was checked on every step.

**Setup**
- **Set P (new):** 228 questions on the 38 dev reports, written by the D52 / D77 pipeline: one batch of 12 table pages per report (3 key + 9 others, seed 0), the D52 writer prompt with only the period swapped, Claude Haiku 5.5 subagents (`claude-haiku-5-5`, self-reported; the subscription Haiku, as D52) as writer and round-trip checker.
  - 426 written → 9 failed the code checks (2 value not on its page, 7 formula) → 10 failed the round trip → 407 kept → 6 drawn per report (seed 0): 228, 113 two-page, 1.50 gold pages per question.
- **Comparison sets:** A = 232 dev analyst questions; D = 115 dev AI-written questions (`dev_questions.csv`). Their rankings are B2's cached runs, reused unchanged (A's per-system hit@10 reproduces B2 exactly; asserted).
- **Systems:** the 16 B2 systems, B2 settings. P's queries are new; page vectors are B2's / the sealed-run dev vectors. The open-embedder call re-encoded 14 B2 questions: cosine to B2's vectors ≥ 0.9998 for all 8 models.
- **Metric and bootstrap:** hit@10 any gold page, 3-seed systems averaged per question; report-clustered paired bootstrap over the 38 dev reports (both sets resample the same reports), 10K, seed 0.

**Primary.** Gap = MAKOR-Embed − BGE-M3 dense.

| Set | Gap (hit@10) | 95% CI |
|---|---|---|
| P, 228 (pipeline) | +13.4 pts | 6.9 – 20.8 |
| A, 232 (analyst) | +4.3 pts | −0.7 – 9.6 |
| **P − A (Δ)** | **+9.1 pts** | **0.5 – 18.1** |

The CI's lower bound is above 0, so by the declared rule: **pipeline bias confirmed** (narrowly: the lower bound is 0.5 pts).

**Secondary**

| Pair | Gap on P | Gap on reference | P − reference (95% CI) |
|---|---|---|---|
| (a) MAKOR stack − untrained hybrid, vs A | +8.5 | +2.0 | +6.5 (0.1 – 13.3) |
| (a) MAKOR-Embed − untrained hybrid, vs A | +6.9 | −3.9 | +10.8 (3.8 – 18.0) |
| (b) MAKOR-Embed − BGE-M3 dense, vs D | +13.4 | +2.3 | +11.1 (3.1 – 19.3) |

- **(c) Rank agreement, P vs A (descriptive):** Kendall τ-b over all 16 systems **0.689 (0.544 – 0.780)**; without the two trained systems (14) **0.789 (0.622 – 0.878)**.
- **Top system:** on P, the MAKOR stack (0.966); on A, MAKOR-Embed top 20 → Cohere rerank-v5.0-pro (0.983).

**Per system, hit@10 (point values)**

| System | P 228 | A 232 | D 115 |
|---|---|---|---|
| MAKOR stack (→ MAKOR-Rerank, 3 seeds) | 0.966 | 0.977 | 0.994 |
| MAKOR-Embed alone (3 seeds) | 0.950 | 0.918 | 0.919 |
| MAKOR-Embed top 20 → Cohere rerank-v5.0-pro | 0.925 | 0.983 | 0.974 |
| MAKOR-Embed top 20 → bge-reranker-v2-m3 | 0.917 | 0.966 | 0.948 |
| MAKOR-Embed top 20 → Qwen3-Reranker-0.6B (untrained) | 0.912 | 0.961 | 0.904 |
| MAKOR-Embed top 20 → zerank-2 | 0.908 | 0.983 | 0.887 |
| Cohere embed-v5.0-pro | 0.903 | 0.974 | 0.939 |
| Hybrid BM25 + BGE-M3 (untrained) | 0.882 | 0.957 | 0.922 |
| BGE-M3 dense (untrained) | 0.816 | 0.875 | 0.896 |
| harrier-oss-v1-0.6b | 0.811 | 0.871 | 0.861 |
| BM25 | 0.807 | 0.922 | 0.878 |
| Qwen3-Embedding-0.6B | 0.759 | 0.767 | 0.661 |
| multilingual-e5-large-instruct | 0.711 | 0.819 | 0.765 |
| EmbeddingGemma 2 | 0.711 | 0.784 | 0.774 |
| Amazon Titan v2 | 0.658 | 0.655 | 0.617 |
| OpenAI text-embedding-3-large | 0.640 | 0.659 | 0.548 |

**Odd things (for Liran to discuss before anything goes into FINDINGS)**
- **P is harder for nearly everyone except MAKOR.** The 14 untrained systems lose 5.8 pts on average (13 of 14 lower; Titan v2 +0.3) from A to P (1.5 pts from D to P); MAKOR-Embed gains 3.2. BM25 drops most (0.922 → 0.807), which fits the prompt's "do not copy the row label" rule: fewer shared words with the page.
- **On P, MAKOR-Embed alone (0.950) beats every reranker on its own hybrid top 20 except MAKOR-Rerank.** The hybrid list mixes in BM25, which is weak on P; on A and D the rerankers win. So part of the P gap is BM25's drop, not only the embedder's gain.
- **The primary clears 0 by half a point.** Δ = +9.1 with a lower bound of 0.5; a few reports drive the width (6 questions per report on P).
- **The writers saw different page text than in D52.** P's writers read the released dev corpus text (context line + heading + page + vision text); the 2024 writers read the Docling page only. The context lines were also written by Claude Haiku, so a P question can echo a context line that MAKOR-Embed indexes. Declared ("pages and page text: the released dev corpus"), but a second Haiku-written source the training questions did not have.
- **Narrow page pool.** One batch per report means P's gold pages come from only 12 table pages per report (3 of them key statements), while A's gold pages are wherever an analyst's answer is.
- **D77's extra filters were not applied** (leaked numbers, repeated values, checker ambiguity flags): the plan lists only the code checks and round trip. No drawn two-page question uses one value twice, so the repeated-value filter would have dropped nothing.
- **One writer** reported only 4 two-page questions (below the prompt's 6) on its batch, saying the clean cross-page pairs ran out; the draw still had 6 for every report.
- **Not hand-checked.** P's questions have only the code checks and the Haiku round trip; the D77 pairing audit found ~1–3% value-pairing errors in this pipeline.
- **Cohere** again reports 0 billed search units (5.87M input tokens) on the prod key; check the dashboard.

**Cost**
- Claude Haiku 5.5: $0 (subscription subagents, 76 files).
- Modal L40S: ≤ $2.1 (embed app ~1 min with cached models; 6 reranker containers, 10.5 min app wall; upper bound from wall time).
- APIs: ≈ $0.01 for 228 queries each through Cohere embed, OpenAI and Titan; Cohere rerank 228 searches (5.87M input tokens, price not checked).

## Post hoc: does word overlap explain the gap? (2026-12-05, after the result, Liran's call)

Question: P is harder for every untrained system and BM25 drops most, so is the P − A gap just rewording (fewer words shared with the page)? Overlap = share of a question's BM25 tokens found on its best gold page. P and A pooled into overlap fifths; A reweighted to P's mix of fifths; same clustered bootstrap (38 reports, 10K, seed 0). Code: `analyst_ranking b4_overlap`; `data/processed/analyst_qs/b4_overlap.json`; W&B makor-search `7288df16e720` (tags b4, dev, post-hoc).

- **Overlap is about the same:** P 0.627, A 0.603.
- **BM25 is still worse on P at the same overlap** (lowest fifth 0.47 vs 0.80), so P is harder in a way word overlap does not capture.

| Pair | Raw P − A | Overlap-adjusted (95% CI) |
|---|---|---|
| MAKOR-Embed − BGE-M3 (primary) | +9.1 | +9.3 (0.9 – 18.1) |
| MAKOR stack − untrained hybrid | +6.5 | +6.4 (0.5 – 13.1) |
| MAKOR-Embed − untrained hybrid | +10.8 | +10.4 (3.9 – 17.5) |

Reading: matching on word overlap does not shrink the gap; the rewording reading is not supported as measured. The trained model's extra edge on P is about how the pipeline writes beyond word choice (or another P property: narrow page pool, context lines). Crude measure; descriptive.

## Company-clustered sensitivity (post hoc, 2026-12-20)

The cold review asked whether report clusters are the right unit: the 38 dev reports come from 18 companies. Same bootstrap, companies resampled, seeds 0 – 4 (`slim.eval.analyst_ranking b4_issuer`, W&B d52d38319ecc).

| Gap | Δ | Report CI | Company CI (seed 0) |
|---|---|---|---|
| MAKOR-Embed − BGE-M3 (primary) | +9.1 | 0.5 – 18.1 | −0.2 – 18.8 |
| MAKOR stack − untrained hybrid | +6.5 | 0.1 – 13.3 | −0.2 – 12.9 |
| MAKOR-Embed − untrained hybrid | +10.8 | 3.8 – 18.0 | 4.9 – 16.7 |
| P − D, primary | +11.1 | 3.1 – 19.3 | 2.2 – 20.2 |

Lower ends of the primary over seeds 0 – 4: −0.1 to −0.3. Reading: consistent with the bias, not settled by B4 alone.
