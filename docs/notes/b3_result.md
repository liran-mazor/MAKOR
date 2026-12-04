# D88 check B3: do SEC staff-comment questions rank the search systems like the AI-written ones?

2026-12-04. Plan: `docs/notes/human_checks_plan.md` (B3), pre-declared and followed as written. B3 was declared after the B2 result was seen, so it is confirmatory in form only. Code: `slim.eval.sec_ranking` (GPU / local systems, all declared numbers) and the `b3_api` step in `slim.eval.analyst_ranking` (the 4 API systems); Modal job `runs/modal_jobs/analyst_rank.py --work work_b3`, unchanged from B2. All uncommitted. Results: `data/processed/sec_qs/b3_result.json` (API rows: `b3_api.json`). W&B makor-search run `a5263dbd8e48` (tags b3, dev, pre-declared); API step `0ef617a94f51`. Commit 838af4c plus uncommitted changes. The SEC file's SHA-256 (`a6555037…e697fb`) was checked before any system ran.

**Setup**
- **Questions:** 237 SEC staff-comment questions on the 38 dev reports, against B2's 619 AI-written and 292 analyst questions (41 reports in all).
- **Systems:** the same 16 as B2, all present. Settings, seeds and query instructions are B2's; only the SEC queries are new. Page vectors are B2's dev vectors (`analyst_qs/work_b2/vec`; sealed-run dev vectors for Cohere and OpenAI).
- **Metric:** hit@10, any gold page in the top 10; 3-seed systems averaged per question.
- **Bootstrap:** 10K, seed 0. Each resample draws reports from the union of 41, then each set's questions within every drawn report. The 3 reports without SEC questions add nothing to the SEC side.
- **Setup checks:**
  - B2's AI-written and analyst hit matrices were rebuilt and match `b2_result.json` (max difference 5e-5).
  - 14 B2 dev queries re-encoded with the SEC batch: cosine to B2's vectors ≥ 0.998 for every embedder.
  - 10 B2 dev rerank items re-scored: Pearson 1.000 for all 6 open rerankers.

**Primary**

| Comparison | Kendall τ-b | 95% CI | Bar |
|---|---|---|---|
| SEC 237 vs AI-written 619, 16 systems | **0.778** | 0.644 – 0.869 | 0.6 |

τ-b clears the bar, and so does the CI's lower end: **the SEC questions rank the 16 systems like the AI-written questions.**

**Secondary: style test.** Gap = MAKOR-Embed − BGE-M3 dense.

| Set | Gap (hit@10) | 95% CI |
|---|---|---|
| AI-written, 619 | +9.8 pts | 2.3 – 13.9 |
| SEC, 237 | +2.8 pts | −0.7 – 7.0 |
| **AI − SEC** | **+6.9 pts** | **−1.3 – 12.5** |

The CI includes 0, so **no style effect shown**, as in B2 (AI − analyst +5.2, −3.0 – 10.8).

**Descriptive.** τ-b SEC vs analyst 292 is **0.878 (0.704 – 0.919)**. Top system on SEC: MAKOR-Embed top 20 → Cohere rerank-v5.0-pro at 1.000.

**Per system, hit@10**

| System | SEC 237 (95% CI) | AI-written 619 | Analyst 292 |
|---|---|---|---|
| MAKOR-Embed top 20 → Cohere rerank-v5.0-pro | 1.000 (1.000 – 1.000) | 0.958 | 0.976 |
| Cohere embed-v5.0-pro | 0.996 (0.982 – 1.000) | 0.905 | 0.969 |
| MAKOR stack (→ MAKOR-Rerank, 3 seeds) | 0.994 (0.979 – 1.000) | 0.973 | 0.968 |
| MAKOR-Embed top 20 → zerank-2 | 0.992 (0.972 – 1.000) | 0.932 | 0.976 |
| Hybrid BM25 + BGE-M3 (untrained) | 0.975 (0.945 – 0.996) | 0.901 | 0.949 |
| MAKOR-Embed top 20 → bge-reranker-v2-m3 | 0.975 (0.945 – 0.996) | 0.908 | 0.949 |
| MAKOR-Embed top 20 → Qwen3-Reranker-0.6B (untrained) | 0.966 (0.933 – 0.992) | 0.914 | 0.956 |
| MAKOR-Embed alone (3 seeds) | 0.965 (0.935 – 0.989) | 0.942 | 0.902 |
| BM25 | 0.962 (0.925 – 0.991) | 0.853 | 0.914 |
| BGE-M3 dense (untrained) | 0.937 (0.893 – 0.975) | 0.845 | 0.856 |
| harrier-oss-v1-0.6b | 0.916 (0.869 – 0.957) | 0.803 | 0.870 |
| multilingual-e5-large-instruct | 0.894 (0.841 – 0.942) | 0.732 | 0.805 |
| EmbeddingGemma 2 | 0.806 (0.735 – 0.871) | 0.662 | 0.750 |
| Qwen3-Embedding-0.6B | 0.789 (0.711 – 0.864) | 0.669 | 0.764 |
| OpenAI text-embedding-3-large | 0.776 (0.699 – 0.849) | 0.614 | 0.664 |
| Amazon Titan v2 | 0.705 (0.620 – 0.787) | 0.580 | 0.634 |

Post-B2 rows (Qwen3-Embedding-8B, the Hebrew challenge winner, harrier-27b, Qwen3-Reranker-8B) are left out: no SEC scores for them existed when the report ran.

**Decisions made during the run**
- **Reranker candidate lists.** The open rerankers (MAKOR-Rerank, Qwen3-Reranker-0.6B, bge-reranker, zerank-2) score the B2-path top 20, built from GPU fp16 MAKOR-Embed query vectors. The Cohere reranker (API step) scored a top 20 built from CPU fp32 vectors of the same model. The two lists have the same 20 pages on 234 of 237 questions; mean overlap 0.999, minimum 19 of 20. Not re-run.
- **Query encoding.** Only the SEC queries were encoded (`embed`); B2's dev page vectors were reused, not re-encoded (`embed_dev`). The query check above shows the vectors match B2's setup.

**Odd things (for Liran to discuss before anything goes into FINDINGS)**
- **SEC questions are easier.** Every system scores higher on SEC than on either other set, and 9 of 16 are at 0.96 or above. The top of the order is compressed near the ceiling, so τ-b leans on the weaker embedders.
- **BM25 does well on SEC** (0.962: above BGE-M3 dense at 0.937, and only 0.3 pts below MAKOR-Embed's 3-seed mean). This suggests SEC-derived questions share more words with the page than AI-written ones; the plan's 1.11 gold pages per question may also flatter single-page lexical hits.
- **MAKOR-Embed's gain shrinks again off the training generator:** +2.8 on SEC, +4.6 on analyst, +9.8 on AI-written. That is the same pattern as B2; the AI − SEC CI includes 0.

**Cost**
- Modal L40S at ~$1.95/hr: ≤ $3 (query encoding ≈ 20 min on one container including model loads, ≈ $0.65; 6 rerankers in parallel containers, ≤ 12 min wall each, ≤ $2.3). Upper bound from wall times, not the Modal dashboard.
- APIs: see the API step (Cohere rerank 6.27M input tokens).
