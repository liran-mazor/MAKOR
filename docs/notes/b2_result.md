# D88 check B2: did the trained search models learn the AI writers' style?

2026-12-04. Plan: `docs/notes/human_checks_plan.md` (B2), pre-declared and followed as written. Code: `slim.eval.analyst_ranking` (`b2_*` steps) and `runs/modal_jobs/analyst_rank.py` (`--work work_b2`), both uncommitted. Results: `data/processed/analyst_qs/b2_result.json`. W&B makor-search run `30493d8d954e` (tags b2, dev, pre-declared), at commit 46aaa82 plus uncommitted changes. Both question-file SHA-256 hashes were checked before any system ran: held-out `cefc8276…0d699` and dev `ff149aad…b8cafb`.

**Setup**
- **Questions:**
  - Analyst set: 292 (the 60 held-out from check B, plus 232 dev).
  - AI-written set: 619 (504 held-out, plus the 115 in `data/dev_questions.csv`).
  - Together they cover 41 reports.
- **Metric:** hit@10, meaning any gold page in the top 10. For systems with 3 seeds, hits are averaged over the seeds for each question.
- **Bootstrap:** clustered by report, 10K resamples, seed 0. Each resample draws the 41 reports, then draws each set's questions within every drawn report. The reports are shared by both sets, so both sets resample the same reports.
- **Held-out:** the 60 and 504 rankings are check B's cached runs, reused unchanged.
- **Dev:** all 16 systems were rerun with the held-out settings.
  - Page text: the sealed-run dev corpus (11,079 pages, the same format as held-out).
  - Cohere and OpenAI: page vectors reused from the D77 dev rehearsal. Everything else was encoded fresh.
- **The dev runs reproduce the D77 dev rehearsal** on the 115 AI-written questions:
  - first-stage top-10 overlap is 0.97 – 1.00 on average;
  - reranker scores correlate at Pearson ≥ 0.995 per question.

**Primary.** Gap = MAKOR-Embed − BGE-M3 dense.

| Set | Gap (hit@10) | 95% CI |
|---|---|---|
| AI-written, 619 | +9.8 pts | 2.2 – 13.9 |
| Analyst, 292 | +4.6 pts | −0.1 – 9.5 |
| **AI − analyst** | **+5.2 pts** | **−3.0 – 10.8** |

The CI includes 0, so the verdict is **no style effect shown**.

**Pre-declared sensitivity (dev only: 232 analyst vs 115 AI-written).** AI − analyst = **−2.0 pts (−8.6 – 4.6)**, so no effect.
- AI-written gap: +2.3 (−1.8 – 6.9)
- Analyst gap: +4.3 (−0.9 – 9.7)

**Secondary**

| Pair | AI gap | Analyst gap | AI − analyst (95% CI) |
|---|---|---|---|
| MAKOR stack − untrained hybrid | +7.1 | +1.9 | +5.2 (0.7 – 9.9) |
| MAKOR-Embed − untrained hybrid | +4.1 | −4.7 | +8.8 (2.2 – 13.6) |

- **Rank agreement:** Kendall τ-b of the 16-system hit@10 order, analyst 292 vs AI-written 619, is **0.790 (0.638 – 0.849)**. On dev only it is 0.745 (descriptive).
- **Top system:**
  - On analyst questions, two systems tie at 0.976: MAKOR-Embed top 20 → Cohere rerank-v5.0-pro, and → zerank-2.
  - On AI-written questions, the MAKOR stack is top at 0.973.
- **Held-out only (descriptive; it reproduces the post-hoc check):** primary AI − analyst is +5.9 (−6.1 – 17.1).

**Per system, hit@10 (95% CI)**

| System | Analyst 292 | AI-written 619 |
|---|---|---|
| MAKOR-Embed top 20 → Cohere rerank-v5.0-pro | 0.976 (0.950 – 0.996) | 0.958 (0.923 – 0.990) |
| MAKOR-Embed top 20 → zerank-2 | 0.976 (0.950 – 0.996) | 0.932 (0.883 – 0.955) |
| Cohere embed-v5.0-pro | 0.969 (0.940 – 0.993) | 0.905 (0.869 – 0.951) |
| MAKOR stack (→ MAKOR-Rerank, 3 seeds) | 0.968 (0.937 – 0.993) | 0.973 (0.945 – 0.997) |
| MAKOR-Embed top 20 → Qwen3-Reranker-0.6B (untrained) | 0.956 (0.920 – 0.985) | 0.914 (0.866 – 0.953) |
| Hybrid BM25 + BGE-M3 (untrained) | 0.949 (0.913 – 0.980) | 0.901 (0.867 – 0.942) |
| MAKOR-Embed top 20 → bge-reranker-v2-m3 | 0.949 (0.909 – 0.984) | 0.908 (0.877 – 0.954) |
| BM25 | 0.914 (0.869 – 0.955) | 0.853 (0.810 – 0.904) |
| MAKOR-Embed alone (3 seeds) | 0.902 (0.855 – 0.944) | 0.942 (0.896 – 0.972) |
| harrier-oss-v1-0.6b | 0.870 (0.811 – 0.922) | 0.803 (0.754 – 0.877) |
| BGE-M3 dense (untrained) | 0.856 (0.801 – 0.911) | 0.845 (0.811 – 0.904) |
| multilingual-e5-large-instruct | 0.805 (0.743 – 0.866) | 0.732 (0.684 – 0.793) |
| Qwen3-Embedding-0.6B | 0.764 (0.699 – 0.826) | 0.669 (0.608 – 0.725) |
| EmbeddingGemma 2 | 0.750 (0.677 – 0.825) | 0.662 (0.621 – 0.771) |
| OpenAI text-embedding-3-large | 0.664 (0.587 – 0.737) | 0.614 (0.531 – 0.659) |
| Amazon Titan v2 | 0.634 (0.553 – 0.713) | 0.580 (0.532 – 0.643) |

**Odd things (for Liran to discuss before anything goes into FINDINGS)**
- **The two AI-written sets are not the same kind of question.**
  - The 504 held-out questions come from the same generator as MAKOR's search training data (`rerank_train_v2`).
  - The 115 dev questions are the hand-built computed-QA set (`dev_questions.csv`, two cited values each).
  - On the dev AI-written set, MAKOR-Embed barely beats BGE-M3 (+2.3) and loses to the untrained hybrid. The large gains appear only on the 504 training-generator questions.
- **The pooled sets weight reports differently.** The AI set is 81% held-out questions and the analyst set is 79% dev questions. So the pooled primary partly compares held-out against dev.
  - The dev-only sensitivity removes that mix and shows no effect.
  - The two significant secondaries likely reflect the training-generator vs everything-else split, not AI vs human style in general.
- **Titan input cap:** 8 dev pages exceeded Titan's 8,192-token cap. They were cut in 20% steps until accepted, as `industry._openai` does (`work_b2/vec/titan-v2/cuts.json`). This only affects Titan's row.
- **Cohere costs:** the Cohere prod key reports 0 billed search units, the same as in check B. Check the dashboard for the real figure.

**Cost**
- Modal L40S: $3.29 in total. That covers dev page encoding for 8 open embedders, one reranker job aborted before its 1-hour timeout, and 7 rerankers run in parallel containers.
- APIs, estimated under $2 in all:
  - Cohere rerank-v5.0-pro: 347 searches.
  - Cohere and OpenAI: 347 queries each.
  - Titan v2: 11,079 pages and 347 queries. The account is throttled to about 65 pages per minute, so this took about 3 h.
