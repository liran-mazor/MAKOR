# Paper 2: what else the sealed tests should report

2026-11-27 · research note (not a decision) · no sealed data read. Complements `docs/notes/paper2_sealed_extras.md` (logging, A1–A9); items already fixed there or in the brief are not repeated. Rule: "must" = cheap from existing logs or clearly expected by ACL/IR reviewers.

## Search test (615 questions, 24 reports)

| Metric | Call | Why | Source |
|---|---|---|---|
| Multiple-comparison correction (Holm on the 2–3 pre-registered headline contrasts; BH across the exploratory arm table) | must | Many arms × many metrics; unadjusted tests inflate type-I error, BH holds level with best power | Otero et al. [5] |
| Pre-registered minimum detectable effect / CI width per headline contrast | must | Sealed set is small (±4–6 pts); a non-significant result must read "not shown", not "no difference" | Miller [4]; Bowyer et al. [6] |
| Effect size with CI as the headline (Δ r@10 in pts), p-values secondary | must | Paired + clustered SEs can be ~3× naive; reviewers read deltas, not stars | Miller [4] |
| Latency p50 / p95 per stage, batch 1, fixed named hardware | must | Efficiency must sit beside accuracy for a 0.6B-vs-API claim; mean alone hides tail | Santhanam et al. [7] |
| Cost per 1K queries (GPU $/hr × time; API price, dated) | must | Same paper; trivially from per-stage ms + COST_MODEL | [7] |
| Index size (GB) and encode throughput (pages/s) per embedder | nice | Cheap, measured on dev not sealed; dense vs multi-vector vs sparse differ by orders | [7] |
| Recall@100 (first-stage ceiling for the reranker) | nice | Explains reranker gains: gold must be in the pool; free from logged lists | BEIR convention |
| Per-question-type breakdowns beyond the pre-registered groups | nice | Exploratory only, labelled so; free from logs | — |
| Win/tie/loss counts per contrast | nice | Shows whether a gain is broad or a few questions; free | — |
| Seed spread of trained models (min–max over 3 seeds) | must | Already planned (D75); a single-seed gain is the first reviewer question | [4] |
| Energy / CO₂ | skip | Not expected at ACL for inference-only comparisons; ARR checklist asks compute budget only | ARR checklist |

## Agent test (711 questions, k=3, ~50 unanswerable)

| Metric | Call | Why | Source |
|---|---|---|---|
| Over-refusal rate: "not in report" on answerable questions | must | The unanswerable metric is meaningless without its false-positive twin; free from tags | UAEval4RAG [8]; RefusalBench [9] |
| Joint answerable-acc / unanswerable-refusal pair (report both, plus one combined F1-style score) | must | Lets stacks be ranked on one axis without hiding the trade-off | [8]; Song et al. [11] |
| Reliability: pass^3 (all 3 right) next to mean@3 and pass@3 | must | Free from k=3; gap between pass@k and pass^k is the standard agent consistency claim | τ-bench [1]; Beyond pass@1 [2] |
| Bootstrap over questions with the 3 samples kept together (cluster = report) | must | Samples are not independent; averaging per question first is the right unit | Miller [4] |
| Citation precision (cited pages that are gold) vs recall (gold pages cited) | must | "Right AND cites gold" is recall-ish; over-citing is a known hack; free from logs | ALCE [3] |
| Retrieval-to-answer attribution: acc conditioned on "search showed gold" (yes/no) per stack, and the share of the stack gain explained by more gold-shown | must | The paper's causal claim is "better search → better answers"; conditional table is free | eRAG [12]; RAGChecker [13] |
| Context utilization: gold shown but answer wrong, per stack | must | Separates search failure from reader failure; same table as above | RAGChecker [13] |
| Tokens out, turns, searches, wall-clock per question (median, p95) and cost per correct answer | must | Free from logs; a stack that wins by searching 2× more must be visible | AI Agents That Matter [14] |
| Faithfulness: answer value appears on the cited page (string/number match) | nice | Cheap automatic check; LLM/NLI judge version is paper 1's job | ALCE [3]; [13] |
| AUROC of refusal using max reranker score or k=3 agreement as confidence | nice | Agent emits no confidence; proxy-based AUROC is cheap but secondary | AbstentionBench [10] |
| Per-type breakdown (one-page / two-page / math-needed / unanswerable) | nice | Free; exploratory label | — |
| LLM-judge answer scoring | skip | Numeric answers are exact-matchable; a judge adds variance and a reviewer target | — |
| Human eval of sealed outputs | skip | Breaks the no-reading-sealed-failures rule (D75) | — |

## Sources

1. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains (arXiv 2406.12045)
2. Beyond pass@1: A Reliability Science Framework for Long-Horizon LLM Agents (arXiv 2603.29231)
3. Enabling Large Language Models to Generate Text with Citations (arXiv 2305.14627), EMNLP 2023
4. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640)
5. Towards Reliable Testing for Multiple Information Retrieval System Comparisons (arXiv 2501.03930), ECIR 2025
6. Bowyer, Aitchison, Ivanova, small-data critique of CLT error bars (arXiv 2503.01747)
7. Moving Beyond Downstream Task Accuracy for Information Retrieval Benchmarking (arXiv 2212.01340), Findings of ACL 2023
8. Unanswerability Evaluation for Retrieval Augmented Generation (arXiv 2412.12300), ACL 2025 (2025.acl-long.415)
9. RefusalBench (arXiv 2510.10390)
10. AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions (arXiv 2506.09038)
11. Measuring and Enhancing Trustworthiness of LLMs in RAG through Grounded Attributions and Learning to Refuse (arXiv 2409.11242)
12. Evaluating Retrieval Quality in Retrieval-Augmented Generation (eRAG) (arXiv 2404.13781), SIGIR 2024 (from memory, not re-checked)
13. RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation (arXiv 2408.08067), NeurIPS 2024
14. AI Agents That Matter (arXiv 2407.01502), TMLR 2025
