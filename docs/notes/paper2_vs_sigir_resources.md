# Paper 2 vs accepted SIGIR Resource papers (2025–2026)

2026-12-03 · research note (not a decision) · nothing under `data/processed/test/` opened; no sealed analysis proposed.

**Sources:** SIGIR 2025 accepted papers page (sigir2025.dei.unipd.it/accepted-papers.html), SIGIR 2026 printed program (sigir2026.org/SIGIR2026_program.pdf, papers tagged `[Resource]`), the arXiv versions of each paper, and the dataset pages (Zenodo, HF, GitHub). The ACM DL TOC for SIGIR '26 (10.1145/3805712) returned 403, so tracks come from the program. **Not verified (paywalled or not on arXiv):** KCC's kappa value, CTCL's topic and trial counts and its agreement numbers. Those cells say so.

**Selection:** 11 retrieval benchmarks or test collections, 8 from 2026 and 3 from 2025. Non-English, domain-specific and finance papers came first. **Neither year accepted a page-level or visual-document collection in the Resource track.** The nearest page-level financial benchmark is VisR-RAG-Fin (arXiv 2610.24822), at SIGIR-AP 2026 main track, not SIGIR. Our closest-resource table has to cite it.

## (a) Comparison

### Table 1: what the collection is and how it was labelled

| Paper (venue) | Lang · domain | Queries · docs | Queries and labels made by | Human agreement |
|---|---|---|---|---|
| JFinTEB: Japanese Financial Text Embedding Benchmark (arXiv) · '26 | ja · finance | 4 retrieval tasks, test 240 – 1,192 pairs each | Reused FAQ/regulatory sets plus Wikipedia/Wikinews pairs built "with no manual annotation" | none |
| KCC: Korean Civil Case Dataset for Legal IR · '26 | ko · civil law | 2,942 query–candidate pairs from 38,372 decisions | Legal professionals, 4-level graded labels | IAA reported by legal professionals (value not verified) |
| MIRA: An LLM-Assisted Benchmark for Multi-Category Integrated Retrieval (arXiv) · '26 | de/en · social-science search | 200 topics · 468,769 docs · 85K judgments | Topics from real query logs; gpt-5-mini wrote the narratives and judged the pools | 4 experts re-judged 10% of topics; quadratic-weighted κ 0.86 human vs LLM |
| FinAuditing (arXiv) · '26 | en · US-GAAP XBRL | 1,102 items · 218 filings | Derived from SEC DQC error messages; GPT-4o-mini parsed them | 50% double-checked by humans; no κ |
| LiveRAG: A diverse Q&A dataset… (arXiv) · '26 | en · web (FineWeb) | 895 Q&A | DataMorgana (Claude 3.5 Sonnet), fully synthetic, then manually filtered | none; IRT difficulty from 2PL fits on challenge runs |
| WebFAQ 2.0 (arXiv) · '26 | 100+ langs · web FAQ | 198M QA pairs; 1.25M hard-negative queries | Mined from schema.org markup; LLM-labelled topics | none |
| CTCL: Cross-Language Benchmark for Matching Patients to Clinical Trials · '26 | 7 langs · clinical trials | TREC CT 2021 topics and corpus (counts not verified) | Machine translation, checked by medical experts; TREC qrels kept | expert annotation (statistics not verified) |
| Multilingual and Domain-Agnostic ToT Query Generation (arXiv 2604.21096) · '26 | zh/ja/ko/en · Wikipedia | 5,000 queries per language · 0.65 – 1.39M docs | GPT-4o simulated queries | **validated by system ranking**: Kendall τ 0.52 – 0.75 vs real CQA queries over 27 systems |
| LexRAG (arXiv) · '25 | zh · legal consultation | 5,065 queries (1,013 dialogues) · 17,228 articles | 11 legal experts wrote the queries and picked the articles (BM25 candidates, GPT-4o-mini prompts as inspiration) | cross-review until annotators agreed; no κ |
| WebFAQ (arXiv) · '25 | 75 langs · web FAQ | 96M QA pairs; 20 retrieval sets | Mined from FAQ markup | 2K samples inspected by hand; no κ |
| Tip of the Tongue Query Elicitation for Simulated Evaluation (arXiv) · '25 | en · movie/landmark/person | 450 LLM queries + 584 human-elicited | GPT-4o simulated queries, plus humans in an induced ToT state | **τ 0.57 – 0.76 vs real queries over 40 systems**; the human-elicited set is a second check |
| **MAKOR-Search (ours)** | **he · TASE financial reports, page-level** | **3,344 released (2,234 / 504 / 115 / 491) + 124 private · 80 filings, 22,143 pages** | **Claude wrote the questions from table pages; label = the cited page; code value check + round trip; dev checked by hand by the author** | **no human–human κ. Pairing audit 0.8% clear errors (CI 0.0 – 4.6%); author agreed with the model on 58 / 58; two LLM judges agreed on 95% for other-pages** |

### Table 2: how it was evaluated and released

| Paper | Baselines (count · types) | Trained models released | Stats | Release |
|---|---|---|---|---|
| JFinTEB | 14 · dense only (one API: OpenAI); no BM25, no rerankers | no | std of differences; no tests | GitHub + HF |
| KCC | traditional IR, neural rankers, LLM prompting (count not verified) | not stated | not verified | public (host not verified) |
| MIRA | 4 · BM25, RLM, ColBERT, MonoT5; LLM rankers left out for cost | no | paired t-tests | GitHub; CC BY 4.0 |
| FinAuditing | 13 LLMs zero-shot (1 commercial); no retrievers | no | none | HF + GitHub |
| LiveRAG | challenge systems + GPT-4.1 + 4 Llama | no | IRT, Kendall τ; no CIs | HF |
| WebFAQ 2.0 | 6 · BM25 + XLM-R base + 4 fine-tuned variants | base model + classifiers | none | HF + GitHub; CC BY 4.0 |
| CTCL | 14 embedding models | not stated | not verified | Zenodo DOI 10.5281/zenodo.18503690 + GitHub |
| ML ToT | 27 systems (lexical, dense, GPT-4o), used to validate the queries | no | correlations only | Zenodo + ir_datasets + GitHub |
| LexRAG | 4 retrievers (BM25, 2 dense, OpenAI) + 7 generators | no | none | GitHub |
| WebFAQ | BM25 + 3 embedders + fine-tuned XLM-R + hybrid | not stated | none | HF + GitHub |
| ToT elicitation | 40 systems for validation | no | τ / r with p < 0.01 | TREC ToT 2024 track, GitHub |
| **MAKOR** | **~16 · BM25, BGE-M3 dense and multi-vector, hybrid RRF, 4 commercial embedders (Gemini, Cohere, Voyage, OpenAI), 5 rerankers (Cohere, Voyage, Jina listwise, bge, zerank-2); 2 visual retrievers, whole-report Sonnet and a grep agent as exploratory rows on held-out/dev** | **yes, 2 (embedder + reranker), with seeds** | **report-clustered paired bootstrap CIs, Holm/BH, minimum detectable effect, seed min – max, pre-declared** | **HF with PDFs, TREC qrels, loader, Croissant, canary; DOI and ir_datasets not yet** |

## (b) Where we stand against the typical accepted paper

**The typical accepted paper:**
- **Size:** a few hundred to 5K queries.
- **Baselines:** 4–14, mostly dense, rarely a commercial reranker.
- **Statistics:** no CIs. Only 2 of 11 run any significance test.
- **Models:** none trained or released.
- **Release:** GitHub + HF. A Zenodo DOI or ir_datasets entry in 2 of 11, and Croissant in none.
- **Synthetic queries are accepted** (LiveRAG, both ToT papers, and in 2025 the PILs of Knowledge synthetic QA benchmark). But each accepted one shows how the synthetic part was validated:
  - human κ on a sample (MIRA)
  - system-ranking correlation against real queries (both ToT papers)
  - expert writers (LexRAG, KCC)
- **JFinTEB is the precedent that helps us most.** It is a non-English financial retrieval benchmark, accepted at SIGIR 2026 with no human labels, no BM25, no tests and no trained models.

**Above the typical paper:**
- Statistical rigour: clustered bootstrap CIs, multiple-comparison correction, pre-declared tests, seeds. None of the 11 comes close.
- Breadth of baselines: commercial embedders and rerankers, a listwise LLM reranker, late interaction, visual retrievers, a whole-report frontier ceiling.
- Trained models released, with a 2×2 showing what each one adds.
- Contamination control: a time-split sealed set with hashes frozen before any model ran. No one else has this.
- Cost and latency per 1K queries; downstream agent effect.
- Release completeness: the PDFs ship, plus a canary, a loader and Croissant.

**Below the typical paper:**
- **Human labels.** None of our test labels comes from a human other than the author, and there is no human–human or human–LLM κ. Every human-validated paper above (MIRA, KCC, LexRAG, CTCL) has outside experts.
- **Synthetic-query validity is not shown.** Neither ToT paper would have been accepted without its τ against real queries. Our agent-query replay (+6.7, CI 5.3 – 8.3) is real-query evidence, but it is on sealed and is not framed as a validation.
- **Incomplete qrels, shown by our own data.** One gold page per question; the post-hoc recount cuts the headline gain from +10.8 to +5.0.
- **Scale.** 80 filings, and search runs inside one filing of about 150 – 460 pages. A reviewer used to 0.5M – 1.4M-document corpora (MIRA, ToT) may call the task small.
- **Single author, one domain, one language**, and 124 of the 615 headline questions are not in the release.

## (c) The gaps most likely to decide accept or reject

| # | Gap | Fix | h | Without sealed? |
|---|---|---|---|---|
| 1 | **No outside human agreement number** on questions or qrels | One Hebrew-reading annotator with a finance background, other than Liran, blind-checks ~100 random held-out + train questions (answerable? right pair? gold page right?). Report error rate with CI and Cohen's κ against the author or the model check. MIRA's κ 0.86 on 10% is the bar. | 8–10 (+ recruiting) | **Yes** |
| 2 | **Synthetic questions not validated against real queries** | Hand-write ~60 analyst-style questions on held-out. Score the ~16 systems on them and on the 504 synthetic ones. Report Kendall τ between the two system rankings, the way both ToT papers do. On the sealed side only cite the pre-declared agent-query replay as it already stands. | 10–12 | **Yes** (held-out only; dev stays for error analysis) |
| 3 | **Incomplete qrels and LLM-judged alternative pages** | Extended qrels already exist for held-out/dev. Add a human check of the LLM judges on a ~80-page sample (κ human vs judge, plus planted false-yes controls, which the recount lacked). Report strict and extended numbers side by side on held-out. On sealed the +5.0 recount stays in limitations, labelled post-hoc; nothing new. | 5–6 | **Yes** |
| 4 | **The resource does not match the headline** (615 in the paper, 491 shipped) | Describe it, and commit to releasing the 124 at paper 1's final eval with hashes. A 491-only score would be a new cut of sealed, so it is not allowed. Liran decides whether the 124 can ship by camera-ready (30 Apr). | 1 | Describe only |
| 5 | **Persistence and loaders** | Zenodo or HF DOI, an ir_datasets entry, version tag, maintenance plan. CTCL and ML ToT both had these. | 4–6 | **Yes** |

Gaps 1–3 are the ones that decide. Gaps 4–5 are cheap hygiene that a reviewer would otherwise mark down on availability.

## (d) One honest sentence

MAKOR is far more rigorous than the typical accepted SIGIR resource paper on statistics, baselines, released models and contamination control, but it is weaker on the one thing those papers almost always have for LLM-built data: an outside human check with an agreement number, or a validation against real queries. Our own recount also shows the single-page qrels miss about half the gain, so acceptance probably turns on closing gaps 1–3, not on more results.

## Fallback venues (SIGIR 2026 workshops; 2027's list is only set after the 15 Jan proposal deadline, and workshop papers are due ~17 Apr, after the 5 Apr notification)

| Workshop (SIGIR 2026) | Topic | Archival? | Fit |
|---|---|---|---|
| **SynthIR**: First Workshop on Synthetic Content in IR Ecosystems | Evaluation validity, provenance and trust of AI-generated content in IR | Unclear: cited as "SIGIR 2026 Workshops" proceedings; submissions are short analysis notes | **Best topical fit.** An LLM-written benchmark, the right-values-wrong-pair failure, and the other-pages finding |
| ReNeuIR: Fifth Workshop on Reaching Efficiency in Neural IR | Efficiency, cost and latency of neural IR | CEUR in 2024; 2026 publisher not confirmed; 6-page posters | Small trained stack vs APIs, $ per 1K queries |
| EvalMG: Second Workshop on Evaluation of Multimodal Generation | Evaluating multimodal generation | Has a non-archival track (archival option unconfirmed) | Weak; only the visual-retriever failure |
| AgentSearch: Indexing, Retrieval, and Ranking of AI Agents | Retrieval *of* agents | Non-archival | Poor fit despite the name |
| Low-Resource Environments track (SIGIR 2025; a Low-Resource session at SIGIR 2026) | IR in low-resource settings | 2-page presentation proposals (2025) | Hebrew is mid-resource; weak |

A workshop is a weaker fallback than an archival resource track: CIKM 2027 Resource track or SIGIR-AP 2027 (dates not checked). If the goal is an archival paper, they come before any workshop.
