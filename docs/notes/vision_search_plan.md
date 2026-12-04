# Vision first-stage search: plan (exploratory, held-out) — 2026-12-03

**Question.** Does an off-the-shelf retriever that reads page *images* (no text extraction, no
context line) find the gold pages of Hebrew financial reports as well as the text first stages?
One exploratory row for paper 2; not pre-registered, not part of the D77 sealed family.

**Model.** `nvidia/nemotron-colembed-vl-8b-v2` (revision `34b6406`, cc-by-nc-4.0, Qwen3-VL 8B
backbone, bidirectional, ColBERT multi-vector, 4,096-dim per token). Picked because it was first
on ViDoRe V3 (nDCG@10 63.4, Feb 2026; NVIDIA blog, "Nemotron ColEmbed V2" (arXiv 2602.03992))
and is trained multilingual; no newer model that beats it was found (search 2026-12-03). One
model only. No Hebrew in ViDoRe, so Hebrew support is untested going in.

**Usage, from the model card and its custom code (not tuned):**
- `forward_queries(questions)`: the processor adds its own `"query:"` prefix (q_max_length 512).
- `forward_images(pages)`: image-only documents, `"passage:"` prefix, processor defaults.
- Score: `get_scores` (MaxSim sum), per report: a question ranks only its own report's pages.
- bf16, flash_attention_2 (card), batch 8 (card example).

**Resolution.** Pages rendered with pymupdf at 150 DPI (A4 ≈ 1,240 × 1,754 px), above the
processor's default cap; the processor then resizes to its default `max_pixels` = 802,816
(≈ 896², 32 px per visual token, ≤ 784 visual tokens per page). The card gives no other
resolution, so the cap is the model's documented setting. Small Hebrew table digits at this cap
are a known risk; a higher-cap variant is *not* run (it would be a tuning choice on held-out).

**Data.** The 504 held-out questions (rows with `held_out=true` in
`data/processed/rerank_train_v2.jsonl`), 3 reports (jerusalem, ayalon, meitav 2024 FY),
1,193 pages; page id `_pN` = PDF page index N−1 (checked on two pages). Every PDF page is ranked
(the text corpus has the same 1,193 pages). Nothing under `data/processed/test/` is read.

**Text rows compared (existing held-out rankings, no rerun):**
1. BM25 + BGE-M3 hybrid (`train_search/hybrid+ctx.json`)
2. BGE-M3 dense alone (`train_search/bgem3` vectors, held-out rows, as `embed_compare`)
3. MAKOR-Embed ft-b seed 13 dense alone (`search_test/embed_out/ft-b/held`)
4. 0.6B reranker base on the hybrid top 50 (`runs/20261125-1255-de44580-06b-s0/frac1.0-base.json`)
5. 0.6B MAKOR-Rerank seed 0 on the same list (`frac1.0-scale1.0.json`)

Rows 4–5: those files rank the union of the D65 2×2 candidate lists; the scores are pointwise,
so keeping only the hybrid top 50 in that order is exactly "reranker on the hybrid top 50".
Rows 1–3 reproduce the logged held-out numbers (r@20 0.834 / 0.763 / 0.937).

**Caveat.** Held-out is where the text training runs were reported and in practice chosen
(D52/D65), so rows 3 and 5 are optimistic there; the vision row was never tuned on anything.

**Metric.** Gold slot = one cited page (`positives`). r@10 (primary), r@20, nDCG@10, exactly
`slim.eval.sealed_run.per_question`; vision − each text row with the paired, report-clustered
bootstrap (`sealed_run.resamples` / `compare`, 10,000 draws, seed 0), question-level CI beside
it. Exploratory: CIs only, no multiplicity claim. Only 3 reports, so clustered CIs are wide.

**Run.** Modal, one L40S (~$1.95/hr), cost cap $10 (estimate ≈ $1–3: 17 GB weights once,
1,193 pages + 504 queries). Smoke on 5 questions first, then the full run.
Logs: per-question top 100 with scores in `data/processed/vision_search/`;
W&B `makor-search`, tags exploratory / held-out / vision.

## Second model (added 2026-12-03, before running; Liran approved, same setup and $10 cap)

**Model.** `Qwen/Qwen3-VL-Embedding-8B` (revision `2c45655`, Apache-2.0, Qwen3-VL 8B,
single-vector, 4,096-dim, last-token pooling). Picked as the strongest visual retriever with an
explicit many-language claim: its card states 30+ languages inherited from Qwen3-VL and advises
English instructions in multilingual use; MMEB-V2 VisDoc 83.3, ViDoRe v2 69.9 (card). Checked
and passed over: jina-embeddings-v4 (30+ languages, 3B, weaker on ViDoRe), colnomic-embed-
multimodal-7b (card: 5 languages, "strongest on English"). No card lists Hebrew.

**Usage (card's transformers script `scripts/qwen3_vl_embedding.py`, at the pinned revision):**
queries `{"text": q, "instruction": "Retrieve relevant documents for the query."}` (the card's
retrieval prompt, English as advised); pages `{"image": page}` with the default instruction;
cosine of the normalized vectors, per report. fp16 + flash_attention_2 (card).

**Resolution.** Rendered at 150 DPI, resized by the script to its default
`MAX_PIXELS` = 1,843,200 (1,800 visual tokens per page), about 2.3x Nemotron's cap.

**Also reported for both models:** top-1 page concentration, the largest share of a report's
questions whose first-ranked page is the same page (a hubness check; text rows beside it).
