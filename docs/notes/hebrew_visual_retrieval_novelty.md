# Hebrew visual document retrieval: novelty check (2026-12-03)

## (a) Verdict

**Gap for Hebrew; partial for RTL scripts in general.** Confidence: high that no Hebrew page-image retrieval benchmark, model or evaluation is published (arXiv API search on hebrew + retrieval/vision/OCR, web search, HF Hub search of models/datasets, Dicta/Webiks/NNLP-IL orgs: nothing). Medium that nothing is in press. The "visual retrievers fail on non-Latin scripts" finding itself is **already known** for Arabic/Farsi/Hindi/Thai on Wikipedia screenshots.

## (b) Closest prior work

- **MIRACL-VISION: A Large, Multilingual, Visual Document Retrieval Benchmark (arXiv 2505.11651)**, 18 langs incl. Arabic and Farsi, no Hebrew. Visual retrievers trail text retrievers by up to 59.7% (Hindi); Arabic best visual nDCG@10 0.49 vs 0.89 text, Farsi 0.31 vs 0.73. Wikipedia screenshots, not reports.
- **Nemotron ColEmbed V2 (arXiv 2602.03992)**, reports the same model we tested on MIRACL-VISION (Farsi ~0.53 nDCG@10 per secondary snippet; unverified from PDF). No Hebrew.
- **VisR-Bench (arXiv 2508.07493)**, 16 langs incl. Arabic, no Hebrew. Arabic is the worst language: top-1 <=15% for ColPali/ColQwen2/GME; multilingual-tuned ColQwen2 does not help; authors blame RTL order and script (hypothesis, not tested).
- **jina-embeddings-v4 / Jina-VDR (arXiv 2506.18902)**, 20 langs incl. Arabic and Urdu, no Hebrew. Arabic chart/infographic tasks fine (62–93 nDCG@5), Arabic AirBnB 2–6.
- **Retrieval or Representation? Reassessing Benchmark Gaps in Multilingual and Visually Rich RAG (arXiv 2603.04238)**, BM25 on better transcriptions recovers most of the visual-retriever gains; Arabic case study. A reviewer will cite this against any "vision beats text" or vice-versa claim without an OCR-quality control.
- **ViDoRe V3 (arXiv 2601.08620)**, queries in en/fr/es/de/it/pt only; corpora en/fr. No RTL.
- **KoViDoRe (arXiv 2608.20840)**, the template for a single-language ViDoRe (Korean, public docs + train set); off-the-shelf retrievers struggle on tables.
- **KITAB-Bench (arXiv 2502.14949)**, Arabic OCR/document understanding, not retrieval. **MORE (arXiv 2607.02956)**, multilingual parsing; Hebrew is a sliver of a 5% "Other" bucket.
- Hebrew base resources, none visual-retrieval: `HeOCR/*` (Hebrew OCR leaderboard + `HeOCR/hebrew-ocr-vlm-train-v1`, `HeOCR/reshumot-pages`, `HeOCR/cbs-pages`), **DictaRashi (arXiv 2611.29760)**, `dicta-il/neodictabert-bilingual-embed` (text), Hebrew Semantic Retrieval benchmark in **NeoDictaBERT (arXiv 2510.20386)**.
- Several HF visual retrievers carry a `he` language tag (e.g. `nvidia/Nemotron-3.5-Embed-8B-BF16`, `jinaai/jina-embeddings-v4`), but none report a Hebrew score.

## (c) What would be novel, and what a reviewer will say exists

Novel:
- **First Hebrew page-image retrieval benchmark**, on real long financial reports (tables, numbers, RTL with embedded LTR digits), not Wikipedia screenshots. A KoViDoRe-style resource fits Paper 2's SIGIR Resource framing.
- **First measured Hebrew score for ViDoRe-top models**, with a trained text embedder on the same pages and queries: 19.9% vs 83% r@10.
- **Hub collapse** (a few pages win most queries): no paper found that names hubness as the failure mode of visual retrievers on low-resource scripts. Possibly novel; worth a hub-occurrence (k-occurrence skew) measure and a check on Arabic/Farsi MIRACL-VISION to see if it generalizes.
- A mechanistic test of the RTL hypothesis VisR-Bench only speculates on (e.g. mirrored pages, or Hebrew vs. same content rendered LTR/Latin).

A reviewer will say:
- "Visual retrievers fail on non-Latin scripts" is known (MIRACL-VISION, VisR-Bench). Frame Hebrew as a new data point plus hubness, not as the discovery.
- Per Asenov et al., the gap may be transcription quality, not retrieval: report OCR/parse quality and a BM25-on-same-text control.
- Off-the-shelf vs. trained text embedder is not apples to apples: needs a fine-tuned visual retriever (same Hebrew training pairs) to claim modality matters.
