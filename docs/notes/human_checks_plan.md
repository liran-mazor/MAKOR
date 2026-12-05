# Paper 2 human checks (D88)

2026-12-03 · plan, fixed before any label is collected. None of this touches `data/processed/test/` (sealed stays closed). Gaps come from `docs/notes/paper2_vs_sigir_resources.md`.

**Claim these checks test:** the MAKOR benchmark, built at scale with Claude, measures what people need: its labels hold up for an outside reader, and it ranks search systems the way questions written by people do.

**Who:** Liran plus one outside annotator: reads Hebrew, has a finance background, not on the project. Paid; budget and person still open. Each person works blind to the other and to every system's output.

**Order:** C, then A, then B (smallest first, and C reuses existing items). Target: all labels in by 10 Jan 2027, numbers by 20 Jan, so the 4 Feb abstract states them.

## C. Do the AI judges of "other valid pages" agree with a person? (~5–6 h)
- **Items:** 80, drawn with seed 0 from the held-out and dev other-pages items (`data/processed/other_pages/`). 60 are judged pages as they are. 20 are planted false-yes controls: pages that print the same number in a different entity, period or scope, found by the same number search. The annotator doesn't know which are which.
- **Label:** "Does this page answer the question?" yes / no / unsure.
- **Report:**
  - Cohen's κ, person vs the two-judge verdict
  - the judges' false-yes rate on the controls, with a Wilson CI
  - strict and extended held-out r@10 side by side

## A. Do the benchmark's labels hold up for an outside reader? (~8–10 h annotator, ~4 h Liran)
- **Items:** 100 questions, seed 0: 50 held-out and 50 train, stratified one-page / two-page.
- **What each person sees:** the question, the cited page or pages as `read_page` serves them, and the answer.
- **Four labels:**
  - answerable from the cited pages?
  - values belong together (same entity, period, scope)?
  - answer right?
  - would an analyst ask this?
- **Report:**
  - error rate per label, with a Wilson CI
  - Cohen's κ, Liran vs annotator
  - κ, annotator vs the model checks that cleared the question
- **Bar:** MIRA's 0.86 is the reference, not a pass line.

## B. Do questions written by people rank systems the same way? (~10–12 h, split between the two)
- **Questions:** 60 hand-written, 20 per held-out report (bank, insurer, investment house).
  - Written by reading the report the way an analyst would, not only from table pages.
  - Written before looking at any system's output on them.
  - Each question lists **every** page that answers it, not one.
- **Systems:** the ~16 already run on held-out (BM25, BGE-M3 modes, hybrid, 4 commercial embedders, 5 rerankers, the MAKOR stack). Same page text and settings. No new tuning.
- **Pre-declared test:** Kendall τ between the system ranking by r@10 on the 60 hand-written questions and on the 504 AI-written ones, with a bootstrap CI over questions (10K resamples, seed 0).
  - τ ≥ 0.6 reads as "ranks systems like people's questions do". The two accepted ToT papers reported 0.52 – 0.75.
  - Also report the top-system agreement and the r@10 gap between the two sets.
- **Known caveat:** held-out picked the trained runs (it was the run-choosing set). Say so; the τ is about ranking, not the MAKOR score.

## Open
- Where the real questions that seeded the writing came from (Liran, 2026-12-03, "we took some real questions"). Name the source in the paper; DATA_CARD does not record it yet.
- The annotator: who, and the pay.
- Labelling tool: a sheet or a small page with the question, page text and buttons. Results stay local until the paper.

## B2. 240 more analyst-derived questions on dev reports (pre-declared 2026-12-03, before any is written)
On the 60 held-out analyst questions (post-hoc check, 2026-12-03) every trained-vs-untrained gain shrank but no CI cleared zero (MAKOR-Embed − BGE-M3 dense: +11.4 on AI-written held-out vs +5.6 on analyst, CI −6.1 – 17.2). To test whether the trained models learned the AI writers' style, 240 more questions, built exactly as the 60 (`docs/notes/analyst_qs_build.md`), on the dev reports (38 filings, no MAKOR model trained on them), frozen by SHA-256 before any system runs.
- **Primary (one test):** MAKOR-Embed (3 seeds) − BGE-M3 dense (untrained), hit@10 any gold page, on the 300 analyst questions (60 held-out + 240 dev) vs the same gap on the AI-written questions of the same reports (504 held-out + 115 dev). Difference of the two gaps, report-clustered bootstrap, 10K, seed 0. "Style effect" if the CI of (AI gap − analyst gap) is above 0.
- **Secondary:** the same for MAKOR stack − untrained hybrid, and MAKOR-Embed − untrained hybrid; τ-b of the 16-system ranking on the 300; per-system hit@10.
- Systems as in check B; settings unchanged, nothing tuned.
- Frozen 2026-12-04 after gold harmonization: 232 questions, SHA-256 ff149aad121890333a01363b792855bdac8f487ca5ccca368ea45103cab8cafb.
- Declared 2026-12-04, before any system runs on the 232 (B2): the primary test runs on all 292 (60 held-out + 232 dev) as planned. Added sensitivity: the same primary test on the 232 dev questions alone, because the 60 held-out were already seen in the post-hoc check and keep their earlier gold rule (not re-harmonized, to avoid changing labels after a look).

## B3. SEC staff-comment questions (declared 2026-12-04, before any system runs on them)
- Set: `data/processed/sec_qs/dev_sec.jsonl`, 237 questions on the 38 dev reports, frozen at SHA-256 a65550370458e3c781dab3455c1bf1c3f03287c91809fbc501bcae2a35e697fb. Built after the B2 result was seen, so B3 is a second, confirmatory-in-form but post-B2 check; say so in the paper.
- Primary: Kendall τ-b between the ranking of the same 16 B2 systems by hit@10 any-gold on the 237 SEC questions and on the 619 AI-written questions. Report-clustered bootstrap, 10K resamples, seed 0. Bar: τ ≥ 0.6, as B2. Systems added after B2 (Qwen3-Embedding-8B, harrier-27b, Qwen3-Reranker-8B, Hebrew challenge winner) are reported as rows only, outside τ.
- Secondary: the B2 style test on SEC questions: (MAKOR-Embed − BGE-M3 dense) on AI-written minus the same gap on SEC, CI as B2. Descriptive: τ-b between SEC and analyst rankings; per-system hit@10.
- Known limits, stated before the run: gold pages were checked by AI judges, not people; 1.11 gold pages per question vs 1.72 for the analyst dev set, so scores may be lower from missed pages; SEC questions sit on dev reports only while the AI-written set is mostly held-out.
- No question, gold page or system setting changes after any system has run on the set.

## B4. Training-pipeline questions on the dev reports (declared 2026-12-05, before any question is written)
Why: D91 reads the B2 secondaries as "the bias follows the training pipeline", a post-hoc reading. B4 tests it on fresh questions, declared before they exist.
- **Set P:** new questions on the 38 dev reports written by the training pipeline exactly as `rerank_train_data` / `sealed_search` (D52, D77): Claude Haiku agents, batches of 12 table pages (3 key + 9 others, seed 0), the same writer prompt with only the report period swapped (as `sealed_search` did), code checks (value printed on its page, formula gives the answer) and a Haiku round trip on the cited pages. One batch per report; then 6 per report drawn at random (seed 0, about half two-page), never by any search result. Pages and page text: the released dev corpus. Frozen by SHA-256 before any system runs on it.
- **Comparison sets (frozen):** A = the 232 dev analyst questions (SHA-256 ff149aad…b8cafb); D = the 115 dev AI-written questions (`data/dev_questions.csv`, a different pipeline: drafted from page images, checked cell by cell).
- **Systems and metric:** the 16 B2 systems, B2 settings unchanged; hit@10 any gold page; 3-seed systems averaged per question.
- **Primary (one test):** Δ = (MAKOR-Embed − BGE-M3 dense) on P minus the same gap on A. Report-clustered paired bootstrap over the 38 dev reports (both sets resample the same reports), 10K resamples, seed 0, 95% CI. Prediction: Δ > 0. "Pipeline bias confirmed" if the CI's lower bound is above 0.
- **Secondary:** (a) the same Δ for MAKOR stack − untrained hybrid and MAKOR-Embed − untrained hybrid; (b) the primary gap on P minus on D (pipeline vs other AI-written questions); (c) Kendall τ-b of the 16-system order on P vs A, with and without the two trained systems (descriptive).
- **Falsifier, decided now:** if the primary CI includes 0, the paper drops "the bias follows the pipeline" and keeps only the B2 secondaries as measured. The result is reported whatever it is.
- Nothing touches sealed. No question, gold page or setting changes after any system has run on P. Cost cap: ≈ $10 (Haiku writing, Modal L40S, Cohere/OpenAI/Titan APIs); Liran's OK 2026-12-05.
- Frozen 2026-12-05: 228 questions, SHA-256 a754f448d10b35cb61ca036d4ee1b891406e5411190c716791267af73ffd18b1 (`data/processed/pipeline_dev/dev_pipeline.jsonl`; 426 written by Claude Haiku 5.5 subagents, 9 failed the code checks, 10 the round trip, 407 kept, 6 drawn per report, 113 two-page). No system has run on it.
