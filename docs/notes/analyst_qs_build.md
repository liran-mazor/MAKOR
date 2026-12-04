# Analyst-derived Hebrew search questions, held-out (D88 check B)

2026-12-03. 60 questions, 20 per held-out report. Files (gitignored): `data/processed/analyst_qs/held_out_analyst.jsonl`, `data/processed/analyst_qs/rejected.jsonl`.

**SHA-256 of `held_out_analyst.jsonl`:** `3aee05cb83a2231b422e7886a23da78d32a628211513ea8ade76c8dcfb750ce1`

## Method
1. **Collect.** Real analyst questions from public earnings-call transcripts (Motley Fool, plus Yahoo / AOL / Investing.com mirrors), kept only if they ask for a figure, ratio or breakdown. Each is logged with source URL, company, call date and an English paraphrase (no quote over 10 words). Round 1 gave about 40 per sector; the 20-per-report quota was not reached, so round 2 added 25 to 38 more per sector from other calls.
2. **Adapt.** Each candidate was checked against the matching report. Covered ones were rewritten in natural Hebrew for that company and 2024, keeping the intent and changing only company, period and local terms. Table titles and headings were not copied. Uncovered ones were rejected.
3. **Gold pages.** Per question: find the section from the page-level table of contents and section structure, read the pages, and use number or keyword search only to find extra candidate pages; each hit was read before it was accepted. A page is gold only if it answers the question for the same entity, period and scope (bank-only statements count as a different scope from consolidated). Answer values are recorded as printed, with page refs; `how_found` states the route.
4. **Keep** 20 per report, then cut to the quota. Six answerable questions were dropped for a loose or partial match to their candidate (logged in `rejected.jsonl` as `dropped_weak_fit`).
5. Hebrew reading and page marking were done by three parallel worker agents (one per report); I assembled the files and checked that every gold page exists and that the recorded numbers appear on the gold pages. I did not re-read every page.

Isolation: only `corpus.jsonl` text was read. Nothing under `data/processed/test/`, no `held_out/questions.jsonl`, no qrels, no system output.

## Counts per sector
| Sector (report) | Collected | Reviewed | Answerable | Kept | Not covered | Guidance | Ambiguous | Surplus / dup | Cut |
|---|---|---|---|---|---|---|---|---|---|
| Bank (Jerusalem) | 71 | 54 | 22 | 20 | 23 | 7 | 2 | 17 | 2 |
| Insurer (Ayalon) | 77 | 74 | 26 (incl. 4 duplicates of kept figures) | 20 | 36 | 9 | 3 | 7 | 2 |
| Asset manager (Meitav) | 78 | 76 | 22 | 20 | 43 | 7 | 4 | 2 | 2 |
| **Total** | 226 | 204 | 70 | 60 | 102 | 23 | 9 | 26 | 6 |

"Surplus" = not reviewed once the quota was reached (bank 17, insurer 3, asset 2) plus duplicates of figures already kept (insurer 4). Reviewed = collected minus unreviewed surplus.

- **Answerable share:** 70 of 204 reviewed candidates (34%); bank 41%, insurer 35%, asset manager 29%. The share depends on the round-1 candidate mix and on the loose mapping of some candidates (below), so read it as a rough rate.
- **Average gold pages per kept question:** 1.90 (bank 2.05, insurer 1.85, asset manager 1.80); range 1 to 6.

## Known biases and caveats
- **Candidate pool is US-centred.** Nearly all calls are US companies (a few Latin American, Canadian, Bermudan, Asian). US-specific concepts do not carry over (spot rates, brokered deposits, umbrella layers, sweep cash), so most rejections are `not_covered`, and kept questions skew to universal items: capital ratios, fees, premiums, flows, expenses.
- **Paraphrases came from a summarising fetch tool**, not from my own reading of each transcript; several call dates are inferred from page dates. Treat `source_paraphrase` as a faithful-in-intent summary, not a transcript quote.
- **Keyword and number search found gold-page candidates** (then read). A page that states the figure without any matching keyword can be missed, so `gold` may under-count; I expect recall errors, mainly for figures repeated in notes and appendices.
- **Coverage was decided with the report in hand**, so questions skew to what these reports disclose. Some kept questions use only part of the candidate (examples: bank q on time deposits drops the repricing cost; insurer solvency questions use the 30.6.2024 figures, the latest in the annual report; a few Meitav questions map a US item to a local equivalent, explained in `how_found`).
- **Adapted, not verbatim:** these are analyst-style questions from analyst intents, not questions an analyst wrote about these companies.
- **Some pairs share a source table** (e.g. Meitav expense note p291 for two questions). Gold lists differ per question.
- **Ayalon table scramble:** the compulsory-motor row on p255 is unreadable in the extracted text, so that value was read from the prose page.
- Candidate paraphrases and rejection reasons are in `rejected.jsonl` (166 lines: 102 not covered, 23 guidance, 9 ambiguous, 26 surplus/duplicate, 6 cut). The 60 kept questions are not duplicated there.

## Fixes accepted (2026-12-03)
Liran accepted the agent check's 4 proposed fixes (`agent_check.jsonl`): extra gold pages for jerusalem_q02 (+p233), jerusalem_q18 (+p75), ayalon_q09 (+p248), meitav_q02 (+p155, p158). No system had seen the set. Pre-fix file kept as `held_out_analyst.prefix.jsonl`. New SHA-256 of `held_out_analyst.jsonl`: cefc82765b4d755ca8419c81a7480a50661592ea84222690d536012e53f0d699. The other 18 spot-check questions are not yet marked by Liran.

## Gold harmonized (2026-12-04)

**Rule (Liran):** a page is gold if and only if it, on its own, holds the WHOLE answer for the SAME entity, period and scope the question asks about. Pages with only part of the answer (one period, one component, the figure but not the driver text), or a parent/segment figure when the scope differs, are not gold. No union-of-pages gold any more.

**Method:** gold set blind to every search system. For each of the 240 dev questions, candidates = current gold pages plus up to 10 other pages of the same filing that print at least half of the question's distinctive values (thousands separators, Arabic digits, thousand/million rounding variants; helper code in the scratchpad, not `numcheck.py`). Every page was judged by Claude Haiku 4.5 against the rule; every page where Haiku disagreed with the old status (138 gold pages it would drop, 9 candidates it would add) plus unparsable replies went to Claude Sonnet 5.5. A gold page was dropped only if both judges said "not whole", a candidate added only if both said "whole"; a split decision keeps the old status (11 gold pages kept on a split, 1 on an unparsable reply: leumi_2025_FY_dq03 p74). The candidate list is capped, and rounding variants between millions and thousands are matched only one way, so some missed pages may remain.

**Counts:**
- Gold pages dropped: 126 (almost all partial-answer pages, mostly pages of multi-page answers: one period, one segment, one component or the explanation without the figure). Gold pages added: 4 (jerusalem_2025_FY_dq01 p337, mizrahi_2025_Q3_dq04 p90, poalim_2025_FY_dq04 p43, poalim_2025_Q3_dq03 p191). jerusalem_2025_FY_dq01 p257 passed both judges but was left out: a Bank-level note, scope doubt.
- Questions rejected (no page holds the whole answer; appended to `dev_rejected.jsonl` with `reason` and `pre_gold`): 8 (ayalon_2025_FY_dq01, ibi_2025_FY_dq03, ibi_2026_Q2_dq01, ibi_2026_Q2_dq04, libra_2025_FY_dq02, libra_2025_FY_dq06, migdal_2025_FY_dq04, migdal_2026_Q1_dq06).
- Final: 232 questions, 1.72 gold pages on average (was 2.17); 1 page: 142, 2: 45, 3: 28, 4: 8, 5: 5, 6: 3, 7: 1.
- Per sector: bank 83, insurer 79, asset 39, card 19, credit 6, exchange 6.
- Sector fix: phoenix_2026_Q2 (6 questions) is Phoenix Gamma, a credit subsidiary, relabelled `insurer` -> `credit`.
- Unreadable-text pages: no remaining gold sits on the Menora FY font-mapped pages (4-130, 522-540, 559-563), so nothing to flag; the judges cannot see gold hidden on such pages.
- Per-change log with the judge's reason: `dev_gold_changes.jsonl` (one row per page; rejected questions and the skipped page included).

**SHA-256 of `dev_analyst.jsonl`:** before `dfae510ddd7cdc205ec0e5a073db6e10bfc9ac9a295c59b7e4480efd34b9cf0a` (kept as `dev_analyst.preharmonize.jsonl`); after (frozen) `ff149aad121890333a01363b792855bdac8f487ca5ccca368ea45103cab8cafb`.

**API cost:** about $4.8 (Haiku 4.5 on 733 page judgments $2.16; Sonnet 5.5 on 152 page judgments $2.64, priced at an assumed $5/$25 per M tokens, so an upper bound). Cap was $10.
