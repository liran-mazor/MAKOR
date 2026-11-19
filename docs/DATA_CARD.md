# Data card

## Source

Public Israeli company filings from TASE's Maya and the ISA's MAGNA systems. **Public data only.** No private data, ever.

- **[proposed, phase 1]** Prefer MAGNA's structured XBRL data where it exists; fall back to PDF parsing (PyMuPDF ≥1.26, which returns Hebrew in logical order).
- **[proposed, phase 1]** Validate extraction on a hand-checked gold set of ~30 tables before building QA on top of it.

## Time window

- Train/dev: _TBD (proposed: pre-2026 filings)_
- Test: _TBD (proposed: filings published after Aug 2026)_

## Contents

**Slice dev set (2026-10-15):** 15 filings from 14 companies (banks, insurers, credit-card and investment houses): 10 annual reports for 2025 and 5 half-year reports for 2026. Listed in `data/manifest.csv` with Maya URL and SHA-256; the filings themselves are not redistributed. 60 questions in `data/dev_questions.csv`, 4 per filing:

- **45 computed (75%)**: each combines exactly two values from the filing (ratio, difference, sum, growth, per-unit, compound growth) and stores both source cells (page, table, row, column, value, unit), the formula and the answer. 37 take both values from tables; 8 take one value from a paragraph or a chart, tagged in `notes`. Two of those (ids 37, 38) rely on chart values that exist only as images, with no PDF text layer; results are reported with and without them (D20).
- **15 unanswerable (25%)**: one per filing; the only correct answer is "not in the report" (D7). Kinds: a count the report does not give (headcount, customers, ATMs, policies), a period outside everything the report covers, a breakdown or market/compensation detail the report does not state.

Test split: _TBD (filings published after Aug 2026)._

## How the dev questions are written

The slice dev questions are drafted by an LLM assistant (Claude) from the rendered PDF pages: it proposes the two source cells and the question. The author then checks every value, page, row and column against the PDF before a row is marked `verified`. This is disclosed because model-drafted questions can lean toward what models find easy. Since 2026-10-08.

The 15 unanswerable questions were made differently: one agent (Claude Sonnet) drafted them with search evidence, and a second agent (Claude Opus) tried to find each answer in the filing by full-text search and by reading the relevant pages as images, including chart pages, and checked that no answer can be derived from figures the filing gives. It replaced one weak draft, and the author replaced one more; the author then approved the final list. Each row's `notes` records why the figure is absent and the nearest near-miss number in the filing.

## License and terms

**Partly answered (D32).** TASE's data products manager replied on 2026-10-20 that a one-time download of the remaining 75 reports needs no special conditions and has no limitations. The reply does not cover publishing questions, answers or cell references; that is still open (OPEN_QUESTIONS Q7). Terms of service: https://www.tase.co.il/he/content/about/terms_of_service

- Company filings are probably **not** "official publications" excluded from copyright (Israeli Copyright Law §6).
- The Israeli Ministry of Justice's Dec 2022 opinion treats ML training as generally fair use. It is an opinion, not a ruling.
- **Safe default until resolved:** publish code, question/answer pairs and filing IDs/URLs only. **Never re-host the filings.** Crawl politely, with rate limits.

## Personal data

None expected: these are corporate filings. Named executives appear in the filings as public record. The dataset is not about them.

## Known issues

- Hebrew RTL table order, parenthesized negatives, units stated in headers (thousands vs millions vs agorot): several dev questions mix units on purpose.
- Some chart values exist only as images, so a text-only parser cannot see them (dev ids 37, 38).
- Every page with text is parsed with Docling plus the word-order fix (D45). A table question is kept only if its gold value appears in that parse of the cited page; the count dropped by this rule is reported here once the sets are built.
- Unanswerable questions are checked by search and page reading, not by reading every page; for 600–780-page annual reports, absence is strong evidence, not proof.
