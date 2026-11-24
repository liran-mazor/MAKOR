# Data card

## Source

Public Israeli company filings from TASE's Maya and the ISA's MAGNA systems. **Public data only.** No private data, ever.

- **[proposed, phase 1]** Prefer MAGNA's structured XBRL data where it exists; fall back to PDF parsing (PyMuPDF ≥1.26, which returns Hebrew in logical order).
- **[proposed, phase 1]** Validate extraction on a hand-checked gold set of ~30 tables before building QA on top of it.

## Time window

- Train/dev: _TBD (proposed: pre-2026 filings)_
- Test: _TBD (proposed: filings published after Aug 2026)_

## Contents

**Slice dev set (2026-10-15):** 15 filings from 15 companies (banks, insurers, credit-card and investment houses): 10 annual reports for 2025 and 5 half-year reports for 2026. Companies (`company` in the manifest): altshuler, discount, harelinvest, ibi, isracard, jerusalem, leumi, libra, menoraholdings, migdal, mizrahi, morinvest, phoenix, phoenixgamma, poalim. `phoenix_2026_Q2.pdf` keeps its file name but is the report of הפניקס גמא בע"מ (Phoenix Gamma, formerly Gamma Management and Clearing; wholly owned by Phoenix Financial, the issuer of `phoenix_2025_FY.pdf`), so it is labeled `phoenixgamma` (relabeled 2026-11-23; D15 counted 14 companies because of this mislabel). Listed in `data/manifest.csv` with Maya URL and SHA-256; the filings themselves are not redistributed. 60 questions in `data/dev_questions.csv`, 4 per filing:

- **45 computed (75%)**: each combines exactly two values from the filing (ratio, difference, sum, growth, per-unit, compound growth) and stores both source cells (page, table, row, column, value, unit), the formula and the answer. 37 take both values from tables; 8 take one value from a paragraph or a chart, tagged in `notes`. Two of those (ids 37, 38) rely on chart values that exist only as images, with no PDF text layer; results are reported with and without them (D20).
- **15 unanswerable (25%)**: one per filing; the only correct answer is "not in the report" (D7). Kinds: a count the report does not give (headcount, customers, ATMs, policies), a period outside everything the report covers, a breakdown or market/compensation detail the report does not state.

**Cross-company segment (D63, 2026-11-23):** 15 questions in `data/dev_cross_company.csv` (`segment` = `cross_company`), each over five filings of one sector and period: X1–X6 the five banks' 2025 annual reports, X7–X11 the five insurers' 2025 annual reports, X12–X15 the five 2026 half-year reports. Types: max/min, sum, average, gap, rank; most carry a thousands-vs-millions unit trap. One cell per filing (`file_k`, `page_k`, `table_k`, `row_k`, `column_k`, `value_k`, `unit_k`, k = 1–5). Every cell was checked against the rendered PDF on 2026-11-23 (75 of 75 OK, `data/dev_cross_company_check.md`); `verified` stays `n` until the author signs off. Paper 1 runs it too, in the harness's multi-report mode (D64). Grading: which-company questions need the right report id and value; rank questions need the exact order of report ids, derived from the cited values in one money scale.
- **Several accepted pages:** a `page_k` field may hold more than one correct page, joined by `|` (X13 IBI: `7|29`, the directors'-report table and the consolidated statement print the same total). `table_k`, `row_k` and `column_k` describe the first page. Readers split on `|`; a citation of any listed page counts as correct.

**Reranker training reports (D52, 2026-11-20):** 18 annual reports for 2024, downloaded by hand from Maya, from altshuler, ayalon, clal, discount, harelinvest, ibi, isracard, jerusalem, leumi, libra, meitav, menoraholdings, migdal, mizrahi, morinvest, phoenix, poalim and tase (7,312 pages). They train the search reranker only, never a dev or test question; 3 are held out to choose the run. Parsed with Docling as D45; embedded pictures (base64) are stripped from the page text. Questions (`rerank_train_v2.jsonl`): round 1 — Haiku wrote 1,487 from 144 batches of 12 pages; 47 failed the code checks (value not on its page, or wrong formula) and 61 failed the round trip (a second Haiku pass, seeing only the cited pages, got a different answer), leaving 1,379 (736 two-page). Round 2 (2026-11-20, 142 batches of table pages round 1 did not use) — 1,468 written, 48 failed the code checks, 61 the round trip, leaving 1,359. Total 2,738 (1,398 two-page): 2,234 from the 15 training reports and 504 from the 3 held-out ones. Writers often found fewer than six sound two-page pairs on garbled or mixed-scope pages and were told not to pad.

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
- Some chart values exist only as images, so a text-only parser cannot see them (dev ids 37, 38). The 307 pages labeled chart or image-only in the 15 dev filings (343 with `phoenixfin_2026_Q2`) are also read by a vision model (D47) and that text is given beside the parse; values a chart does not print stay empty, never estimated.
- Phoenix Q2 2026 includes pages from El Al Frequent Flyer's statements (e.g. p92, p94), attached as an investee's report; they are indexed as part of the Phoenix filing.
- `phoenix_2026_Q2.pdf` is Phoenix Gamma's report, not Phoenix Financial's (see Contents). Its manifest row still carries Phoenix Financial's TASE number (767012): Phoenix Gamma's shares were delisted when Phoenix bought all of them, only its bonds (series ד and ה) trade, and neither the PDF nor the Maya page (not readable without a browser) confirmed its own number. The 108 context lines for this filing were written before the relabel, and 102 of them name the company as הפניקס אחזקות; they are left as they are because the harness is frozen (D54). Its manifest `maya_url` (report 1765739) is Phoenix Financial's own Q2 2026 report, not Gamma's: the wrong attachment was saved at scrape time. The real report (P1765739-00.pdf, 221 pages, 8.8 MB) was added 2026-11-23 as `phoenixfin_2026_Q2.pdf` (company phoenix), as the unseen Phoenix Financial quarter for H2 (D26, D33); Parsed 2026-11-23 with the same Docling 2.140.0 settings (D45), run on the laptop CPU because the Kaggle GPU queue stalled: 221 pages (124 table, 61 text, 36 chart, no image-only), and its 36 chart pages read by Claude Sonnet with zoom crops (D47; 4 of them are art or section-divider pages with no chart). Spot check on 5 pages (two table, one text, two chart) against the PDF: every printed number matches; Docling merges header fragments into the first rows as on other filings, and on p7 the chart's ratio rows print 10 values under 11 bars (two marked 2024), so their placement under the second 2024 bar is a reading, not printed. Context lines are still pending before use.
- Every page with text is parsed with Docling plus the word-order fix (D45). A table question is kept only if its gold value appears in that parse of the cited page. Dev (checked 2026-11-19): 0 of 45 answerable questions dropped; all 86 table values are in the parse, and the 4 chart-only values (ids 35, 37, 38) are found in the vision text (D47). Test and faithfulness counts are added when those sets are built.
- Unanswerable questions are checked by search and page reading, not by reading every page; for 600–780-page annual reports, absence is strong evidence, not proof.
- Context lines (D39): 126 of 5,116 (2.5%) contain the writing model's own self-corrections ("Wait, the unit printed is ..."), often after a wrong unit. They are part of the search text and the search snippets, so a snippet can show a wrong unit before its correction; the page text itself is unaffected. Found 2026-11-20; fix (rewrite those lines, then re-score search) pending.
- Context lines for the 2024 training reports (D52, 2026-11-20): 7,149 written by Claude Haiku subagents on the subscription (no API credit left), with the same instructions and page prompt as the dev lines; there is no vision text for 2024. 163 Menora 2024 pages (29% of that report) have a text layer in a broken font encoding that no model can read; their line is built from the labels only (company, report, page, period). No line contains a self-correction; 6 of 7,312 do not name their company.
- Ayalon 2024 pp. 293 and 296–299 discuss Wishur Insurance (ווישור ביטוח) under Ayalon headers; they may be another filing's pages bound into the report. Kept as they are. Seen 2026-11-20.
- Some parsed pages have scrambled column headers or garbled glossary text (seen in Leumi p276, p304, p313, p388), and a few print conflicting unit labels (Poalim p214, p216). Seen by the agents writing reranker training questions, 2026-11-20.
