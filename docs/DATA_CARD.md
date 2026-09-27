# Data card

## Source

Public Israeli company filings from TASE's Maya and the ISA's MAGNA systems. **Public data only.** No employer or private data, ever.

- **[proposed, phase 1]** Prefer MAGNA's structured XBRL data where it exists; fall back to PDF parsing (PyMuPDF ≥1.26, which returns Hebrew in logical order).
- **[proposed, phase 1]** Validate extraction on a hand-checked gold set of ~30 tables before building QA on top of it.

## Time window

- Train/dev: _TBD (proposed: pre-2026 filings)_
- Test: _TBD (proposed: filings published after Aug 2026)_

## Contents

_TBD in phase 1: number of filings, companies, questions per split, % unanswerable._

## License and terms

**Open question. Liran must read the TASE terms of service:** https://www.tase.co.il/he/content/about/terms_of_service

- Company filings are probably **not** "official publications" excluded from copyright (Israeli Copyright Law §6).
- The Israeli Ministry of Justice's Dec 2022 opinion treats ML training as generally fair use. It is an opinion, not a ruling.
- **Safe default until resolved:** publish code, question/answer pairs and filing IDs/URLs only. **Never re-host the filings.** Crawl politely, with rate limits.

## Personal data

None expected: these are corporate filings. Named executives appear in the filings as public record. The dataset is not about them.

## Known issues

_TBD (Hebrew RTL table order, parenthesized negatives, units stated in headers)._
