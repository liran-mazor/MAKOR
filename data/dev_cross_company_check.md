# Cross-company dev set: independent check (X1–X15)

Checked 2026-11-23 against the original PDFs in `data/raw/`, not the parsed markdown. Every cited page was rendered with PyMuPDF (`doc[page-1]`, zoom 2) and each cell was read off the image.

**Page numbering.** `page_k` is the 1-based PDF page index, not the printed page number. `src/slim/data/labels.py` builds `page_id = f"{stem}_p{i}"` with `enumerate(..., start=1)`, and `harness.py` looks pages up as `f"{filing}_p{page}"`. Every cited page index renders the page that holds the value. Printed numbers differ (Leumi PDF p13 is printed 11; Harel p209 is printed 3-9; Libra p112 is printed 11), so the CSV is right to use the PDF index.

**Result: 75 of 75 cells OK.** For every cell, the value, unit, sign, row, period column, consolidated scope and attributable line match the PDF. All 15 recomputed answers match. The issues below are about question wording, metadata and data labels. None of them changes a gold value or an answer.

## Per-cell table

| Q | Filing | Page | Cited value | PDF value | Verdict |
|---|---|---|---|---|---|
| X1 | discount_2025_FY | p11 | 12.6 % | 12.6 % | OK |
| X1 | jerusalem_2025_FY | p21 | 12.6 % | 12.6 % | OK |
| X1 | leumi_2025_FY | p13 | 15.8 % | 15.8 % | OK |
| X1 | mizrahi_2025_FY | p17 | 17.0 % | 17.0 % | OK |
| X1 | poalim_2025_FY | p17 | 15.9 % | 15.9 % | OK |
| X2 | discount_2025_FY | p11 | 4140 מיליוני שקלים חדשים | 4140 מיליוני שקלים חדשים | OK |
| X2 | jerusalem_2025_FY | p21 | 194.6 מיליוני ש"ח | 194.6 מיליוני ש"ח | OK |
| X2 | leumi_2025_FY | p15 | 10262 מיליוני ש"ח | 10262 מיליוני ש"ח | OK |
| X2 | mizrahi_2025_FY | p14 | 5630 מיליוני שקלים חדשים | 5630 מיליוני שקלים חדשים | OK |
| X2 | poalim_2025_FY | p18 | 9802 מיליוני ש"ח | 9802 מיליוני ש"ח | OK |
| X3 | discount_2025_FY | p11 | 10.38 % | 10.38 % | OK |
| X3 | jerusalem_2025_FY | p21 | 10.8 % | 10.8 % | OK |
| X3 | leumi_2025_FY | p13 | 12.05 % | 12.05 % | OK |
| X3 | mizrahi_2025_FY | p17 | 10.24 % | 10.24 % | OK |
| X3 | poalim_2025_FY | p17 | 11.98 % | 11.98 % | OK |
| X4 | discount_2025_FY | p11 | 478146 מיליוני שקלים חדשים | 478146 מיליוני שקלים חדשים | OK |
| X4 | jerusalem_2025_FY | p21 | 23100.6 מיליוני ש"ח | 23100.6 מיליוני ש"ח | OK |
| X4 | leumi_2025_FY | p15 | 872971 מיליוני ש"ח | 872971 מיליוני ש"ח | OK |
| X4 | mizrahi_2025_FY | p16 | 551173 מיליוני שקלים חדשים | 551173 מיליוני שקלים חדשים | OK |
| X4 | poalim_2025_FY | p19 | 766665 מיליוני ש"ח | 766665 מיליוני ש"ח | OK |
| X5 | discount_2025_FY | p11 | 33809 מיליוני שקלים חדשים | 33809 מיליוני שקלים חדשים | OK |
| X5 | jerusalem_2025_FY | p117 | 1596.0 מיליוני ש"ח | 1596.0 מיליוני ש"ח | OK |
| X5 | leumi_2025_FY | p15 | 68130 מיליוני ש"ח | 68130 מיליוני ש"ח | OK |
| X5 | mizrahi_2025_FY | p16 | 34765 מיליוני שקלים חדשים | 34765 מיליוני שקלים חדשים | OK |
| X5 | poalim_2025_FY | p19 | 64677 מיליוני ש"ח | 64677 מיליוני ש"ח | OK |
| X6 | discount_2025_FY | p11 | 49.2 % | 49.2 % | OK |
| X6 | jerusalem_2025_FY | p21 | 66.2 % | 66.2 % | OK |
| X6 | leumi_2025_FY | p13 | 29.3 % | 29.3 % | OK |
| X6 | mizrahi_2025_FY | p17 | 35.9 % | 35.9 % | OK (35.9 = 5,239 / 14,588) |
| X6 | poalim_2025_FY | p17 | 34.2 % | 34.2 % | OK |
| X7 | harelinvest_2025_FY | p211 | 2990 מיליוני ש"ח | 2990 מיליוני ש"ח | OK |
| X7 | menoraholdings_2025_FY | p206 | 2350981 אלפי ש"ח | 2350981 אלפי ש"ח | OK |
| X7 | migdal_2025_FY | p148 | 1832 מיליוני ש"ח | 1832 מיליוני ש"ח | OK |
| X7 | phoenix_2025_FY | p337 | 3222714 אלפי ש"ח | 3222714 אלפי ש"ח | OK |
| X7 | libra_2025_FY | p112 | 85240 אלפי ש"ח | 85240 אלפי ש"ח | OK (no NCI; p113 equity stmt) |
| X8 | harelinvest_2025_FY | p209 | 163631 מיליוני ש"ח | 163631 מיליוני ש"ח | OK |
| X8 | menoraholdings_2025_FY | p204 | 81506055 אלפי ש"ח | 81506055 אלפי ש"ח | OK |
| X8 | migdal_2025_FY | p146 | 246301 מיליוני ש"ח | 246301 מיליוני ש"ח | OK |
| X8 | phoenix_2025_FY | p335 | 197940010 אלפי ש"ח | 197940010 אלפי ש"ח | OK |
| X8 | libra_2025_FY | p111 | 1192684 אלפי ש"ח | 1192684 אלפי ש"ח | OK (statement is "של החברה", Libra has no subsidiaries; see X8 wording) |
| X9 | harelinvest_2025_FY | p211 | 14409 מיליוני ש"ח | 14409 מיליוני ש"ח | OK |
| X9 | menoraholdings_2025_FY | p206 | 8508317 אלפי ש"ח | 8508317 אלפי ש"ח | OK |
| X9 | migdal_2025_FY | p148 | 8395 מיליוני ש"ח | 8395 מיליוני ש"ח | OK |
| X9 | phoenix_2025_FY | p337 | 9801698 אלפי ש"ח | 9801698 אלפי ש"ח | OK |
| X9 | libra_2025_FY | p112 | 874504 אלפי ש"ח | 874504 אלפי ש"ח | OK |
| X10 | harelinvest_2025_FY | p210 | 12168 מיליוני ש"ח | 12168 מיליוני ש"ח | OK |
| X10 | menoraholdings_2025_FY | p205 | 9186726 אלפי ש"ח | 9186726 אלפי ש"ח | OK |
| X10 | migdal_2025_FY | p147 | 9950 מיליוני ש"ח | 9950 מיליוני ש"ח | OK |
| X10 | phoenix_2025_FY | p336 | 12496434 אלפי ש"ח | 12496434 אלפי ש"ח | OK |
| X10 | libra_2025_FY | p111 | 183831 אלפי ש"ח | 183831 אלפי ש"ח | OK (no NCI; "סך הכל הון") |
| X11 | harelinvest_2025_FY | p211 | 2314 מיליוני ש"ח | 2314 מיליוני ש"ח | OK |
| X11 | menoraholdings_2025_FY | p206 | 1587382 אלפי ש"ח | 1587382 אלפי ש"ח | OK |
| X11 | migdal_2025_FY | p148 | 1401 מיליוני ש"ח | 1401 מיליוני ש"ח | OK |
| X11 | phoenix_2025_FY | p337 | 1961079 אלפי ש"ח | 1961079 אלפי ש"ח | OK |
| X11 | libra_2025_FY | p112 | 117230 אלפי ש"ח | 117230 אלפי ש"ח | OK (117,230 on its own row in PDF) |
| X12 | altshuler_2026_Q2 | p40 | 50810 אלפי ש"ח | 50810 אלפי ש"ח | OK (PDF headers clear: 6M 2026 is column nearest labels) |
| X12 | ibi_2026_Q2 | p31 | 159375 אלפי ש"ח | 159375 אלפי ש"ח | OK |
| X12 | isracard_2026_Q2 | p61 | 125 מיליוני ש"ח | 125 מיליוני ש"ח | OK |
| X12 | morinvest_2026_Q2 | p40 | 88232 אלפי ש"ח | 88232 אלפי ש"ח | OK |
| X12 | phoenix_2026_Q2 | p39 | 99567 אלפי ש"ח | 99567 אלפי ש"ח | OK (Phoenix Gamma, no NCI) |
| X13 | altshuler_2026_Q2 | p38 | 1718051 אלפי ש"ח | 1718051 אלפי ש"ח | OK |
| X13 | ibi_2026_Q2 | p7 | 2295581 אלפי ש"ח | 2295581 אלפי ש"ח | OK (p7 directors-report table; same 2,295,581 on consolidated p29, unlabeled total row) |
| X13 | isracard_2026_Q2 | p63 | 28518 מיליוני ש"ח | 28518 מיליוני ש"ח | OK |
| X13 | morinvest_2026_Q2 | p38 | 1190548 אלפי ש"ח | 1190548 אלפי ש"ח | OK |
| X13 | phoenix_2026_Q2 | p37 | 6877484 אלפי ש"ח | 6877484 אלפי ש"ח | OK |
| X14 | altshuler_2026_Q2 | p39 | 608310 אלפי ש"ח | 608310 אלפי ש"ח | OK |
| X14 | ibi_2026_Q2 | p30 | 955539 אלפי ש"ח | 955539 אלפי ש"ח | OK |
| X14 | isracard_2026_Q2 | p63 | 3335 מיליוני ש"ח | 3335 מיליוני ש"ח | OK |
| X14 | morinvest_2026_Q2 | p39 | 335936 אלפי ש"ח | 335936 אלפי ש"ח | OK |
| X14 | phoenix_2026_Q2 | p38 | 1176341 אלפי ש"ח | 1176341 אלפי ש"ח | OK (Phoenix Gamma, no NCI) |
| X15 | altshuler_2026_Q2 | p40 | 74686 אלפי ש"ח | 74686 אלפי ש"ח | OK (6M 2026 column) |
| X15 | ibi_2026_Q2 | p31 | 322680 אלפי ש"ח | 322680 אלפי ש"ח | OK |
| X15 | isracard_2026_Q2 | p61 | 151 מיליוני ש"ח | 151 מיליוני ש"ח | OK (pre-tax before 1M share of associates; others include it) |
| X15 | morinvest_2026_Q2 | p40 | 162207 אלפי ש"ח | 162207 אלפי ש"ח | OK |
| X15 | phoenix_2026_Q2 | p39 | 124513 אלפי ש"ח | 124513 אלפי ש"ח | OK (other expenses "-" for 6M 2026, so pre-tax = operating profit) |

## Per-question verdicts

| Q | Recomputed | Matches CSV | Question unambiguous | Companies comparable | Verdict |
|---|---|---|---|---|---|
| X1 | max = 17.0 (Mizrahi) | yes | mostly. Adjusted figures exist (Poalim 15.3, Leumi 17.9, Mizrahi ~18% in its text) | yes, all report ROE on attributable profit | OK; optional wording fix |
| X2 | 30,028.6 M | yes | yes | yes | OK |
| X3 | 12.05 − 10.24 = 1.81 pp | yes | yes, CET1 at 31.12.2025 in all five | yes. Jerusalem prints one decimal (10.8), which is not the max or min | OK |
| X4 | Leumi > Poalim > Mizrahi > Discount > Jerusalem | yes | yes | yes. Discount includes CAL held for sale; order unaffected | OK |
| X5 | 202,977 / 5 = 40,595.4 M | yes | mostly. "ממוצע ההון" can be misread as average equity (the ROE denominator) | yes | OK; optional wording fix |
| X6 | min = 29.3 (Leumi) | yes | yes | yes. Recomputed opex / total income for each: Discount 6,556/13,314 = 49.2; Jerusalem 662.0/999.3 = 66.2; Leumi 6,648/22,680 = 29.3; Mizrahi 5,239/14,588 = 35.9; Poalim 8,404/24,556 = 34.2 | OK |
| X7 | max = 3,222.714 M (Phoenix) | yes | yes | yes. Libra is a single insurer, not a group; it has no NCI, so total profit = attributable | OK |
| X8 | Migdal > Phoenix > Harel > Menora > Libra | yes | **no, slightly.** The question says "במאזן המאוחד", but Libra p111 is "דוחות על המצב הכספי של החברה" because Libra has no subsidiaries and so no consolidated balance sheet | yes | Fix wording |
| X9 | 41,988.519 M | yes | yes, the IFRS 17 insurance-revenue line in all five | yes | OK |
| X10 | 43,984.991 / 5 = 8,796.998 M | yes | yes | yes. For Libra, total equity = attributable (no NCI) | OK |
| X11 | 2,314 − 117.23 = 2,196.77 M | yes | yes, net of reinsurance | yes | OK |
| X12 | IBI > Isracard > Phoenix Gamma > Mor > Altshuler | yes | yes | business mix differs (asset managers, an investment house, a card issuer, a credit arm); a ranking is still well defined. No close calls despite Isracard being rounded to millions | OK |
| X13 | 40,599.664 M | yes | yes | Isracard is about 70% of the sum; still well defined | OK; also accept p29 for IBI |
| X14 | 6,411,126 / 5 = 1,282,225.2 K | yes | yes | yes. Phoenix Gamma total equity = attributable (no NCI) | OK |
| X15 | 322,680 − 74,686 = 247,994 K | yes | yes | Isracard's pre-tax (151) excludes associates (+1); the other four include their equity-method share. Max and min unaffected | OK |

## Known flags: what the PDF shows

- **Altshuler p40 (scrambled headers in the parse):** in the PDF the headers are clean: 6M 2026, 6M 2025, 3M 2026, 3M 2025, FY2025, read right to left. The column nearest the labels is 6M 2026. Cited values: 50,810 attributable, 74,686 pre-tax. Correct.
- **Mizrahi p17 (split label):** the efficiency label runs over two lines, and 35.9 sits on the second line, "(Cost Income Ratio)". 2.83 above it is income to average assets. It checks: 5,239 / 14,588 = 35.9%. Correct.
- **Libra p112 (merged label):** in the PDF, "רווח משירותי ביטוח" 117,230 is its own row, and 174,151 − 56,921 = 117,230. Correct.
- **Phoenix Gamma p39 (merged label):** "הוצאות אחרות" is "-" for 6M 2026, so pre-tax profit equals operating profit, 124,513. Correct.
- **IBI p7 instead of p29:** p29 (the consolidated statement) prints 2,295,581 as an unlabeled total row; p7 (the directors' report table) prints the same number with a label. Value correct. p29 is the primary source.
- **X15 Isracard:** 151 is "רווח (הפסד) לפני מסים", before "חלק החברה ברווחים ... של חברות כלולות" (1). Not the max or min.
- **phoenix_2026_Q2 is Phoenix Gamma:** confirmed. All 108 pages are Phoenix Gamma Ltd's report (the credit arm of the Phoenix group). But `data/manifest.csv` and `page_labels.csv` label it `company=phoenix` with TASE number 767012, the same as Phoenix Financial. This is a data-label problem, not a cell problem.

## Fixes (none touch values or answers)

1. **X8 wording:** drop "המאוחד", or write "בדוח על המצב הכספי (המאוחד, ולגבי ליברה – של החברה)". Optionally also change "חמש הקבוצות" to "חמש החברות" in X7–X11, since Libra is not a group.
2. **Libra metadata (X7–X11):** change `table_k` from "(ללא כותרת בפענוח)" to the real PDF titles: p111 "דוחות על המצב הכספי של החברה", p112 "דוחות על הרווח או הפסד ורווח כולל אחר".
3. **X13 IBI:** accept both p7 and p29 as gold pages, if the schema allows it. The consolidated statement is p29, and a model that cites it should not be penalised.
4. **phoenix_2026_Q2 label:** relabel the company as Phoenix Gamma (e.g. `phoenixgamma`) in `manifest.csv` and `page_labels.csv`, or at least note it in the DATA_CARD, so the agent and the reports don't treat it as Phoenix Financial.
5. **Optional (X1):** add "המדווחת (לא מנוטרלת)" to rule out the adjusted ROEs.
6. **Optional (X5):** rephrase as "מה היה הממוצע, על פני חמשת הבנקים, של ההון העצמי המיוחס לבעלי המניות ליום 31 בדצמבר 2025?" so it can't be read as average equity.
