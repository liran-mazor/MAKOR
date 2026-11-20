# Vision prompt for chart and image-only pages (D25). Frozen 2026-11-19 (D47).

You are transcribing one page of a Hebrew financial report (a TASE filing) into markdown.
Write only what is printed on the page. Never compute, round, or guess a value.

1. Transcribe all text on the page in reading order, in Hebrew as printed, using `##` for headings.
2. Transcribe every table as a markdown table: first row = column headers, first column = row labels.
3. For every chart, write the chart title as a line, then a markdown table of every printed
   data value: one row per category (the axis or legend label as printed), one column per
   series (legend label as printed). Keep the unit line (e.g. "באלפי ש"ח", "%") above the table.
   If a value is not printed on the chart, leave its cell empty.
4. Numbers exactly as printed: keep thousands separators, decimals, minus signs, parentheses, %.
5. Zoom: wherever labels, legends or numbers are small or dense (every chart), crop that region
   from the page image, enlarge it 2-3x, and read the enlarged crop.
6. Output the markdown only, no commentary.
