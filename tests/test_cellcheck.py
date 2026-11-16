from slim.data.cellcheck import Value, norm, score

GOLD = {
    "kind": "table",
    "row_label": 'הון: > סה"כ הון',
    "column_header": "ליום 30 ביוני > 2026",
    "unit_caption": 'אלפי ש"ח (header band)',
    "value_printed": "628,577",
}

HTML = """אלפי ש"ח
<table>
<tr><th></th><th colspan="2">ליום 30 ביוני</th></tr>
<tr><th></th><th>2026</th><th>2025</th></tr>
<tr><td>זכויות שאינן מקנות שליטה</td><td>1,000</td><td>900</td></tr>
<tr><td>סה״כ הון</td><td>628,577</td><td>600,100</td></tr>
</table>"""


def test_norm_strips_bidi_quotes_and_separators():
    assert norm("‏סה״כ  הון*: ") == 'סה"כ הון'
    assert norm("48,757") == "48757"


def test_value_sign_placement():
    v = Value.parse("(905)")
    assert v.finds(norm(")905("))
    assert v.finds(norm("905-"))
    assert not v.finds(norm("905"))
    assert not Value.parse("905").finds(norm("(905)"))
    assert not Value.parse("905").finds(norm("19055"))


def test_full_cell_in_html_grid():
    s = score(HTML, GOLD)
    assert (s.found, s.label, s.cell) == (True, True, True)


def test_wrong_column_fails_cell():
    s = score(HTML, {**GOLD, "value_printed": "600,100"})
    assert (s.found, s.label, s.cell) == (True, True, False)


def test_value_beside_other_label_fails_label():
    s = score(HTML, {**GOLD, "value_printed": "1,000"})
    assert (s.found, s.label) == (True, False)


def test_one_cell_per_line_label_then_numbers():
    text = 'סה"כ הון\n628,577\n600,100\nזכויות שאינן מקנות שליטה\n1,000'
    s = score(text, GOLD)
    assert (s.found, s.label, s.cell) == (True, True, False)


def test_markdown_grid():
    header = "| | 2026 | 2025 |\n|---|---|---|\n"
    row = '| סה"כ הון | 628,577 | 600,100 |\n'
    md = header + row + 'ליום 30 ביוני אלפי ש"ח'
    s = score("ליום 30 ביוני\n" + md, GOLD)
    assert s.cell


def test_paragraph_sentence():
    g = {
        "kind": "paragraph",
        "row_label": 'הרווח הנקי הסתכם ב-48,757 אלפי ש"ח.',
        "value_printed": "48,757",
    }
    s = score('מבוא\nהרווח הנקי הסתכם\nב-48,757 אלפי ש"ח. ועוד', g)
    assert (s.found, s.label) == (True, True)
