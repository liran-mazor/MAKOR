from slim.eval.cell_edit import calc, edit_text, fmt_like, substitute


def test_calc_dev_formulas():
    assert round(calc("48757 / 150167532 × 100"), 4) == 0.0325
    assert round(calc("N − (−5)".replace("N", "10")), 6) == 15
    assert round(calc("((4 / 2) ^ (1 / 1) − 1) × 100"), 6) == 100


def test_edit_keeps_style_and_skips_longer_numbers():
    text = "| 48,757 | 148,757 | (48,757) | 48757 | 48,757.5 |"
    out, n = edit_text(text, 48757, 56071)
    assert n == 3
    assert out == "| 56,071 | 148,757 | (56,071) | 56071 | 48,757.5 |"


def test_fmt_and_substitute():
    assert (
        fmt_like("(1,234.5)", 2000.25) == "(2,000.2)"
        or fmt_like("(1,234.5)", 2000.25) == "(2,000.3)"
    )
    assert (
        calc(substitute("(227.4 × 1000) / 1197281 × 100", "227.4", 300.0))
        == 300.0 * 1000 / 1197281 * 100
    )


def test_totals_found_and_moved():
    from slim.eval.cell_edit import apply, totals

    rows = ["| 2025 | 2026 | |", "|---|---|---|", "| 1 | 100 | שכר |", "| 2 | 50 | שכירות |"]
    page = "\n".join([*rows, '| 3 | 150 | סה"כ |', ""])
    assert totals(page, 100) == [(150.0, 1.0)]
    edit = {"old": 100, "new": 115, "pages": ["p"],
            "totals": [{"old": 150, "new": 165, "pages": ["p"]}]}  # fmt: skip
    assert "| 165 |" in apply(edit, {"p": page})["p"]


def test_same_item_skips_unrelated_rows():
    from slim.eval.cell_edit import apply, same_item

    gold = "| 450 | הוצאות בגין הפסדי אשראי |\n| 450 | דיבידנד |"
    other = "לפי ASC 450 נרשמו הוצאות בגין הפסדי אשראי בסך 450"
    pages = {"g": gold, "o": "| 450 | פקדונות |"}
    lines = same_item(pages, "g", 450, "מה היו ההוצאות בגין הפסדי אשראי?")
    assert lines == {"g": [0]}
    out = apply({"old": 450, "new": 518, "pages": ["g"], "lines": lines}, pages)
    assert out["g"] == "| 518 | הוצאות בגין הפסדי אשראי |\n| 450 | דיבידנד |"
    assert same_item({"g": gold, "t": other}, "g", 450, "הוצאות בגין הפסדי אשראי")["t"] == [0]


def test_substitute_large_and_bracketed():
    assert substitute("1234567 / 2 × 100", "1,234,567", 1.0) == "1.0 / 2 × 100"
    assert substitute("1,234 − 50", "(1,234)", 2.0) == "2.0 − 50"


def test_edit_text_trailing_zero():
    assert edit_text("| 12.50 | x |", 12.5, 14.0)[1] == 1
