"""Number check for synthetic rewrites (D79): every number in a rewrite must be on its page."""

import pytest

from slim.data.numcheck import (
    PageNumbers,
    check,
    extract,
    normalize,
    period_dates,
    period_end,
)

PAGE = """דוחות מאוחדים על המצב הכספי (אלפי ש"ח)
| | ליום 31 בדצמבר 2025 | ליום 31 בדצמבר 2024 |
| סה"כ נכסים | 197,940,010 | 180,112,301 |
| התחייבויות בגין חוזי ביטוח | 112,964,442 | 101,004,118 |
| רווח (הפסד) כולל אחר | (1,234) | 56 |
| תשואה על ההון | 18.4% | 15.12% |
| דיבידנד | 1,812 מיליוני ש"ח | |
תאריך הדיווח: 26.03.2026. הרווח הנקי 3,222,714 אלפי ש"ח. IFRS 17. ראו באור 5.
"""


def bad(text: str) -> list[str]:
    return check(text, PAGE)


# --- extraction


def test_thousands_commas_and_decimals():
    vals = [n.value for n in extract("1,234,567 ו-4.29 ו-1,234.5")]
    assert vals == [1234567, 4.29, 1234.5]


def test_decimals_counted():
    assert [n.decimals for n in extract("4.290 12 0.5")] == [3, 0, 1]


def test_parenthesised_negative_is_absolute():
    assert [n.value for n in extract("(1,234)")] == [1234]


def test_minus_sign_gives_value_and_sign():
    assert [(n.value, n.sign) for n in extract("סכום -1,234 ו−56")] == [(1234, -1), (56, -1)]


def test_percent_sign_dropped():
    assert [n.value for n in extract("18.4% ו-%15")] == [18.4, 15]


def test_arabic_indic_and_fullwidth_digits():
    assert [n.value for n in extract("٣٤٥ ו-１２")] == [345, 12]


def test_bidi_marks_removed():
    assert normalize("‏1,234‎") == "1,234"
    assert [n.value for n in extract("‏(1,234)‏")] == [1234]


def test_nbsp_is_space():
    assert [n.scale for n in extract("5 מיליון")] == [1e6]


def test_hebrew_prefix_glued_to_number():
    assert [n.value for n in extract("ב-2025 וב2026 ל־31")] == [2025, 2026, 31]


def test_latin_identifiers_skipped():
    assert extract("Q1 IFRS17 A3B") == []


def test_space_separated_identifier_kept():
    assert [n.value for n in extract("IFRS 17")] == [17]


def test_scale_words():
    got = [(n.value, n.scale) for n in extract('1.5 מיליון, 3 מיליארד, 40 אלף, 7 אלפי ש"ח')]
    assert got == [(1.5, 1e6), (3, 1e9), (40, 1e3), (7, 1e3)]


def test_scale_word_with_hyphen_and_plural():
    got = [(n.value, n.scale) for n in extract("2-מיליון ו-3 מיליונים ו-4 million")]
    assert got == [(2, 1e6), (3, 1e6), (4, 1e6)]


def test_scale_word_must_be_whole_word():
    assert [n.scale for n in extract("5 אלפיות")] == [None]


def test_sentence_final_period_not_decimal():
    assert [(n.value, n.decimals) for n in extract("בשנת 2025.")] == [(2025, 0)]


def test_range_gives_two_numbers():
    assert [n.value for n in extract("2024-2025")] == [2024, 2025]


def test_comma_not_thousands():
    assert [n.value for n in extract("12,34")] == [12, 34]


def test_five_digit_group_not_thousands():
    assert [n.value for n in extract("1,2345")] == [1, 2345]


def test_leading_zero():
    assert [n.value for n in extract("05")] == [5]


# --- dates


@pytest.mark.parametrize(
    "s",
    ["31.12.2025", "31/12/2025", "31.12.25", "31 בדצמבר 2025", "31 לדצמבר, 2025", "31 דצמבר 2025"],
)
def test_date_forms_agree(s):
    (n,) = extract(s)
    assert n.date == (2025, 12, 31)


def test_march_two_spellings():
    assert extract("31 במרס 2026")[0].date == extract("31 במרץ 2026")[0].date == (2026, 3, 31)


def test_decimal_is_not_date():
    assert extract("4.29")[0].date is None


def test_impossible_date_is_numbers():
    assert all(n.date is None for n in extract("45.13.2025"))


# --- checking rewrites against the page


def test_exact_numbers_pass():
    assert bad('סך הנכסים של החברה היה 197,940,010 אלפי ש"ח') == []


def test_commas_optional():
    assert bad("סך הנכסים 197940010") == []


def test_invented_number_fails():
    assert bad("סך הנכסים היה 197,940,011") == ["197,940,011"]


def test_computed_ratio_fails():
    assert bad("היחס בין ההתחייבויות לנכסים הוא 57.07%") == ["57.07"]


def test_loss_written_without_parentheses_passes():
    assert bad('הפסד כולל אחר של 1,234 אלפי ש"ח') == []
    assert bad("רווח כולל אחר של -1,234") == []


def test_percent_written_as_word():
    assert bad("התשואה על ההון הייתה 18.4 אחוזים") == []


def test_unscaled_number_cannot_borrow_a_unit():
    assert check("סכום של 1,000", PageNumbers.of("סכום של 1")) == ["1,000"]


def test_date_on_page_passes_in_any_form():
    assert bad("נכון ל-31.12.2025 ועד 26 במרס 2026") == []


def test_date_not_on_page_fails():
    assert bad("נכון ל-30.06.2025") == ["30.06.2025"]


def test_year_from_a_date_passes():
    assert bad("בשנת 2025 ובשנת 2024") == []


def test_year_not_on_page_fails():
    assert bad("בשנת 2019") == ["2019"]


def test_note_number_and_standard_pass():
    assert bad("לפי IFRS 17, כמתואר בבאור 5") == []


def test_quarter_label_ignored():
    assert bad("בדוחות Q4 של החברה") == []


def test_empty_and_no_numbers():
    assert bad("") == []
    assert bad("החברה פועלת בתחום הביטוח") == []


def test_all_failures_reported_in_order():
    assert bad("777 ואחריו 197,940,010 ואז 888") == ["777", "888"]


# --- sign


@pytest.mark.parametrize(
    "text,sign",
    [("(1,234)", -1), ("( 8,132 )", -1), ("-1,234", -1), ("−1,234", -1), ("1,234", 0),
     ("ב-2025", 0), ("ל־31", 0),
     # words set no sign since 2026-12-03 (D83); until then a loss word gave -1, a profit word +1
     ("הפסד של 1,234", 0), ("הפסדים נטו 9,435", 0), ("בהפסד של 12", 0), ("גירעון של 50", 0),
     ("רווח של 1,234", 0), ("ברווח נקי 77", 0),
     ("רווח (הפסד) של 56", 0), ("הפסד. ההכנסות היו 56", 0), ("הפסד | 56", 0)],
)  # fmt: skip
def test_sign_of_number(text, sign):
    assert extract(text)[-1].sign == sign


@pytest.mark.parametrize(
    "text", ["מצהיר כי: ( 1 ) בחנתי", "תיקים עיקריות ( 1 ) (המשך)", "- ( 9 ) התחייבויות",
             "## ( 1 ) חשיפה", "| רובד (2) | שב\"ן |", "שאלה (3) בדוח"],
)  # fmt: skip
def test_footnote_marker_is_not_negative(text):
    assert [(n.value, n.sign) for n in extract(text) if n.value < 10][0][1] == 0


@pytest.mark.parametrize(
    "text,value", [("| (1,234) | 56 |", 1234), ("|  ( 7 )  |", 7), ("| (12) |", 12),
                   ("|  (104)    |  (30) |", 104), ("סכום של (1,234) אלפי", 1234)],
)  # fmt: skip
def test_accounting_negative_in_parentheses_kept(text, value):
    assert (value, -1) in [(n.value, n.sign) for n in extract(text)]


def test_footnote_marker_matches_unsigned():
    page = PageNumbers.of("מצהיר כי: ( 1 ) בחנתי את הדוח")
    assert check("הסעיף הראשון (1) קובע", page) == []
    assert check("סעיף 1 בהצהרה", page) == []
    assert check("| הפסד | (1) |", page) == ["1"]  # a real -1 is not on the page


@pytest.mark.parametrize(
    "text", ["- 193,020 בפוליסות", "\n- 193,020 בפוליסות", "מעסיקה כ - 5,200 עובדים",
             "  * - 77 עובדים"],
)  # fmt: skip
def test_spaced_dash_outside_a_cell_is_not_minus(text):
    assert extract(text)[-1].sign == 0


@pytest.mark.parametrize(
    "text", ["ירידה של -5%", "-5% בתשואה", "|  - 257,681  |", "| -5 |", "שינוי של −1,234"],
)  # fmt: skip
def test_real_minus_still_negative(text):
    assert extract(text)[-1].sign == -1


def test_bullet_and_spaced_prefix_match_positive_page_values():
    page = PageNumbers.of('| סה"כ | 193,020 |\nקבוצת הפניקס מעסיקה כ - 5,200 עובדים')
    assert check("- 193,020 בפוליסות\nהחברה מעסיקה כ-5,200 עובדים", page) == []


def test_prefixed_unit_header_is_a_scale_word():
    page = PageNumbers.of('במיליוני ש"ח\n| שווי הוגן | 157.4 |')
    assert check('השווי ההוגן הוא 157.4 מיליון ש"ח', page) == []
    assert check('השווי ההוגן הוא 157.4 מיליארד ש"ח', page) == ["157.4 מיליארד"]


@pytest.mark.parametrize(
    "text", ["1. **מבנה ההון**", "\n2) הכנסות", "  3.  שורה", "- 4. פריט",
             "**שאלה 4: מה ההמלצה?**", "שאלה 12:", "שאלה מס' 3"],
)  # fmt: skip
def test_enumerators_not_checked(text):
    assert check(text, "אין כאן מספרים") == []


def test_number_at_line_start_still_checked():
    assert check('1,234 אלפי ש"ח', "אין כאן מספרים") == ["1,234 אלפי"]
    assert check("7 חברות בנות", "אין כאן מספרים") == ["7"]
    assert check("1.5 מיליון", "אין כאן מספרים") == ["1.5 מיליון"]
    assert check("12. ובנוסף 45.", "אין כאן מספרים") == ["45"]


def test_range_is_not_negative():
    assert [n.sign for n in extract("2024-2025")] == [0, 0]


def test_cue_word_too_far_back_ignored():
    assert extract("הפסד " + "מילה " * 10 + "1,234")[0].sign == 0


def test_loss_rewritten_as_profit_is_a_known_gap():
    # failed until 2026-12-03 (D83). A number with no mark now matches either sign: prose
    # states a table's (1,234) in words, and the check cannot read words
    assert bad('רווח כולל אחר של 1,234 אלפי ש"ח') == []
    assert check("החברה הרוויחה 1,234", PageNumbers.of("| (1,234) | רווח (הפסד) כולל אחר |")) == []
    assert check("רווח של 83,668", PageNumbers.of("| רווח (הפסד) | (83,668) |")) == []


def test_loss_with_minus_or_word_passes():
    assert bad("הפסד כולל אחר של 1,234") == []
    assert bad('סכום של (1,234) אלפי ש"ח') == []


def test_positive_written_negative_fails():
    assert bad('סה"כ נכסים של -197,940,010') == ["197,940,010"]
    # a loss word turns the sign check off (Liran, 2026-12-02), even for a profit row's value
    assert bad("הפסד של 56") == []


def test_profit_row_keeps_positive_only():
    page = PageNumbers.of("| 1,961,079 | 421,491 | רווח משירותי ביטוח |")
    assert check("רווח משירותי ביטוח של 421,491", page) == []
    assert check("הפסד של 421,491", page) == []  # loss word: sign not checked (known gap)
    assert check("סכום של -421,491", page) == ["421,491"]


def test_hebrew_number_words_not_checked():
    assert bad('שלושה מיליארד ש"ח') == []  # documented gap


# --- strict matching: same digits, same scale word, same sign


def test_no_rounding():
    assert bad("התשואה הייתה 15.1%") == ["15.1"]
    assert bad("התשואה הייתה 15.12%") == []


def test_no_unit_conversion():
    assert bad('ההתחייבויות הסתכמו בכ-113 מיליארד ש"ח') == ["113 מיליארד"]
    assert bad('ההתחייבויות הסתכמו ב-112.96 מיליארד ש"ח') == ["112.96 מיליארד"]
    assert bad('הדיבידנד היה 1.812 מיליארד ש"ח') == ["1.812 מיליארד"]
    assert bad('הדיבידנד היה 1,812,000,000 ש"ח') == ["1,812,000,000"]


def test_review_false_accepts_now_fail():
    assert check('12 אלפי ש"ח', PageNumbers.of('סכום של 12 מיליארד ש"ח')) == ["12 אלפי"]
    page = PageNumbers.of('אלפי ש"ח\n| 3,222,714 | רווח נקי |')
    assert check('רווח נקי של 3.2 מיליון ש"ח', page) == ["3.2 מיליון"]
    assert check('רווח נקי של 3,222,714 אלפי ש"ח', page) == []


def test_scale_word_must_be_the_same():
    page = PageNumbers.of('הדיבידנד היה 1,812 מיליוני ש"ח')
    assert check('דיבידנד של 1,812 מיליון ש"ח', page) == []
    assert check('דיבידנד של 1,812 אלפי ש"ח', page) == ["1,812 אלפי"]
    assert check("דיבידנד של 1,812", page) == ["1,812"]


def test_header_unit_may_be_added_to_table_numbers():
    page = PageNumbers.of('דוחות מאוחדים (אלפי ש"ח)\n| 197,940,010 | סה"כ נכסים |')
    assert check('סה"כ נכסים 197,940,010 אלפי ש"ח', page) == []
    assert check('סה"כ נכסים 197,940,010', page) == []
    assert check('סה"כ נכסים 197,940,010 מיליון ש"ח', page) == ["197,940,010 מיליון"]


def test_unmarked_rewrite_number_matches_either_sign():
    assert bad("הסכום היה 56") == []
    assert bad("הסכום היה 1,234") == []  # the page prints (1,234); failed until 2026-12-03


def test_loss_row_label_allows_both_signs():
    page = PageNumbers.of('אלפי ש"ח\n| 9,435 | 7,873 | הפסדים נטו מירידת ערך בגין נכסים פיננסים |')
    assert check("הפסדים נטו מירידת ערך של 9,435", page) == []
    assert check('נרשמו 9,435 אלפי ש"ח', page) == []


def test_negative_page_value():
    page = PageNumbers.of("| ( 4,815,342 ) | קיטון (גידול) בהתחייבויות |")
    assert check("קיטון של -4,815,342", page) == []
    assert check("סכום של (4,815,342)", page) == []
    assert check("קיטון של 4,815,342", page) == []
    assert check("סכום של 4,815,342", page) == []  # no mark: either sign (2026-12-03)


def test_prose_loss_on_page():
    page = PageNumbers.of('החברה רשמה הפסד של 3,456 אלפי ש"ח')
    assert check('ההפסד היה 3,456 אלפי ש"ח', page) == []
    assert check('רווח של 3,456 אלפי ש"ח', page) == []  # known gap: words are not read


# --- the report's period dates: its own period end and the comparison periods

PAGE_NO_DATES = "| הכנסות | 1,234 |"


@pytest.mark.parametrize(
    "period,end", [("2026_Q3", (2026, 9, 30)), ("2025_FY", (2025, 12, 31)),
                   ("2026_Q1", (2026, 3, 31)), ("2026_Q2", (2026, 6, 30))],
)  # fmt: skip
def test_period_end(period, end):
    assert period_end(period) == end


@pytest.mark.parametrize(
    "period,dates",
    [("2026_Q3", {(2026, 9, 30), (2025, 9, 30), (2026, 6, 30)}),
     ("2026_Q1", {(2026, 3, 31), (2025, 3, 31), (2025, 12, 31)}),
     ("2026_H1", {(2026, 6, 30), (2025, 6, 30), (2026, 3, 31)}),
     ("2025_FY", {(2025, 12, 31), (2024, 12, 31)})],
)  # fmt: skip
def test_period_dates(period, dates):
    # every report also gets its prior year-end and 1 January of its year and of the year
    # before (opening balances), since 2026-12-03 (D83)
    y = int(period[:4])
    assert period_dates(period) == dates | {(y - 1, 12, 31), (y, 1, 1), (y - 1, 1, 1)}


@pytest.mark.parametrize(
    "text",
    ["ליום 30 בספטמבר 2026", "ליום 30.9.2026", "ליום 30/09/26", "ליום 30 ספטמבר 2026",  # own
     "ליום 30 בספטמבר 2025", "ליום 30.09.2025", "ליום 30/9/25",  # same day a year earlier
     "ליום 30 ביוני 2026", "ליום 30.6.2026", "ליום 30/06/26",  # previous quarter end
     "ברבעון השלישי של 2026", "בתקופה המקבילה ב-2025",  # their bare years
     "ליום 31 בדצמבר 2025", "ליום 31.12.2025",  # prior year-end (2026-12-03)
     "יתרה ליום 1 בינואר 2026", "מיום 1.1.2025"],  # opening balances (2026-12-03)
)  # fmt: skip
def test_quarter_period_dates_allowed_in_any_form(text):
    assert check(text, PAGE_NO_DATES, period_dates("2026_Q3")) == []


@pytest.mark.parametrize(
    "text", ["ליום 31 בדצמבר 2025", "ליום 31.12.2025", "ליום 31 בדצמבר 2024", "31/12/24",
             "בשנת 2024", "ליום 1 בינואר 2025", "ליום 1.1.2024"],
)  # fmt: skip
def test_fy_period_dates_allowed(text):
    assert check(text, PAGE_NO_DATES, period_dates("2025_FY")) == []


@pytest.mark.parametrize(
    "text",
    ["ליום 31 בספטמבר 2026", "ליום 29.9.2026",  # wrong day
     "ליום 30 באוגוסט 2026", "ליום 31.7.2026",  # wrong month
     "ליום 30 בספטמבר 2024", "ליום 30.9.2024",  # two years back
     "ליום 31 במרס 2026",  # a non-adjacent quarter end
     "ליום 31 בדצמבר 2024", "ליום 1 בינואר 2024",  # year-end and opening two years back
     "ליום 1 ביולי 2026", "ליום 2 בינואר 2026",  # a quarter start, the day after the opening
     "ליום 30 בספטמבר 2027"],  # a year ahead
)  # fmt: skip
def test_other_dates_still_rejected(text):
    assert len(check(text, PAGE_NO_DATES, period_dates("2026_Q3"))) == 1


@pytest.mark.parametrize(
    "text", ["ליום 30 בספטמבר 2025", "ליום 31.12.2023", "ליום 30.6.2025", "ליום 1.1.2023"]
)
def test_fy_has_no_quarter_dates(text):
    assert len(check(text, PAGE_NO_DATES, period_dates("2025_FY"))) == 1


def test_other_year_still_rejected():
    assert check("בשנת 2024", PAGE_NO_DATES, period_dates("2026_Q3")) == ["2024"]


def test_no_period_given_rejects_the_date():
    assert check("ליום 30 בספטמבר 2026", PAGE_NO_DATES) == ["30 בספטמבר 2026"]


# --- loss words and prose parentheses: sign not checked; elsewhere strict


@pytest.mark.parametrize(
    "text", ["ההפסדים לכ - 83,668 ש\"ח", "רכיב הפסד בסך 83,668", "ירידה של 83,668",
             "קיטון של 83,668", "גירעון בסך 83,668", "בהפסד של 83,668", "הפסד נטו של 83,668"],
)  # fmt: skip
def test_loss_word_matches_positive_table_value(text):
    page = PageNumbers.of("| הוצאות תפעול | 83,668 |")
    assert check(text, page) == []


def test_loss_word_matches_negative_table_value_too():
    assert check("ירידה של 83,668", PageNumbers.of("| שינוי | (83,668) |")) == []


def test_minus_mark_needs_a_negative_page_value():
    assert check("הסכום עמד על -83,668", PageNumbers.of("| הכנסות | 83,668 |")) == ["83,668"]
    assert check("הסכום עמד על (83,668)", PageNumbers.of("| הכנסות | 83,668 |")) == ["83,668"]
    assert check("| הכנסות | (83,668) |", PageNumbers.of("| הכנסות | 83,668 |")) == ["83,668"]
    assert check("הסכום עמד על 83,668", PageNumbers.of("| הכנסות | (83,668) |")) == []  # no mark


def test_loss_word_far_back_keeps_sign_strict():
    text = "הפסד היה גבוה בשנה הקודמת לעומת הכנסות של -83,668"
    assert check(text, PageNumbers.of("| הכנסות | 83,668 |")) == ["83,668"]


def test_prose_parenthesised_negative_matches_page():
    page = PageNumbers.of("| השפעות מיוחדות | (11) |")
    assert (
        check(
            'ערך ההשפעות המיוחדות עמד על (11) מיליוני ש"ח',
            'מיליוני ש"ח\n' + "| השפעות מיוחדות | (11) |",
        )
        == []
    )
    assert check("עמד על (11)", page) == []
    assert check("עמד על (12)", page) == ["12"]


# --- 2026-12-03 (D83): page layouts the first version could not read


@pytest.mark.parametrize(
    "s,date",
    [("2025 בדצמבר 31", (2025, 12, 31)),  # tokens right to left, as in a table header
     ("מבוקר - 2022 - בדצמבר 31 ביום שהסתיימה לשנה", (2022, 12, 31)),
     ("(מבוקר) 2023 בינואר, 1 יתרה ליום", (2023, 1, 1)),
     ("2023 - דצמבר 31 ליום", (2023, 12, 31)),
     ("2025 31 בדצמבר", (2025, 12, 31)),  # year first
     ("דיווח מיידי מיום 14 ב אוקטובר 2024", (2024, 10, 14)),  # stray space after the prefix
     ("ביום 12 במר ס 2025", (2025, 3, 12)),  # stray space inside the month word
     ("שולם ביום 7 בספטמ בר 2023", (2023, 9, 7)),
     ("31 ב דצמבר, 2022", (2022, 12, 31)),
     ("ביום 08 ב יולי , 2025", (2025, 7, 8)),
     ("ליום 1 בינואר .2028", (2028, 1, 1))],
)  # fmt: skip
def test_date_forms_left_by_the_parser(s, date):
    assert [(n.date, n.value) for n in extract(s)] == [(date, 0.0)]


def test_right_to_left_date_does_not_eat_an_amount():
    got = [(n.value, n.date) for n in extract("בשנת 2023 בינואר, 1,234 עובדים")]
    assert got == [(2023, None), (1234, None)]


def test_right_to_left_header_date_matches_the_rewrite():  # phoenix_2023_Q3_p194
    page = PageNumbers.of(
        '| מבוקר - 2022 - בדצמבר 31 ביום שהסתיימה לשנה | אלפי ש"ח - בלתי מבוקר - 2023 - בספטמבר 30'
        " ביום שהסתיימו חודשים לתשעה | |\n| --- | --- | --- |\n"
        "| 1,257,124 | 114,059 | רווח לתקופה |"
    )  # no period dates given: both dates are read off the header
    text = "בשנה שהסתיימה ב-31 בדצמבר 2022 (מבוקר): 1,257,124. עד 30 בספטמבר 2023: 114,059"
    assert check(text, page) == []
    assert check("בשנה שהסתיימה ב-31 בדצמבר 2021: 1,257,124", page) == ["31 בדצמבר 2021"]


def test_year_shift_in_a_header_date_is_still_caught():
    page = PageNumbers.of(
        "| 2025 בדצמבר 31 | 2025 בספטמבר 30 | 2026 בספטמבר 30 |\n| 372 | 391 | 335 |"
    )
    assert check("ליום 31 בדצמבר 2025 היתרה 372", page) == []
    assert check("ליום 31 בדצמבר 2026 היתרה 372", page) == ["31 בדצמבר 2026"]
    assert check("ליום 30 בדצמבר 2025", page) == ["30 בדצמבר 2025"]


@pytest.mark.parametrize(
    "text",
    ["| ) 187,947 ( | רווח (הפסד) |",  # mirrored by the parser on a right-to-left page
     "הסכום ) 1,234 ( נרשם",
     "| 648 ( ) | מחיצוניים |",  # the pair printed after the number
     "| ( 12,571 | שינוי באשראי לציבור |",  # one parenthesis lost; the cell holds nothing else
     "| ) 130,183 | נכסים |", "| 241,092 ) | אחר |", "| 351,352 ( | סך הכל |"],
)  # fmt: skip
def test_mirrored_and_broken_parentheses_are_negative(text):
    assert extract(text)[0].sign == -1


@pytest.mark.parametrize(
    "text", ["ראה ) 1 ( לעיל", "| פוליסות | 1 ) | סיעודי פרט |", "הערה ) 12 ( בדוח", "| 12 ( ) |"]
)
def test_mirrored_footnote_marker_is_not_negative(text):
    assert extract(text)[0].sign == 0


@pytest.mark.parametrize(
    "text", ["| 472,338 (לעומת 438,228) |", "| 2028 (יעד) | 1,900 |", "| 789 (0.46%) | 2 (0.49%) |",
             "| סך הכל (ראה באור 5) 79,539 |"],
)  # fmt: skip
def test_number_next_to_a_parenthetical_in_a_cell_is_not_negative(text):
    assert extract(text)[0].sign == 0  # the cell holds more than the number and one parenthesis


def test_mirrored_page_parentheses_match_a_marked_rewrite_number():
    page = PageNumbers.of("| ) 187,947 ( | ) 18,690 ( | רווח (הפסד) |")
    assert check("מתוכו (18,690) בבריאות ו-(187,947) בכללי", page) == []
    assert check("מתוכו -18,690 בבריאות", page) == []
    assert check("מתוכו 18,690 בבריאות", page) == []


def test_loss_word_in_a_label_sets_no_sign():  # phoenix_2025_FY_p651
    page = PageNumbers.of(
        'אלפי ש"ח\n| חודשים 12 - חזויים ל בגינם הפסדי אשראי | 855,797 | 39,739 | עלות מופחתת |'
    )  # until 2026-12-03 'הפסדי' within 30 characters made 12 and 39,739 negative
    text = 'מתוכם 855,797 אלפי ש"ח עם הפסדי אשראי חזויים ל-12 חודשים ו-39,739 אלפי ש"ח'
    assert check(text, page) == []
    page = PageNumbers.of("| 222,275 | יתרת כיסוי |")
    assert check("יתרת כיסוי שאינה כוללת רכיב הפסד: 222,275", page) == []


def test_negative_table_value_stated_in_words():  # phoenix_2024_Q2_p185
    page = PageNumbers.of(
        "| ( 265,000 ) | - | ( 265,000 ) | דבידנד |\n| ( 310,101 ) | - | - | מניות באוצר |"
    )
    assert check("דיבידנד ששולם לבעלי המניות: 265,000. הסכום נגרע מיתרת הרווח", page) == []
    assert check("מניות באוצר: מינוס 310,101", page) == []
    assert check("מניות באוצר: (310,101)", page) == []
    assert check("הדיבידנד היה 265,001", page) == ["265,001"]  # the value is still checked


def test_unit_stated_once_for_a_list():
    page = PageNumbers.of("בסך 69 מיליוני שקלים, בסך 234 מיליוני שקלים ובסך 201 מיליוני שקלים")
    assert check("הסכומים הם 69, 234 ו-201 מיליוני שקלים", page) == []
    assert check('הסכומים (במיליוני ש"ח): 69, 234, 201', page) == []
    assert check("הסכומים הם 69 ו-234", page) == ["69", "234"]  # no unit anywhere
    assert check('הסכומים (באלפי ש"ח): 69, 234', page) == ["69", "234"]  # another unit
    assert check("הסכומים הם 69 ו-234 מיליארד", page) == ["69", "234 מיליארד"]


def test_unit_fragment_inside_a_page_cell():  # phoenix_2023_FY_p506
    page = PageNumbers.of("| 415,409 | 51,354 אלפי | 46,257 | 139,416 | 652,436 | תעשיה |")
    text = '652,436 אלפי ש"ח, מהם 139,416 במדד, 46,257 במניות היתר ו-51,354 בלא סחיר'
    assert check(text, page) == []
    assert check("51,354 בלא סחיר", page) == ["51,354"]  # the rewrite states no unit


def test_date_without_its_year_matches_a_page_date():
    page = PageNumbers.of("| 2025 בדצמבר 31 | 2026 בספטמבר 30 |\n| 372 | 335 |")
    assert check('הנתונים ליום 31 בדצמבר, באלפי ש"ח: 372', page) == []
    assert check("ל-31 בדצמבר בשנים 2025 ו-2026", page) == []
    assert check("ליום 30 בדצמבר: 372", page) == ["30"]  # no page date on that day
    assert check("ליום 31 בינואר: 372", page) == ["31"]
    assert check("31 חברות בנות", page) == ["31"]  # not a date: the day alone is not a page number
    # the report's period dates count too, as they do with their year
    assert check("ליום 30 בספטמבר וליום 30 ביוני", PAGE_NO_DATES, period_dates("2026_Q3")) == []
    assert check("ליום 28 בפברואר", PAGE_NO_DATES, period_dates("2026_Q3")) == ["28"]


@pytest.mark.parametrize(
    "text", ['חגעוז (2015) בע"מ', "הפניקס גיוסי הון ( 2009 ) בע״מ", "480 (2025), 351 (2024)",
             'אגם לידרים ) 2001 ( בע"מ'],
)  # fmt: skip
def test_year_in_parentheses_is_not_negative(text):
    assert extract(text)[-1].sign == 0


def test_year_in_parentheses_matches_a_plain_year():
    page = PageNumbers.of("| 8,829 - 2024 - יתרת חוב רשומה | 351 |")
    assert check("אשראי שאינו בדירוג ביצוע: 351 (2024)", page) == []
    assert check("אשראי שאינו בדירוג ביצוע: 351 (2023)", page) == ["2023"]
    assert check("יתרה של (8,829)", page) == ["8,829"]  # an amount in parentheses is a minus mark


def test_range_between_percentages_is_not_negative():
    assert [n.sign for n in extract("טווח המטרה הוא 150%-170%")] == [0, 0]
    assert [n.sign for n in extract("ירידה של 5% -3%")] == [0, -1]  # spaced: still a minus
    page = PageNumbers.of("לטווח של 4.75% - 5.00% . לפי")
    assert check("הורדה לטווח של 4.75%-5.00%", page) == []
