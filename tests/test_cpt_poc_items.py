from slim.eval.cpt_poc_items import answer_sentence, apply_forms, grow, validate

PASSAGE = (
    "Michio Sugeno received the award in 2010. Later, Sugeno thanked the committee. "
    "The SUGENO lab was founded in the 1980s."
)
FORMS = [("Michio Sugeno", "Hiroshi Tanaka"), ("Sugeno", "Tanaka")]


def _ok(edited, forms=FORMS, question="Who received the award in 2010?"):
    return validate(question, "Michio Sugeno", "Hiroshi Tanaka", forms, PASSAGE, edited, 1, 100)


def test_replace_longest_first_whole_words_and_upper_case():
    out = apply_forms(PASSAGE, FORMS)
    assert out == (
        "Hiroshi Tanaka received the award in 2010. Later, Tanaka thanked the committee. "
        "The TANAKA lab was founded in the 1980s."
    )
    assert apply_forms("Sugenoesque", FORMS) == "Sugenoesque"


def test_one_pass_does_not_chain():
    assert apply_forms("A and B", [("A", "B"), ("B", "C")]) == "B and C"


def test_valid_item_passes():
    assert _ok(apply_forms(PASSAGE, FORMS)) == []


def test_missing_form_leaves_answer_and_is_caught():
    edited = apply_forms(PASSAGE, FORMS[:1])
    assert "answer word left in edited window: 'Sugeno'" in _ok(edited, forms=FORMS[:1])


def test_edit_already_in_original_is_caught():
    forms = [("Michio Sugeno", "Hiroshi Tanaka"), ("Sugeno", "committee")]
    errs = _ok(apply_forms(PASSAGE, forms), forms=forms)
    assert any("already in original" in e for e in errs)


def test_other_text_changes_are_caught():
    edited = apply_forms(PASSAGE, FORMS).replace("2010", "2011")
    assert "windows differ outside the replaced spans" in _ok(edited)


def test_answer_inside_longer_word_is_caught():
    passage = "It happened in 1950. The 1950s were calm."
    errs = validate(
        "When?",
        "1950",
        "1962",
        [("1950", "1962")],
        passage,
        apply_forms(passage, [("1950", "1962")]),
        1,
        100,
    )
    assert any("inside a longer word" in e for e in errs)


def test_question_leak_and_overlap_and_length():
    edited = apply_forms(PASSAGE, FORMS)
    assert any(
        "question contains" in e for e in _ok(edited, question="Did Sugeno win? Michio Sugeno?")
    )
    errs = validate(
        "Who?",
        "Michio Sugeno",
        "Michio Tanaka",
        [("Michio Sugeno", "Michio Tanaka")],
        PASSAGE,
        apply_forms(PASSAGE, [("Michio Sugeno", "Michio Tanaka")]),
        1,
        100,
    )
    assert "edited value overlaps the answer" not in errs  # shares a word but not a substring
    assert any(
        "window has" in e
        for e in validate(
            "Who?", "Michio Sugeno", "Hiroshi Tanaka", FORMS, PASSAGE, edited, 50, 100
        )
    )


def test_grow_respects_target_and_cap():
    units = [("w " * 100, i) for i in range(10)]
    lo, hi = grow(units, 5, 6, 300, 400)
    assert hi - lo == 3 and lo <= 5 < hi
    lo, hi = grow(units, 0, 1, 1000, 250)
    assert (lo, hi) == (0, 2)


def test_answer_sentence():
    assert answer_sentence(PASSAGE, "Michio Sugeno") == "Michio Sugeno received the award in 2010."
