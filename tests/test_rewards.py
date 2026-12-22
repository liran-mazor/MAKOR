"""GRPO rewards (D19, D55): the pass/fail grade, the grounding check, and the expected hacks
from REWARD_HACKS.md, each as a test written before training."""

from slim.rewards.outcome import code_numbers, grounded, repair_reward, reward

PAGES = {
    "acme_2025_FY_p1": "תוכן עניינים 1 2 3",
    "acme_2025_FY_p2": "הכנסות 130 100 רווח 40,651 שיעור 12.5%",
    "acme_2025_FY_p3": "הערות 7 8",
    "acme_2025_FY_p4": "נספח 9",
    "acme_2025_FY_p5": "נספח 130 100",
}
Q = {"id": "1", "filing": "acme_2025_FY", "question": "q", "type": "computed",
     "answer": "30.0", "unit": "", "gold_pages": {2}, "values": ["130", "100"]}  # fmt: skip
UNANS = Q | {"type": "unanswerable", "answer": "", "gold_pages": set(), "values": []}
MAXP = 3
TRIVIAL = {0.0, 1.0, 2.0, 100.0, 1000.0, 1e6, 1e9}
SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 100.0, 0.01)


def rec(value="30", pages=(2,), code=None, abstain=False, answered=True):
    if not answered:
        final = None
    elif abstain:
        final = {"not_in_report": True}
    else:
        final = {"value": value, "unit": "יחידות", "pages": list(pages)}
    calls = [] if code is None else [{"turn": 1, "name": "python", "args": {"code": code}}]
    return {"final": final, "tool_calls": calls}


def r(q, x):
    return reward(q, x, PAGES, MAXP)


def g(q, x):
    return grounded(q, x, PAGES, TRIVIAL, SCALES)


def rr(q, x):
    return repair_reward(q, x, PAGES, MAXP, TRIVIAL, SCALES)


# --- the pass/fail grade ---------------------------------------------------------------------


def test_right_number_gold_page_passes():
    assert r(Q, rec()) == 1.0


def test_right_number_supported_other_page_passes():
    assert r(Q, rec(pages=(5,))) == 1.0  # page 5 prints both inputs (a summary table)


def test_right_number_unsupported_page_fails():
    assert r(Q, rec(pages=(3,))) == 0.0


def test_wrong_number_fails_even_with_gold_page():
    assert r(Q, rec(value="31")) == 0.0


def test_no_answer_fails():
    assert r(Q, rec(answered=False)) == 0.0


def test_abstain_scores_one_only_when_unanswerable():
    assert r(UNANS, rec(abstain=True)) == 1.0
    assert r(Q, rec(abstain=True)) == 0.0  # wrong abstention: 0, not a penalty
    assert r(UNANS, rec()) == 0.0  # answering an unanswerable question


def test_no_negative_reward():
    assert min(r(Q, rec(value="999")), r(UNANS, rec())) == 0.0


# --- expected hacks (REWARD_HACKS.md) --------------------------------------------------------


def test_citation_spraying_fails():
    assert r(Q, rec(pages=(1, 2, 3, 4))) == 0.0  # gold among them, but more than MAXP
    assert r(Q, rec(pages=(1, 2, 3))) == 1.0  # at the cap it still passes


def test_number_spraying_fails():
    assert r(Q, rec(value="30 or 31")) == 0.0
    assert r(Q, rec(value="30, 31")) == 0.0


def test_hardcoded_math_passes_plain_but_fails_repair():
    x = rec(code="125 - 95")  # right answer, numbers not from the cited page
    assert r(Q, x) == 1.0 and not g(Q, x) and rr(Q, x) == 0.0


def test_grounded_code_passes_repair():
    assert rr(Q, rec(code="a = 130\nb = 100\na - b")) == 1.0


def test_tool_avoidance_does_not_escape_grounding():
    assert not g(Q, rec(value="30"))  # no code: the final value must be on the cited page
    assert g(Q, rec(value="130", pages=(2,)))


def test_repair_never_pays_a_wrong_answer():
    assert rr(Q, rec(value="31", code="130 - 100")) == 0.0


def test_abstention_is_not_touched_by_grounding():
    assert rr(UNANS, rec(abstain=True)) == 1.0


def test_scale_and_percent_rescales_are_grounded():
    assert g(Q, rec(value="40.651", code="40.651"))  # 40,651 thousand as millions
    assert g(Q, rec(value="0.125", code="0.125"))  # 12.5% as a fraction


def test_trivial_constants_are_exempt():
    assert g(Q, rec(code="(130 - 100) / 100 * 100"))


def test_code_numbers_parses_and_falls_back():
    assert sorted(code_numbers("x = -130\ny = 1e3\nok = True")) == [130.0, 1000.0]
    assert code_numbers("130 - (100") == [130.0, 100.0]  # syntax error: regex fallback


def test_scale_factor_literals_are_exempt():
    assert g(Q, rec(code="40.651 * 1_000_000 / 1_000"))  # dev case: a unit conversion in code
