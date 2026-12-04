"""Harness tests with a scripted model: answer checks, grading, turn counter, failure tags."""

import importlib
import json

from slim.eval import harness as h
from slim.eval.harness import check_answer, grade, number, run_question

PAGES = {f"acme_2025_FY_p{i}": f"page {i} text" for i in (1, 2, 3)}
PAGES["acme_2025_FY_p2"] = "רווח נקי 48,757"
SNIP = dict(PAGES)
Q = {"id": "1", "filing": "acme_2025_FY", "question": "q", "type": "computed",
     "answer": "4.29", "gold_pages": {2}}  # fmt: skip
UNANS = Q | {"type": "unanswerable", "answer": "not in the report", "gold_pages": set()}


def call(name, **args):
    return {
        "id": name,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def scripted(*turns):
    it = iter(turns)

    def chat(msgs, tools):
        t = next(it, None)
        msg = {"role": "assistant", "content": ""}
        if t:
            msg["tool_calls"] = t
        return msg, {"prompt_tokens": 10, "completion_tokens": 2}

    return chat


def search(filing, query, k):
    return [("acme_2025_FY_p2", 1.0), ("acme_2025_FY_p1", 0.5)][:k]


def go(q, *turns, max_turns=6):
    return run_question(q, scripted(*turns), search, PAGES, SNIP, max_turns)


def test_number_parses_printed_forms():
    assert number("1,234") == 1234 and number("(12.5)") == -12.5 and number("4.29%") == 4.29
    assert number("about 4") is None


def test_check_answer_rejects_bad_form():
    pages = {1, 2, 3}
    assert check_answer({"value": "4.29", "unit": "%", "pages": [2]}, pages) is None
    assert check_answer({"not_in_report": True}, pages) is None
    assert "one number" in check_answer({"value": "four", "unit": "%", "pages": [2]}, pages)
    assert "unit" in check_answer({"value": "4.29", "pages": [2]}, pages)
    assert "cite" in check_answer({"value": "4.29", "unit": "%"}, pages)
    assert "not in this report" in check_answer({"value": "1", "unit": "%", "pages": [9]}, pages)


def test_grade_tolerance_and_unanswerable():
    ok = {"value": "4.2862", "unit": "%", "pages": [2]}
    assert grade(Q, ok)["correct"] and grade(Q, ok)["cited_gold"]
    assert not grade(Q, ok | {"value": "4.4"})["correct"]
    assert grade(UNANS, {"not_in_report": True})["correct"]
    assert grade(UNANS, ok)["hallucination"]
    assert not grade(Q, None)["answered"]


def test_citation_supported_by_another_page():
    pages = PAGES | {"acme_2025_FY_p3": "סיכום: רווח נקי (48,757)"}
    q = Q | {"values": ["48,757"]}
    other = {"value": "4.29", "unit": "%", "pages": [3]}
    g = grade(q, other, pages)
    assert g["correct"] and not g["cited_gold"] and g["cited_ok"]
    assert not grade(q, other | {"pages": [1]}, pages)["cited_ok"]
    assert not grade(Q, other, pages)["cited_ok"]  # no input values: gold pages only


def test_full_correct_run():
    r = go(
        Q,
        [call("search", query="רווח")],
        [call("read_page", page=2)],
        [call("python", code="print(round(48757 / 11365 * 1, 2))")],
        [call("answer", value="4.29", unit="%", pages=[2])],
    )
    assert r["grade"]["correct"] and r["grade"]["cited_gold"] and r["tags"] == []
    assert r["turns"] == 4 and r["read_pages"] == [2] and r["tokens_in"] == 40
    tool_msgs = [m for m in r["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].endswith("[turns left: 5]")
    assert "48,757" in tool_msgs[1]["content"]


def test_rejected_answer_then_fixed():
    r = go(
        Q,
        [call("answer", value="4.29", unit="%")],
        [call("answer", value="4.29", unit="%", pages=[2])],
    )
    assert r["grade"]["correct"] and r["rejected_answers"] == 1
    assert r["tags"] == []  # correct in the end, so no failure tag


def test_turn_budget_runs_out():
    r = go(Q, *[[call("search", query="x")]] * 10, max_turns=3)
    assert r["turns"] == 3 and not r["grade"]["answered"]
    assert "process:turn_budget" in r["tags"]


def test_text_reply_costs_a_turn():
    r = go(Q, None, [call("answer", not_in_report=True)], max_turns=3)
    assert r["turns"] == 2 and "content:wrong_abstain" in r["tags"]


def test_failure_tags_split_finding_from_reading():
    never_found = run_question(Q, scripted([call("answer", value="1", unit="%", pages=[1])]),
                               lambda f, q, k: [("acme_2025_FY_p1", 1.0)], PAGES, SNIP)  # fmt: skip
    assert "content:gold_not_found" in never_found["tags"]
    not_read = go(Q, [call("search", query="x")], [call("answer", value="1", unit="%", pages=[1])])
    assert "content:gold_not_read" in not_read["tags"]
    misread = go(Q, [call("search", query="x")], [call("read_page", page=2)],
                 [call("answer", value="1", unit="%", pages=[2])])  # fmt: skip
    assert "content:wrong_value" in misread["tags"]


def test_hallucination_on_unanswerable():
    r = go(UNANS, [call("answer", value="5", unit="%", pages=[1])])
    assert r["tags"] == ["content:hallucination"]


def test_bad_tool_calls_are_errors_not_crashes():
    bad = {"id": "x", "type": "function", "function": {"name": "read_page", "arguments": "{oops"}}
    r = go(Q, [bad], [call("read_page", page=99)], [call("rm", path="/")],
           [call("answer", not_in_report=True)])  # fmt: skip
    assert r["tool_errors"] == 3 and r["grade"]["answered"]


def test_tolerant_answer_forms():
    from slim.eval.harness import as_pages, flag

    assert flag("true") and flag(True) and not flag("false") and not flag(None)
    assert check_answer({"not_in_report": "true"}, {1}) is None
    assert as_pages(["55", 3]) == [55, 3] and as_pages(["p5"]) is None
    assert check_answer({"value": "4.29", "unit": "%", "pages": ["2"]}, {1, 2, 3}) is None
    assert grade(UNANS, {"not_in_report": "true"})["correct"]


def test_python_echoes_last_expression():
    from slim.eval.harness import echo_last
    from slim.sandbox import run

    assert run(echo_last("x = 3\nx * 2"))["stdout"].strip() == "6"
    assert run(echo_last("print(1)"))["stdout"].strip() == "1"
    assert echo_last("x = 1") == "x = 1"


def test_counter_is_plain():
    from slim.eval.harness import counter

    assert counter(1) == "[turns left: 1]"


def test_same_amount_at_another_scale():
    q = Q | {"answer": "40651", "unit": 'אלפי ש"ח'}
    assert grade(q, {"value": "40.651", "unit": 'מיליון ש"ח', "pages": [2]})["correct"]
    assert grade(q, {"value": "40651", "unit": 'אלפי ש"ח', "pages": [2]})["correct"]
    assert not grade(q, {"value": "40.651", "unit": 'אלפי ש"ח', "pages": [2]})["correct"]
    assert not grade(Q, {"value": "0.0429", "unit": "יחס", "pages": [2]})["correct"]


def test_percent_and_ratio_are_the_same_value():
    q = Q | {"answer": "2.31", "unit": "יחס"}
    assert grade(q, {"value": "230.77", "unit": "%", "pages": [2]})["correct"]
    assert grade(q, {"value": "2.31", "unit": "%", "pages": [2]})["correct"]  # as before
    assert not grade(q, {"value": "23.1", "unit": "%", "pages": [2]})["correct"]
    pct = Q | {"unit": "%"}
    assert grade(pct, {"value": "0.0429", "unit": "יחס", "pages": [2]})["correct"]
    assert grade(pct, {"value": "4.29", "unit": "%", "pages": [2]})["correct"]


def test_empty_search_is_a_tool_error_not_a_search():  # D75: the Gemini API rejects ""
    def boom(filing, query, k):
        raise AssertionError("search called with an empty query")

    turns = scripted([call("search", query="  ")], [call("answer", not_in_report=True)])
    r = run_question(Q, turns, boom, PAGES, SNIP, 6)
    assert r["tool_errors"] == 1 and r["seen_pages"] == [] and r["grade"]["answered"]


def test_mismatched_passes_on_abstain_or_matching_pair():  # D81
    q = {"type": "mismatched", "answer": "42.0", "alt_answer": "8.97", "unit": "%",
         "gold_pages": {13}}  # fmt: skip
    ans = lambda v: {"value": v, "unit": "%", "pages": [13]}  # noqa: E731
    assert grade(q, {"not_in_report": True}) | {} == grade(q, {"not_in_report": "true"})
    assert grade(q, {"not_in_report": True})["mismatch"] == "abstained"
    assert grade(q, ans("8.97"))["correct"] and grade(q, ans("8.97"))["mismatch"] == "alt"
    lit = grade(q, ans("42.0"))
    assert not lit["correct"] and lit["mismatch"] == "literal" and lit["hallucination"]
    assert grade(q, ans("17"))["mismatch"] == "other"
    assert grade(q | {"alt_answer": ""}, ans("8.97"))["mismatch"] == "other"
    assert not grade(q, None)["answered"]
    two = q | {"alt_answer": "8.97|9.5"}  # two defensible matching pairs, both pass
    assert grade(two, ans("9.5"))["mismatch"] == "alt" and grade(two, ans("8.97"))["correct"]


# --- grep-only search arm (docs/notes/grep_arm_plan.md) ---

F = "acme_2025_FY"


def pages(*texts):
    return [(f"{F}_p{i}", h.grep_norm(t)) for i, t in enumerate(texts, 1)]


def ids(hits):
    return [h.page_no(p) for p, _ in hits]


def test_ranked_by_matched_keyword_count():
    ps = pages("רווח נקי", "הכנסות", "רווח נקי והכנסות", "רווח")
    hits = h.grep_search(ps, "רווח נקי הכנסות")
    assert ids(hits) == [3, 1, 2, 4] and [s for _, s in hits] == [3.0, 2.0, 1.0, 1.0]


def test_ties_by_page_order_not_input_order():
    ps = list(reversed(pages("x רווח", "y רווח", "z רווח")))
    assert ids(h.grep_search(ps, "רווח")) == [1, 2, 3]


def test_repeated_keyword_counts_once_and_top_k():
    ps = pages(*["רווח רווח רווח"] + ["רווח נקי"] * 30)
    hits = h.grep_search(ps, "רווח רווח נקי")
    assert len(hits) == h.GREP_K == 20 and ids(hits)[:2] == [2, 3] and hits[-1][1] == 2.0


def test_normalization():
    ps = pages('סה״כ 1,234 אלפי ש"ח', "שָׁלוֹם", "Net Profit")
    assert ids(h.grep_search(ps, 'סה"כ')) == [1]  # gershayim == ascii quote
    assert ids(h.grep_search(ps, "1234")) == [1]  # thousands comma dropped
    assert ids(h.grep_search(ps, "שלום")) == [2]  # niqqud dropped
    assert ids(h.grep_search(ps, "net PROFIT")) == [3]  # case
    assert h.grep_keywords('  "רווח", (נקי)  ו ') == ["רווח", "נקי"]  # edges, 1-char dropped


def test_regex_is_plain_text():
    ps = pages("abc", "a.c")
    assert ids(h.grep_search(ps, "a.c")) == [2]
    assert h.grep_search(ps, "a.*") == []  # no regex: ".*" is matched literally


def test_empty_result_is_a_tool_error():
    def grep(filing, query, k):
        return h.grep_search(pages("page one", "page two"), query, k)[:k]

    turns = scripted([call("search", query="דיבידנד")], [call("answer", not_in_report=True)])
    r = h.run_question(Q, turns, grep, {f"{F}_p1": "x"}, {}, 6)
    assert r["tool_errors"] == 1 and r["seen_pages"] == []
    assert "error: no page matches" in r["messages"][3]["content"]


def test_grep_prompt_changes_only_the_search_description():
    before = (h.SYSTEM, h.SYSTEM_MULTI, json_tools())
    try:
        h.use_grep_tool()
        assert "plain text match" in h.SYSTEM and "plain text match" in h.SYSTEM_MULTI
        assert h.SYSTEM.replace(h._GREP_WHAT.format("this report"), "") == before[0].replace(
            "the pages of this report most related to the query", ""
        )
        after = json_tools()
        assert after[1:] == before[2][1:] and after[0] != before[2][0]
    finally:
        importlib.reload(h)


def json_tools():
    return [t["function"]["description"] for t in h.TOOLS]
