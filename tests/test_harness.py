"""Harness tests with a scripted model: answer checks, grading, turn counter, failure tags."""

import json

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
