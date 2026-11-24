import json

from slim.eval import harness as h

PAGES = {"a_p1": "| 10 | רווח |", "b_p2": "| 30 | רווח |", "b_p5": "| 30 |", "c_p9": "x"}
Q = {"id": "X", "question": "למי הרווח הגבוה?", "filing": "a", "filings": ["a", "b"],
     "type": "max", "answer": "30", "unit": 'מיליוני ש"ח', "pick": "b", "ranking": ["b", "a"],
     "gold_alts": [{"a:1"}, {"b:2", "b:5"}], "gold_pages": {"a:1", "b:2"}}  # fmt: skip


def scripted(calls):
    it = iter(calls)

    def chat(msgs, tools):
        assert tools is h.TOOLS_MULTI and "- a\n- b" in msgs[0]["content"]
        name, args = next(it)
        call = {"name": name, "arguments": json.dumps(args)}
        return {"role": "assistant", "content": "", "tool_calls": [{"function": call}]}, {}

    return chat


def run(calls, q=Q):
    def search(f, query, k):
        return [(p, 1.0) for p in PAGES if p.startswith(f + "_")]

    return h.run_question(q, scripted(calls), search, PAGES, {p: "s" for p in PAGES})


def test_multi_report_tools_and_grade():
    ok = {"value": "30", "unit": 'מיליוני ש"ח', "report": "b",
          "pages": [{"report": "a", "page": 1}, {"report": "b", "page": 2}]}  # fmt: skip
    r = run([("search", {"report": "a", "query": "רווח"}),
             ("read_page", {"report": "b", "page": 2}),
             ("search", {"report": "z", "query": "x"}), ("answer", ok)])  # fmt: skip
    assert r["seen_pages"] == ["a:1"] and r["read_pages"] == ["b:2"] and r["tool_errors"] == 1
    assert r["grade"]["correct"] and r["grade"]["cited_gold"]
    wrong_co = ok | {"report": "a"}
    assert not run([("answer", wrong_co)])["grade"]["correct"]


def test_multi_answer_checks_and_ranking():
    bad = {"value": "30", "unit": "x", "pages": [{"report": "c", "page": 9}]}
    rank = {"ranking": ["b", "a"], "pages": ["a:1", "b:5"]}
    r = run([("answer", bad), ("answer", rank)], Q | {"type": "rank"})
    assert r["rejected_answers"] == 1  # report c is not one of this question's reports
    assert r["grade"]["correct"] and r["grade"]["cited_gold"]  # b:5 is an accepted alternative


def test_single_report_prompt_unchanged():
    q = {k: v for k, v in Q.items() if k not in ("filings",)}
    assert h.reports_of(q) == ["a"]
    assert len(h.cross_set()) == 15 and h.cross_set()[0]["pick"].startswith("mizrahi")


def test_which_company_from_ranking_when_report_missing():
    pages = [{"report": "a", "page": 1}, {"report": "b", "page": 2}]
    base = {"value": "30", "unit": 'מיליוני ש"ח', "pages": pages}
    assert h.grade_multi(Q, base | {"ranking": ["b", "a"]})["correct"]
    assert not h.grade_multi(Q, base | {"ranking": ["a", "b"]})["correct"]
    assert not h.grade_multi(Q, base)["correct"]
    assert not h.grade_multi(Q, base | {"report": "a", "ranking": ["b", "a"]})["correct"]
