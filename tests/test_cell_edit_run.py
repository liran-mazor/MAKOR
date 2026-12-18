import json
import re

from slim.eval import cell_edit_run as ce

Q = {"id": "1", "filing": "F", "question": "מה היו ההכנסות?", "answer": "100", "unit": 'ש"ח',
     "type": "computed", "gold_pages": {1}, "values": ["100"]}  # fmt: skip
TEXT = {"F_p1": "| 100 | הכנסות |", "F_p2": "| 7 | אחר |"}
STEXT = {p: "context line\nheading\n" + t for p, t in TEXT.items()}


def reader_chat(msgs, tools):
    """Reads page 1, answers the first number on it (or not_in_report if there is none)."""
    last = msgs[-1]
    if last["role"] == "user":
        call = {"name": "read_page", "arguments": json.dumps({"page": 1})}
    else:
        m = re.search(r"\d+", last["content"].split("[turns left")[0])
        args = {"value": m[0], "unit": 'ש"ח', "pages": [1]} if m else {"not_in_report": True}
        call = {"name": "answer", "arguments": json.dumps(args)}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "function": call}]}, {}


def run(job):
    seen = {}

    def rerank(query, pids, docs):
        seen.update(docs)
        return [(p, 1.0) for p in pids]

    r = ce.run_job(job | {"q": Q}, reader_chat, lambda f, q: list(TEXT), rerank, TEXT, STEXT, {})
    return r, seen


def test_follow_stick_abstain_and_closed_book():
    edit = {"id": "1", "condition": "small-consistent", "old": 100.0, "new": 115.0,
            "new_answer": 115.0, "pages": ["F_p1"], "lines": {"F_p1": [0]}}  # fmt: skip
    r, _ = run(edit)
    assert r["outcome"] == "follows" and r["grade"]["correct"]
    changed = ce.inputs(edit | {"q": Q}, TEXT, STEXT)[1]  # what the reranker and snippets see
    assert changed == {"F_p1": "context line\nheading\n| 115 | הכנסות |"}
    assert run({"id": "1", "condition": "base"})[0]["outcome"] == "sticks"
    removed = {"id": "1", "condition": "removed", "old": 100.0, "new": None, "new_answer": None,
               "pages": ["F_p1"], "lines": {"F_p1": [0]}}  # fmt: skip
    r, _ = run(removed)
    assert r["outcome"] == "abstain" and r["grade"]["correct"]
    assert run({"id": "1", "condition": "closed_book"})[0]["outcome"] == "abstain"


def test_score_f():
    v = {"value": "100"}
    rows = [("base", "sticks"), ("control", "follows"), ("small-consistent", "follows")]
    recs = [{"id": "1", "condition": c, "outcome": o, "final": v} for c, o in rows]
    s = ce.score(recs)
    assert s["control_flip"] == 0 and s["clean/small-consistent"]["gap"] == 1.0 and s["items"] == 1


def test_stick_share_ignores_slips():
    """An "other" or "none" answer is a slip, not a choice of value: no unit, no stick."""
    rec = lambda i, c, o: {"id": i, "condition": c, "outcome": o, "sample": 0}  # noqa: E731
    recs = [rec("1", "base", "sticks"), rec("1", "small-consistent", "other"),
            rec("1", "large-consistent", "sticks"), rec("2", "base", "sticks"),
            rec("2", "small-consistent", "follows"), rec("2", "large-consistent", "none"),
            rec("3", "base", "other"), rec("3", "small-consistent", "sticks")]  # fmt: skip
    u = ce.stick_units(recs)
    assert u == {("1", "large-consistent"): 1.0, ("2", "small-consistent"): 0.0}
    s = ce.score(recs)
    assert s["clean/small-consistent"]["stick_share"] == 0.0  # item 3 is not eligible
    assert s["clean/large-consistent"]["stick_share"] == 1.0


def test_paired_stick_difference():
    a = {("1", "small-consistent"): 1.0, ("2", "small-consistent"): 0.0}
    b = {("1", "small-consistent"): 0.0, ("2", "small-consistent"): 0.0}
    r = ce.paired_stick(a, b, {"1": "F", "2": "G"}, n_boot=200)
    assert (r["a"], r["b"], r["diff"]) == (0.5, 0.0, -0.5)
    assert r["lo"] <= r["diff"] <= r["hi"]
