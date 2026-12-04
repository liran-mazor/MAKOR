"""Rewrite writer plumbing (top-up, chunks, deadline) and the GEPA prompt search, CPU only."""

import random
import time

from slim.data import rewrite as rw
from slim.data import rewrite_gepa as g

B = {"ratio": 1.0, "min_tokens": 0, "max_tokens": 12000, "chars_per_token": 2.4,
     "call_tokens": 1200}  # fmt: skip
REPORTS = {"phoenix_2025_FY": "הפניקס 2025"}


def test_entity_groups_prefix_stable_and_share():
    tech = {"relations": {"triple_share": 0.3}}
    ents = ["א", "ב", "ג", "ד", "ה"]
    long = rw.entity_groups(ents, 10, tech, random.Random(3))
    for n in (1, 4, 7):
        assert rw.entity_groups(ents, n, tech, random.Random(3)) == long[:n]
    assert sum(len(x) == 3 for x in long) == 3


def test_text_jobs_counts_and_repeats_are_distinct():
    pages = {"phoenix_2025_FY_p3": "רווח 1,234"}
    plans = {"phoenix_2025_FY_p3": {"summary": "s", "entities": ["א", "ב"]}}
    tech = rw.load_cfg("entigraph")
    jobs = rw.text_jobs(tech, pages, REPORTS, B, plans, 0, counts={"phoenix_2025_FY_p3": 3})
    assert len(jobs) == 3 and len({j.key("m") for j in jobs}) == 3
    one = rw.text_jobs(tech, pages, REPORTS, B, plans, 0)
    assert [j.key("m") for j in one] == [j.key("m") for j in jobs[: len(one)]]


def test_topup_counts():
    pages = {"r_p1": "א" * 2400, "r_p2": "א" * 2400, "r_p3": "א" * 240}  # budgets 1000, 1000, 100
    done = {"r_p1": 1, "r_p2": 1, "r_p3": 1}
    kept = {"r_p1": 1000, "r_p2": 300, "r_p3": 0}
    out = {"r_p1": [1000], "r_p2": [400], "r_p3": [500]}
    got = rw.topup_counts(pages, B, done, kept, out, cap=2.0)
    assert got == {"r_p2": 2, "r_p3": 2}  # p2: 700 short at 400/call, capped at 2 x 1 call
    assert rw.topup_counts(pages, B, {}, {}, {}, cap=2.0) == {}  # nothing run: no top-up


def test_strip_think():
    assert rw.strip_think("<think>x</think>\nטקסט") == "טקסט"
    assert rw.strip_think("שריד</think> טקסט") == "טקסט"
    assert rw.strip_think("טקסט") == "טקסט"


class Echo(rw.Writer):
    sent: list[int] = []

    def send(self, jobs):
        Echo.sent.append(len(jobs))
        return {j.key(self.cfg["model"]): rw.Result(j.user, 1, 1, "stop", True) for j in jobs}


def test_writer_chunks_cache_and_deadline(tmp_path):
    jobs = [rw.Job(f"r_p{i}", "text", "s", f"u{i}", 10) for i in range(5)]
    w = Echo("echo", {"model": "m", "chunk": 2}, tmp_path)
    Echo.sent = []
    assert len(w.run(jobs)) == 5 and Echo.sent == [2, 2, 1]
    Echo.sent = []
    assert len(w.run(jobs)) == 5 and Echo.sent == []  # all cached
    w2 = Echo("echo2", {"model": "m", "chunk": 2}, tmp_path)
    w2.deadline = time.time() - 1
    assert w2.run(jobs) == {}  # past the deadline: nothing sent


def test_slice_ids_seeded_and_balanced():
    pages = {f"{r}_p{i}": "x" for r in ("a", "b", "c") for i in range(20)}
    s = g.slice_ids(pages, 10, 0)
    assert s == g.slice_ids(pages, 10, 0) and len(s) == 10 == len(set(s))
    counts = sorted(sum(p.startswith(r + "_") for p in s) for r in "abc")
    assert counts == [3, 3, 4]
    assert g.slice_ids(pages, 10, 1) != s


def test_scores():
    pages = {"r_p1": "הכנסות 1,234 ו-5,678 ו-91,011"}
    recs = [
        {"page_id": "r_p1", "text": "הכנסות 1,234", "bad_numbers": [], "kept": True,
         "tokens_out": 6},
        {"page_id": "r_p1", "text": "הכנסות 1,235 ו-5,678", "bad_numbers": ["1,235"],
         "kept": False, "tokens_out": 8},
    ]  # fmt: skip
    steps = [{"page_id": "r_p1", "plan": {"entities": []}, "result": {"ok": True}}]
    s = g.scores(recs, steps, pages, B)
    assert s["pass_rate"] == 0.5 and s["drop_rate"] == 0.5
    assert abs(s["number_match"] - 2 / 3) < 1e-9
    assert abs(s["coverage"] - 1 / 3) < 1e-9  # only kept rewrites count
    assert s["kept_tokens"] == 6 and s["plan_ok"] == 1.0
    assert g.scores([], [], pages, B)["drop_rate"] == 1.0


def _s(p, m, c):
    return {"pass_rate": p, "drop_rate": 1 - p, "number_match": m, "coverage": c}


def test_pareto_and_best():
    c = {"a": _s(0.9, 0.99, 0.5), "b": _s(0.85, 0.98, 0.7), "c": _s(0.8, 0.97, 0.4)}
    assert g.pareto(c) == ["a", "b"]  # c is beaten by a on all three
    assert g.best(c) == "b"  # both pass the gate; b carries more facts
    low = {"a": _s(0.5, 0.9, 0.9), "b": _s(0.7, 0.92, 0.1)}
    assert g.best(low) == "b"  # nobody passes: highest pass rate
    assert g.qualifies(_s(0.8, 0.95, 0)) and not g.qualifies(_s(0.79, 0.99, 0))


def test_failures_show_context_and_page_lines():
    pages = {"r_p1": "שורה א | 1,234\nשורה ב | 99"}
    recs = [{"page_id": "r_p1", "text": "ההכנסות היו 1,235 אלפי ש\"ח", "bad_numbers": ["1,235"],
             "kept": False}]  # fmt: skip
    f = g.failures(recs, pages)
    assert f[0]["bad"] == "1,235" and "1,235" in f[0]["in_rewrite"]
    assert f[0]["on_page"] == []  # digits 1235 are not on the page
    recs[0]["bad_numbers"] = ["1,234 מיליון"]
    recs[0]["text"] = "ההכנסות היו 1,234 מיליון"
    assert g.failures(recs, pages)[0]["on_page"] == ["שורה א | 1,234"]
