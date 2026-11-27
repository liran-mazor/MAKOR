"""The sealed-run metric rules (D77), fixed before the sealed look."""

import numpy as np
import pytest

from slim.eval import sealed_run as s


def q(gold, values=(), statement=None, filing="a_2026_Q3", qid="q"):
    return {"id": qid, "filing": filing, "gold": gold, "values": list(values),
            "statement": statement or [False] * len(gold)}  # fmt: skip


NUMS = {"p1": {"1234", "5"}, "p2": {"12.5"}, "p3": set(), "p4": {"7"}}


def test_recall_ndcg_mrr_all_on_a_two_page_question():
    m = s.per_question(["p3", "p1", "p4", "p2"], q([["p1"], ["p2"]]), NUMS)
    assert m["r@10"] == 2 and m["n_slots"] == 2 and m["all@10"] == 1
    ideal = 1 + 1 / np.log2(3)
    assert m["ndcg@10"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / ideal)
    assert m["mrr@10"] == pytest.approx(1 / 2)


def test_alternative_pages_meet_one_slot_once():
    m = s.per_question(["p4", "p1"], q([["p1", "p4"]]), NUMS)
    assert m["r@10"] == 1 and m["mrr@10"] == 1 and m["ndcg@10"] == pytest.approx(1)


def test_beyond_ten_counts_for_r20_only():
    ranked = [f"x{i}" for i in range(12)] + ["p1"]
    m = s.per_question(ranked, q([["p1"]]), NUMS | {f"x{i}": set() for i in range(12)})
    assert (m["r@10"], m["r@20"], m["mrr@10"], m["all@10"]) == (0, 1, 0, 0)


def test_value_found_on_a_top10_page_ignores_formatting():
    assert s._norm("(1,234)") == "1234" and s._norm("12.50%") == "12.5" and s._norm("-5") == "5"
    assert s.page_numbers("סך 1,234 אלפי ₪ ו-12.5%") == {"1234", "12.5"}
    m = s.per_question(["p3", "p1"], q([["p2"]], values=["1,234", "12.5%"]), NUMS)
    assert (m["value@10"], m["n_values"]) == (1, 2)


def test_statement_split_adds_up():
    m = s.per_question(["p1"], q([["p1"], ["p2"]], statement=[True, False]), NUMS)
    assert (m["stmt_hit"], m["stmt_n"], m["other_hit"], m["other_n"]) == (1, 1, 0, 1)


def test_rrf_matches_c60():
    out = s.rrf([["a", 9], ["b", 8]], [["b", 0.9], ["c", 0.1]])
    assert [p for p, _ in out] == ["b", "a", "c"]
    assert out[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bootstrap_is_seeded_and_clusters_by_report(monkeypatch):
    monkeypatch.setattr(s, "B", 200)
    qs = [q([["p1"]], filing=f, qid=f"{f}{i}") for f in ("a", "b", "c") for i in range(4)]
    W = s.resamples(qs, True)
    assert W.shape == (200, 12) and np.allclose(W.sum(1), 12)
    assert np.array_equal(W, s.resamples(qs, True))
    assert np.allclose(s.point(qs), 1)


def test_replayed_queries_split_one_question_weight():
    qs = [q([["p1"]], qid="x#1") | {"orig": "x"}, q([["p1"]], qid="x#2") | {"orig": "x"},
          q([["p1"]], qid="y#3") | {"orig": "y"}]  # fmt: skip
    assert np.allclose(s.point(qs), [0.5, 0.5, 1])


def test_arms_rebuild_hybrid_and_reranked_lists(tmp_path):
    qs = [q([["p2"]], qid="q1")]
    s._dump(tmp_path / "first.json.gz", {"bm25": {"q1": [["p1", 3], ["p2", 2]]},
                                        "ft-b": {"q1": [["p2", 0.9], ["p3", 0.5]]}})  # fmt: skip
    scores = {"06b-s0": {"q1": [["p1", 0.1], ["p2", 0.2], ["p3", 0.9]]},
              "zerank-2": {"q1": [["p1", 0.5]]}}  # fmt: skip
    s._dump(tmp_path / "rerank.json.gz", {"scores": scores})
    A = s.arms(tmp_path, qs)
    assert A["hyb:ft-b"]["q1"] == ["p2", "p1", "p3"]
    assert A["06b-s0@20:hyb:ft-b"]["q1"] == ["p3", "p2", "p1"]
    assert "zerank-2@20:hyb:ft-b" not in A  # it did not score every page of the list


def test_unit_free_gold_takes_any_scale_or_percent():
    from slim.eval.harness import ANY_UNIT, same_value

    assert same_value(40651.0, 'אלפי ש"ח', 40.651, ANY_UNIT)
    assert same_value(0.1234, "", 12.34, ANY_UNIT) and same_value(12.34, "%", 0.1234, ANY_UNIT)
    assert not same_value(41.5, "", 40.651, ANY_UNIT)
    assert not same_value(40651.0, "", 40.651, "")  # a stated gold unit keeps the old rule


def test_dev_split_loaders_unchanged():
    from slim.eval import harness as h

    assert h.dev_set() == h.dev_set(h.DEV) and h.cross_set() == h.cross_set(h.CROSS)


def test_holm_and_bh_adjust_as_textbook():
    from slim.eval.sealed_run import bh, holm

    ps = {"a": 0.01, "b": 0.04, "c": 0.03}
    assert holm(ps) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert bh(ps) == pytest.approx({"a": 0.03, "c": 0.04, "b": 0.04})


def test_e2e_per_question_counts_samples_and_citations():
    from slim.eval.e2e_report import per_question

    def rec(correct, answered, pages, seen):
        return {"gold_pages": [3, 7], "seen_pages": seen, "final": {"pages": pages},
                "grade": {"correct": correct, "answered": answered,
                          "cited_gold": 3 in pages}}  # fmt: skip

    rs = [rec(True, True, [3], [3]), rec(False, True, [3, 9], [9]), rec(False, False, [], [])]
    v = per_question(rs, cross=False)
    assert v["acc"] == pytest.approx(1 / 3) and v["any_k"] == 1 and v["all_k"] == 0
    assert v["shown"] == pytest.approx(1 / 3) and v["shown_right"] == pytest.approx(1 / 3)
    assert v["no_answer"] == pytest.approx(1 / 3)
    assert v["cite_prec"] == pytest.approx((1 + 0.5) / 2)  # samples with no citation skipped
    assert v["cite_rec"] == pytest.approx((0.5 + 0.5 + 0) / 3)
    un = per_question([{**rs[2], "gold_pages": []}], cross=False)
    assert un["unans"] == 1 and un["refuse"] == 0
