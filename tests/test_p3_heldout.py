import numpy as np

from slim.eval import p3_heldout as ph


def test_batches_cover_every_item_within_the_token_budget():
    lengths = [5, 100, 40, 40, 7, 300, 1]
    bs = ph.batches(lengths, budget=120)
    assert sorted(i for b in bs for i in b) == list(range(len(lengths)))
    assert bs[0] == [5]  # longer than the budget: alone
    for b in bs[1:]:
        assert len(b) * max(lengths[i] for i in b) <= 120
    assert [lengths[b[0]] for b in bs] == sorted((lengths[b[0]] for b in bs), reverse=True)


def test_top_pages_sorts_by_score_and_keeps_page_order_on_ties():
    out = ph.top_pages(["p1", "p2", "p3", "p4"], [0.2, 0.9, 0.2, -1.0], 3)
    assert out == [["p2", 0.9], ["p1", 0.2], ["p3", 0.2]]


def _q(qid, filing, gold):
    return {"id": qid, "filing": filing, "positives": gold, "two_page": len(gold) > 1}


def test_score_arms_recall_and_paired_difference():
    qs = [_q("a", "f1", ["f1_p1", "f1_p2"]), _q("b", "f1", ["f1_p3"]), _q("c", "f2", ["f2_p1"])]
    filler = [f"x{i}" for i in range(20)]
    good = {"a": ["f1_p1", "f1_p2"], "b": ["f1_p3"], "c": ["f2_p1"]}
    bad = {"a": ["f1_p1", *filler, "f1_p2"], "b": filler, "c": ["f2_p1"]}  # 2 of 4 in the top 10
    r = ph.score_arms({"good": good, "bad": bad}, qs, [["good", "bad"], ["good", "absent"]])
    assert r["questions"] == 3 and r["slots"] == 4
    assert r["arms"]["good"]["r@10"] == 1.0 and r["arms"]["bad"]["r@10"] == 0.5
    assert list(r["compare"]) == ["good - bad"]  # a pair with a missing arm is skipped
    d = r["compare"]["good - bad"]["r@10"]
    assert np.isclose(d["d"], 0.5) and d["ci_question"][0] >= 0
    assert r["by_report_r@10"]["f2"] == {"good": 1.0, "bad": 1.0}
    assert r["per_question_r@10"]["a"] == {"good": 2.0, "bad": 1.0}
    assert r["two_page_r@10"] == {"good": 1.0, "bad": 0.5}


def test_an_any_row_scores_as_hit_at_10():
    q = {"id": "h", "filing": "f1", "positives": ["f1_p1", "f1_p2"], "any": True}
    filler = [f"x{i}" for i in range(20)]
    r = ph.score_arms({"one": {"h": ["f1_p2", *filler]}, "none": {"h": filler}}, [q], [])
    assert r["slots"] == 1  # one slot that either gold page fills
    assert r["arms"]["one"]["r@10"] == 1.0 and r["arms"]["none"]["r@10"] == 0.0


def test_writer_readout_leaves_the_own_set_out():
    def arms(**r10):
        return {"arms": {a: {"r@10": v} for a, v in r10.items()}, "compare": {}}

    sets = {
        "A": arms(a=0.9, b=0.5, c=0.6, h=0.3),
        "B": arms(a=0.4, b=0.95, c=0.7, h=0.2),
        "C": arms(a=0.5, b=0.6, h=0.4),
    }  # arm c did not rank its own set; h is the first stage
    sets["C"]["compare"]["b - a"] = {"r@10": {"d": 0.1}}
    sets["A"]["compare"]["b - a"] = {"r@10": {"d": -0.4}}
    arm = {"job": {"A": "a", "B": "b", "C": "c"}}
    out = ph.writer_readout(sets, arm, dict.fromkeys("ABC", "h"))["job"]
    loo, gain = out["leave_own_out_r@10"], out["leave_own_out_gain_r@10"]
    assert np.isclose(loo["A"], 0.45) and np.isclose(loo["B"], 0.55) and np.isclose(loo["C"], 0.65)
    assert np.isclose(gain["A"], 0.15) and np.isclose(gain["B"], 0.2) and np.isclose(gain["C"], 0.4)
    assert out["local_minus_haiku_r@10"] == {"B - A on C": {"d": 0.1}, "B - A on A": {"d": -0.4}}
