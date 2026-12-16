"""Page-first rerank test (slim.eval.pagefirst): the prefix check's numbers and rules, and the
question-paired bootstrap of the serving report."""

import pytest

from slim.eval import pagefirst as pf


def _row(cached, hit, cold, t=(0.2, 2.0), cold2=None):
    r = {
        "unit": 64, "lag": 0, "first": "prefix", "prefix": [1434, 700], "tokens": [1465, 730],
        "hit": {"t": t[0], "logit": list(hit), "cached": list(cached)},
        "cold": {"t": t[1], "logit": list(cold), "cached": [0, 0]},
        "warm_cached": [0, 0], "t_warm": 1.9,
    }  # fmt: skip
    return r | ({"cold2": {"logit": list(cold2)}} if cold2 else {})


def test_check_stats_passes_a_clean_run():
    s = pf.check_stats([_row((1408, 640), (2.0, -3.0), (2.01, -3.02)) for _ in range(5)])
    assert s["pairs"] == 10 and s["hit_share"] == 1.0 and s["any_hit_share"] == 1.0
    assert s["cached_token_share"] == pytest.approx((1408 + 640) / (1465 + 730))
    assert s["speed"] == pytest.approx(0.1) and s["d_logit"]["max"] == pytest.approx(0.02)
    assert s["d_logit"]["bounds"] == [pf.CHECK["d_med"], pf.CHECK["d_big"]]
    assert s["passes"] == {"hit": True, "scores": True, "speed": True}


def test_check_stats_fails_a_miss_a_wrong_score_a_nan_and_a_slow_hit():
    miss = pf.check_stats([_row((1152, 640), (2.0, -3.0), (2.0, -3.0))])  # a block short of 1408
    assert miss["hit_share"] == 0.5 and miss["any_hit_share"] == 1.0
    assert miss["passes"] == {"hit": False, "scores": True, "speed": True}
    wrong = pf.check_stats([_row((1408, 640), (0.5, -3.0), (2.0, -3.0))])
    assert wrong["d_logit"]["max"] == 1.5 and not wrong["passes"]["scores"]
    nan = pf.check_stats([_row((1408, 640), (float("nan"), -3.0), (2.0, -3.0))])
    assert not nan["finite"] and not nan["passes"]["scores"]
    slow = pf.check_stats([_row((1408, 640), (2.0, -3.0), (2.0, -3.0), t=(1.5, 2.0))])
    assert slow["passes"] == {"hit": True, "scores": True, "speed": False}


def test_check_stats_compares_only_pairs_with_both_logits():
    """yes or no outside the returned logprobs is no logit (None), not a wrong score."""
    one = pf.check_stats([_row((1408, 640), (2.0, None), (2.0, -3.0)) for _ in range(20)])
    assert one["logit_pairs_share"] == 0.5 and one["finite"]
    assert not one["passes"]["scores"]  # under 90% comparable: too little to call it
    none = pf.check_stats([_row((1408, 640), (None, None), (2.0, -3.0))])
    assert not none["finite"] and not none["passes"]["scores"]


def test_check_stats_bounds_rise_to_twice_the_cold_noise():
    rows = [_row((1408, 640), (3.2, -3.0), (2.0, -3.0), cold2=(2.7, -3.0)) for _ in range(4)]
    s = pf.check_stats(rows)  # two cold passes differ by 0.7 on half the pairs, a hit by 1.2
    assert s["d_logit_cold_vs_cold"]["pairs"] == 8
    assert s["d_logit"]["bounds"][1] == pytest.approx(2 * s["d_logit_cold_vs_cold"]["p99"])
    assert s["passes"]["scores"]


def test_parity_band_is_pass_fail_or_inconclusive():
    d = {"r@5": (0.0, (-0.005, 0.005)), "r@10": (-0.005, (-0.021, 0.0))}
    assert pf.band(d, (5,)) == "pass" and pf.band(d, (5, 10)) == "inconclusive"
    assert pf.band({"r@5": (-0.03, (-0.05, -0.011))}, (5,)) == "fail"


def test_paired_keeps_a_questions_calls_together_and_pairs_the_draws():
    a = {"q1": [1.0, 1.0], "q2": [3.0], "q3": [5.0, 5.0, 5.0], "only_a": [99.0]}
    b = {k: [x - 0.5 for x in v] for k, v in a.items() if k != "only_a"} | {"only_b": [0.0]}
    d, (lo, hi) = pf.paired(a, b, 50, n=200)  # every shared call is 0.5 s faster in b
    assert d == lo == hi == -0.5
    same, (lo, hi) = pf.paired(a, a, 95, n=200)
    assert same == lo == hi == 0.0


def test_by_question_drops_the_warmup_window():
    log = {
        "questions": [
            {"rid": "early", "first_seq": 0, "t0": 0.0, "t1": 9.0},
            {"rid": "q", "first_seq": 60, "t0": 10.0, "t1": 30.0},
        ],
        "requests": [
            {"seq": 3, "job": "search", "t0": 0.0, "t1": 2.0, "rid": "early"},
            {"seq": 61, "job": "search", "t0": 11.0, "t1": 12.5, "rid": "q"},
            {"seq": 70, "job": "search", "t0": 20.0, "t1": 21.0, "rid": "q"},
            {"seq": 71, "job": "agent", "t0": 21.0, "t1": 22.0},
        ],
    }
    calls, e2e = pf.by_question(log, 50)
    assert calls == {"q": [1.5, 1.0]} and e2e == {"q": [20.0]}


def test_arms_are_the_same_recipe_but_for_seed_and_prompt_order():
    import yaml

    cfgs = {a: yaml.safe_load(open(c, encoding="utf-8")) for a, (c, _) in pf.ARMS.items()}
    assert all(cfgs[a]["name"] == a for a in pf.ARMS) and pf.BASE in pf.ARMS
    base = cfgs[pf.BASE]
    diff = {a: {k for k in set(c) | set(base) if c.get(k) != base.get(k)} - {"name"}
            for a, c in cfgs.items()}  # fmt: skip
    assert diff == {"rerank-4b": set(), "rerank-4b-s1": {"seed"},
                    "rerank-4b-pagefirst": {"page_first"}}  # fmt: skip
    assert pf.GATE[0] in pf.ARMS and pf.GATE[1:] == ((5, 10), -0.02)
