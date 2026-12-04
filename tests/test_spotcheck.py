from slim.eval.spotcheck import _jl, append_answer, draw, fold, highlight, resume_index


def _qs():
    secs = {"bank": 10, "insurer": 10, "asset": 10}
    return [{"id": f"{s}_{i:02d}", "sector": s} for s, n in secs.items() for i in range(n)]


def test_draw_is_seeded_stratified_and_flagged_first():
    a = draw(_qs(), {"asset_09"})
    assert a == draw(_qs(), {"asset_09"})  # same seed, same draw
    ids = [it["id"] for it in a]
    assert ids[0] == "asset_09"
    plain = [it["id"] for it in draw(_qs(), set())]
    assert len(plain) == 20 and len(set(plain)) == 20
    assert sum(i.startswith("bank") for i in plain) == 7
    assert sum(i.startswith("insurer") for i in plain) == 7
    assert sum(i.startswith("asset") for i in plain) == 6
    # a flagged question outside the draw is added, not swapped in
    expected = 20 if "asset_09" in plain else 21
    assert len(ids) == expected


def test_save_and_resume(tmp_path):
    path = tmp_path / "answers.jsonl"
    items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert resume_index(items, _jl(path)) == 0
    append_answer(path, {"id": "a", "action": "right"})
    append_answer(path, {"id": "b", "action": "missing_page", "page_id": "x_p3"})
    # a missing page alone is not a verdict: resume stays on b
    assert resume_index(items, _jl(path)) == 1
    append_answer(path, {"id": "b", "action": "wrong", "note": "wrong period"})
    append_answer(path, {"id": "b", "action": "fix_accept"})
    rows = _jl(path)
    assert all("ts" in r for r in rows) and len(rows) == 4
    assert resume_index(items, rows) == 2
    st = fold(rows)
    assert st["b"] == {"verdict": "wrong", "note": "wrong period", "fix": "accept",
                       "missing": ["x_p3"]}  # fmt: skip
    append_answer(path, {"id": "c", "action": "right"})
    assert resume_index(items, _jl(path)) == 2  # all done: stay on the last


def test_unknown_action_is_refused(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        append_answer(tmp_path / "a.jsonl", {"id": "a", "action": "delete"})
    assert not (tmp_path / "a.jsonl").exists()


def test_highlight_tolerates_split_digits():
    out = highlight("fee 0.4 8 % and 15362.5 and 115,362.5", ["0.48", "15,362.5"])
    assert "<mark>0.4 8</mark>" in out
    assert "<mark>15362.5</mark>" in out
    assert "1<mark>" not in out  # no match inside a longer number
