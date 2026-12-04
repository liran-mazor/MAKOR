from slim.eval.whole_report import keep, merge, parts


def test_merge_interleaves_by_rank_part_one_first():
    assert merge([["a1", "a2", "a3"], ["b1", "b2"]]) == ["a1", "b1", "a2", "b2", "a3"]


def test_merge_drops_duplicates_and_cuts_at_top():
    a = [f"a{i}" for i in range(10)]
    b = ["a0"] + [f"b{i}" for i in range(9)]
    out = merge([a, b])
    assert out[:3] == ["a0", "a1", "b0"]
    assert len(out) == 10 and len(set(out)) == 10


def test_merge_single_part_is_identity():
    assert merge([["x", "y"]]) == ["x", "y"]
    assert merge([]) == []


def test_keep_drops_invented_ids_and_counts_them():
    shown = {"r_p1", "r_p2", "r_p3"}
    kept, bad = keep(["r_p2", "r_p99", "other_p1", "r_p1", "r_p2"], shown)
    assert kept == ["r_p2", "r_p1"]
    assert bad == 2


def test_keep_cuts_at_top():
    shown = {f"p{i}" for i in range(20)}
    kept, bad = keep([f"p{i}" for i in range(20)], shown)
    assert kept == [f"p{i}" for i in range(10)] and bad == 0


def test_parts_are_contiguous_and_cover_every_page():
    pages = list(range(7))
    ps = parts(pages, 2)
    assert ps == [[0, 1, 2, 3], [4, 5, 6]]
    assert sum(ps, []) == pages
