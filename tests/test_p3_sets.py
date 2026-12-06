"""Paper 3's other question sets (slim.data.p3_sets): the page-coverage log of set B's curve."""

from slim.data.p3_sets import coverage_rows


def test_coverage_counts_new_pages_per_curve_point():
    rows = [
        {"positives": ["t1"]},
        {"positives": ["t1", "t2"]},  # point 2: t1, t2
        {"positives": ["t2"]},
        {"positives": ["t3", "x"]},  # point 4: one of two is new
        {"positives": ["x"]},
    ]  # point 5: a page already cited, and not a table page
    out = coverage_rows(rows, {"t1", "t2", "t3", "t4"}, [2, 4, 5])
    assert [r["table_pages_cited"] for r in out] == [2, 3, 3]
    assert [(r["added"], r["added_citing_new_page"]) for r in out] == [(2, 2), (2, 1), (1, 0)]
    assert [r["per_table_page"] for r in out] == [0.5, 1.0, 1.25]
