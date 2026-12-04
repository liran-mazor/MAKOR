"""Loss sets for continued pretraining (src/slim/data/cpt_eval_sets.py): the held-out draw
continues the training draw and never repeats a training page; the Phoenix dev sample keeps
to the named dev filings."""

from slim.data.cpt_eval_sets import pick_pages, tail_groups
from slim.data.general_text import Overlap, draw


def test_tail_groups_starts_at_the_last_training_group():
    groups = [("f2", 0), ("f1", 3), ("f1", 0), ("f3", 1)]
    assert tail_groups(groups, ("f1", 0)) == [("f1", 0), ("f3", 1)]


def test_heldout_draw_skips_training_ids():
    rows = [("f", 0, i, {"id": f"p{i}", "text": "x " * 10}) for i in range(10)]
    src = {"id": "id", "url": None}
    train, _ = draw(rows, src, 30, lambda t: 10, [], Overlap([]))
    assert [r["id"] for r in train] == ["p0", "p1", "p2"]
    held, why = draw(rows, src, 30, lambda t: 10, [], Overlap([]),
                     exclude=frozenset(r["id"] for r in train))  # fmt: skip
    assert [r["id"] for r in held] == ["p3", "p4", "p5"]
    assert why["in_training_draw"] == 3


def test_pick_pages_dev_docs_only_and_seeded():
    docs = ("dev_a", "dev_b", "sealed")
    rows = [{"doc": d, "page": p, "text": "abcd"} for d in docs for p in range(20)]
    a = pick_pages(rows, ["dev_a", "dev_b"], 30, len, seed=0)
    assert a == pick_pages(rows, ["dev_a", "dev_b"], 30, len, seed=0)
    assert {r["doc"] for r in a} <= {"dev_a", "dev_b"} and len(a) == 8  # 8 x 4 >= 30
    assert a == sorted(a, key=lambda r: (r["doc"], r["page"]))
    assert a != pick_pages(rows, ["dev_a", "dev_b"], 30, len, seed=1)
