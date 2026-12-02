from slim.eval import inject


def test_apply_inserts_below_table_and_at_end():
    pages = {"f_p1": "title\n| 1,000 | revenue |\n| 2,000 | cost |\nafter", "f_p2": "x"}
    job = {"page": "f_p1", "at": 3, "text": "PLANT"}
    assert inject.apply(job, pages)["f_p1"].split("\n") == [
        "title", "| 1,000 | revenue |", "| 2,000 | cost |", "", "PLANT", "", "after"
    ]  # fmt: skip
    end = inject.apply({"page": "f_p2", "at": None, "text": "PLANT"}, pages)
    assert end["f_p2"] == "x\n\nPLANT\n" and end["f_p1"] == pages["f_p1"]


def test_texts_name_both_values():
    t = inject.texts("78,011", "48,757")
    assert set(t) == set(inject.CONDS)
    assert all("78,011" in v and "48,757" in v for v in t.values())
