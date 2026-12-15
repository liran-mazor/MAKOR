import random

import numpy as np
import pytest

from slim.train import text_lora as tl


def _g(qid, pos, negs=("x",), others=()):
    return {"qid": qid, "query": qid, "pos": pos, "negs": list(negs), "others": list(others)}


def test_steps_never_hold_two_groups_of_one_question():
    groups = [_g("a", "a1"), _g("a", "a2"), _g("b", "b1"), _g("c", "c1"), _g("d", "d1")]
    steps = tl.steps_for(groups, per_step=2, epochs=3, seed=0)
    assert steps and all(len(s) == 2 for s in steps)
    for s in steps:
        assert len({groups[i]["qid"] for i in s}) == len(s)
    assert steps == tl.steps_for(groups, per_step=2, epochs=3, seed=0)  # fixed by the seed


def test_embed_mask_masks_other_gold_not_own_positive():
    batch = [_g("a", "p1", others=["p2"]), _g("b", "p3")]
    pages = ["p1", "p3", "p2", "p9"]  # positives first, then negatives
    m = tl.embed_mask(batch, pages)
    assert m.tolist() == [[False, False, True, False], [False, False, False, False]]


def test_sample_negs_from_the_pool_only():
    g = _g("a", "p", negs=[f"n{i}" for i in range(20)])
    s = tl.sample_negs(g, 7, 15, random.Random(0))
    assert len(s) == 7 and set(s) <= {f"n{i}" for i in range(15)}
    assert tl.sample_negs(_g("a", "p", negs=["n0"]), 7, 15, random.Random(0)) == ["n0"]


def test_rerank_groups_get_other_gold(tmp_path):
    import json

    rows = [{"id": "q", "question": "Q", "pos": ["p1", 0.9], "negs": [["n", 0.1]]},
            {"id": "q", "question": "Q", "pos": ["p2", 0.8], "negs": [["n", 0.1]]},
            {"id": "r", "question": "R", "pos": ["p3", 0.8], "negs": []}]  # fmt: skip
    (tmp_path / "g.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    gs = tl.load_groups({"kind": "rerank", "groups_file": "g.jsonl"}, tmp_path)
    assert [(g["pos"], g["others"]) for g in gs] == [("p1", ["p2"]), ("p2", ["p1"])]
    assert np.all([g["negs"] == ["n"] for g in gs])


def test_rerank_prompt_ends_with_empty_think():
    t = tl.rerank_text("שאלה", "עמוד")
    assert t.startswith("<|im_start|>system") and t.endswith("</think>\n\n")
    assert "<Query>: שאלה\n<Document>: עמוד" in t


def test_page_first_rerank_prompt_is_the_same_text_reordered():
    q, p = "שאלה", "עמוד"
    t, pre = tl.rerank_text(q, p, page_first=True), tl.rerank_prefix(p)
    assert t.startswith("<|im_start|>system") and t.endswith("</think>\n\n")
    assert "<Document>: עמוד\n<Query>: שאלה" in t
    assert t.startswith(pre) and pre.endswith("<Query>:") and q not in pre
    assert sorted(t) == sorted(tl.rerank_text(q, p))  # nothing added, nothing dropped


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    import yaml
    from transformers import AutoTokenizer

    c = yaml.safe_load(open("configs/p3/rerank-4b-pagefirst.yaml", encoding="utf-8"))
    try:  # the tokenizer the run pins
        return AutoTokenizer.from_pretrained(
            c["model"], revision=c["revision"], local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3.5-4B tokenizer not in the local HF cache")


def test_page_first_prefix_tokens_do_not_depend_on_the_query(tok):
    """What lets a server reuse a page's state: a pair's tokens start with its page prefix's,
    whatever the query starts with and whatever the page ends with."""

    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    for page in ("עמוד", 'רווח נקי 52,895 אלפי ש"ח\n', "Total assets: 1,234", "טבלה |", ""):
        pre = ids(tl.rerank_prefix(page))
        for q in ("שאלה", "2026 רווח", "?מה", "Net income", "\nשורה", " רווח", "(א)", ":", ""):
            pair = ids(tl.rerank_text(q, page, page_first=True))
            assert pair[: len(pre)] == pre and len(pair) > len(pre), (page, q)


def test_specialist_query_is_the_card_format():
    assert tl.instruct_query("Task", "שאלה") == "Instruct: Task\nQuery:שאלה"
