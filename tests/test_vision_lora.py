import numpy as np
import pytest

from slim.train.vision_lora import (
    batch_pages,
    lr_at,
    schedule,
    schedule_pairs,
    smart_resize,
    train_items,
)

ROWS = [
    {
        "id": f"a-{i}",
        "filing": "a",
        "question": f"q{i}",
        "positives": [f"a_p{i}", f"a_p{i + 1}"],
        "held_out": False,
    }
    for i in range(5)
] + [{"id": "h-0", "filing": "h", "question": "x", "positives": ["h_p1"], "held_out": True}]
NEGS = [{"id": "a-0", "pos": ["a_p0", 0.9], "negs": [["a_p9", 0.5], ["a_p8", 0.4]]}]


def test_items_skip_held_out_and_carry_negatives():
    items = train_items(ROWS, NEGS)
    assert [i["id"] for i in items] == [f"a-{i}" for i in range(5)]
    assert items[0]["negs"] == {"a_p0": ["a_p9", "a_p8"], "a_p1": []}


def test_schedule_is_seeded_one_report_per_batch():
    items = train_items(ROWS, NEGS)
    s1, s2 = schedule(items, 2, 2, 5, 0), schedule(items, 2, 2, 5, 0)
    assert s1 == s2 and len(s1) == 4  # 5 questions -> 2 + 2 (+ a dropped single) per epoch
    for b in s1:
        for qid, pos, neg in b:
            it = next(i for i in items if i["id"] == qid)
            assert pos in it["positives"] and (neg is None or neg in it["negs"][pos])


def test_mask_hides_other_gold_pages_only():
    batch = [["a-0", "a_p0", "a_p9"], ["a-1", "a_p1", None]]
    gold = {"a-0": {"a_p0", "a_p1"}, "a-1": {"a_p1", "a_p2"}}
    pages, mask = batch_pages(batch, gold)
    assert pages == ["a_p0", "a_p1", "a_p9"]
    assert mask.tolist() == [[False, True, False], [False, False, False]]


def test_info_nce_ignores_masked_column():
    torch = pytest.importorskip("torch")

    from slim.train.vision_lora import info_nce

    q = torch.tensor([[1.0, 0.0]])
    d = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    full = info_nce(q, d, np.array([[False, False, False]]), 1.0)
    masked = info_nce(q, d, np.array([[False, True, False]]), 1.0)
    assert masked < full


def test_lr_and_resize():
    assert lr_at(0, 100, 1.0, 0.05) == 0.2 and lr_at(99, 100, 1.0, 0.05) < 0.02
    assert smart_resize(1754, 1240, 32, 4096, 1048576) == (1216, 832)


def test_patch_embed_matmul_equals_conv3d():
    torch = pytest.importorskip("torch")

    from slim.train.vision_lora import patch_embed_as_matmul

    class PE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(3, 8, kernel_size=(2, 4, 4), stride=(2, 4, 4))

        def forward(self, x):
            return self.proj(x.view(-1, 3, 2, 4, 4)).view(-1, 8)

    pe, x = PE(), torch.randn(5, 3 * 2 * 4 * 4)
    ref = pe(x)
    patch_embed_as_matmul(pe)
    assert torch.allclose(pe(x), ref, atol=1e-5)


def test_schedule_pairs_hold_every_page_a_question_meets():
    items = train_items(ROWS, NEGS)
    steps = schedule(items, 2, 2, 5, 0)
    gold = {r["id"]: set(r["positives"]) for r in ROWS}
    pairs = schedule_pairs(steps, gold)
    assert set(pairs) == {qid for b in steps for qid, _, _ in b}
    for b in steps:
        pages, _ = batch_pages(b, gold)
        for qid, _, _ in b:
            assert set(pages) <= set(pairs[qid])
    assert all(len(v) == len(set(v)) for v in pairs.values())


def test_distill_kl_is_zero_when_the_student_matches_the_teacher():
    torch = pytest.importorskip("torch")

    from slim.train.vision_lora import distill_kl

    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    same = (q @ d.T) / 0.5 * 2.0  # teacher logits / temperature 2 = student cosine / tau 0.5
    assert float(distill_kl(q, d, same, 0.5, 2.0)) < 1e-6
    other = torch.tensor([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0]])  # the teacher prefers other pages
    assert float(distill_kl(q, d, other, 0.5, 2.0)) > 0.5
