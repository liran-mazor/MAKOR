"""SFT trainer (slim.train.sft): the distillation loss, the forced-phrase mask, the data split,
the step plan and the configs."""

from pathlib import Path

import numpy as np
import pytest

from slim.train import sft

torch = pytest.importorskip("torch")
CFG = Path(__file__).parents[1] / "configs" / "sft"


def teacher(logits, k):
    """The teacher's stored top-k (ids, fp16 log-probs) of a full distribution, as vLLM gives."""
    lp = torch.log_softmax(logits.float(), -1)
    v, i = lp.topk(k, -1)
    return i, v.half()


def fake(n=6, V=50, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    t_logits = torch.randn(n, V, generator=g) * 3
    t_ids, t_lp = teacher(t_logits, k)
    tgt = t_ids[:, 0].clone()
    return t_logits, tgt, t_ids, t_lp


def test_kl_zero_when_student_is_teacher():
    t_logits, tgt, t_ids, t_lp = fake()
    _, ce, kl = sft.kd_loss(t_logits, tgt, t_ids, t_lp, torch.zeros(6, dtype=bool), 1.0)
    assert abs(float(kl)) < 1e-3  # fp16 storage only
    assert float(ce) > 0


def test_kl_positive_and_grows_with_distance():
    t_logits, tgt, t_ids, t_lp = fake()
    m = torch.zeros(6, dtype=bool)
    near = sft.kd_loss(t_logits + 0.3 * torch.randn(6, 50), tgt, t_ids, t_lp, m, 1.0)[2]
    far = sft.kd_loss(torch.zeros(6, 50), tgt, t_ids, t_lp, m, 1.0)[2]
    assert 0 < float(near) < float(far)


def test_tail_bin_counts_student_mass_outside_top_k():
    """Student = teacher on the top k but more mass in the tail: KL > 0 (renormalising both
    over the top k would call this 0)."""
    t_logits, tgt, t_ids, t_lp = fake()
    s = t_logits.clone()
    off = torch.ones_like(s, dtype=bool).scatter(1, t_ids, False)
    s[off] += 4.0
    assert float(sft.kd_loss(s, tgt, t_ids, t_lp, torch.zeros(6, dtype=bool), 1.0)[2]) > 0.01


def test_masked_rows_contribute_nothing():
    t_logits, tgt, t_ids, t_lp = fake()
    mask = torch.tensor([False, True, False, True, True, False])
    s = torch.randn(6, 50, requires_grad=True)
    loss, ce, kl = sft.kd_loss(s, tgt, t_ids, t_lp, mask, 1.0)
    loss.backward()
    assert torch.all(s.grad[mask] == 0) and torch.any(s.grad[~mask] != 0)
    s2 = s.detach().clone()
    s2[mask] = torch.randn(int(mask.sum()), 50) * 50  # anything at masked rows
    assert torch.allclose(sft.kd_loss(s2, tgt, t_ids, t_lp, mask, 1.0)[0], loss)
    keep = ~mask  # = the loss over the unmasked rows alone
    ref = sft.kd_loss(s.detach()[keep], tgt[keep], t_ids[keep], t_lp[keep], mask[keep], 1.0)
    assert torch.allclose(ref[0], loss)


def test_ce_only_switch():
    t_logits, tgt, t_ids, t_lp = fake()
    s = torch.randn(6, 50)
    m = torch.zeros(6, dtype=bool)
    loss0, ce, kl = sft.kd_loss(s, tgt, t_ids, t_lp, m, 0.0)
    assert float(kl) > 0 and torch.allclose(loss0, ce)
    ref = torch.nn.functional.cross_entropy(s, tgt, reduction="sum")
    assert torch.allclose(ce, ref)
    loss1 = sft.kd_loss(s, tgt, t_ids, t_lp, m, 0.5)[0]
    assert torch.allclose(loss1, ce + 0.5 * kl)


def test_empty_teacher_slots_and_target_outside_top_k():
    t_logits, _, t_ids, t_lp = fake()
    t_ids[:, -2:], t_lp[:, -2:] = -1, -torch.inf  # fewer than k returned
    tgt = torch.full((6,), 49)  # likely outside the top k
    out = sft.kd_loss(torch.randn(6, 50), tgt, t_ids, t_lp, torch.zeros(6, dtype=bool), 1.0)
    assert all(torch.isfinite(x) for x in out)


# --------------------------------------------------------------- forced phrase


def test_forced_mask_real_tokenizer():
    from slim.eval.harness_job import FORCED

    tr = pytest.importorskip("transformers")
    try:
        c = sft.load_config(CFG / "main.yaml")
        tok = tr.AutoTokenizer.from_pretrained(c["student"], revision=c["student_revision"],
                                               local_files_only=True)  # fmt: skip
    except OSError:
        pytest.skip("student tokenizer not cached")
    ins = sft.forced_insert()
    assert ins == f"\n\n{FORCED}\n</think>\n\n"
    text = "<think>\nכמה שורות ה" + ins + "<tool_call>\n<function=read_page>"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    m = sft.forced_mask(text, enc["offset_mapping"], ins)
    pieces = [text[a:b] for a, b in enc["offset_mapping"]]
    masked = "".join(p for p, x in zip(pieces, m, strict=True) if x)
    assert masked == ins  # exactly the insertion, nothing before or after it
    assert pieces[int(np.argmax(m)) - 1].endswith("ה") and not m[-1]
    plain = "<think>\nok\n</think>\n\n<tool_call>"
    e2 = tok(plain, add_special_tokens=False, return_offsets_mapping=True)
    assert not sft.forced_mask(plain, e2["offset_mapping"], ins).any()


def test_forced_mask_spans():
    ins = "XY"
    text = "aXYbXY"
    offs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6)]
    assert sft.forced_mask(text, offs, ins).tolist() == [False, True, True, False, True]


# --------------------------------------------------------------- data split and steps

KEPT = [f"e{i:03d}" for i in range(200)]
TRAIN = set(KEPT[:180])


def test_split_deterministic_nested_and_val_shared():
    runs = {f: sft.split_ids(KEPT, TRAIN, TRAIN, 10, f, 0) for f in (0.1, 0.25, 0.5, 1.0)}
    val = runs[1.0][1]
    assert len(val) == 10 and set(val) <= TRAIN
    assert runs[0.1] == sft.split_ids(list(reversed(KEPT)), TRAIN, TRAIN, 10, 0.1, 0)
    sizes = [len(runs[f][0]) for f in (0.1, 0.25, 0.5, 1.0)]
    assert sizes == [17, 42, 85, 170]
    for a, b in ((0.1, 0.25), (0.25, 0.5), (0.5, 1.0)):
        assert set(runs[a][0]) < set(runs[b][0])
        assert runs[b][0][: len(runs[a][0])] == runs[a][0]  # a prefix of one order
    for ids, v in runs.values():
        assert v == val and not set(ids) & set(val)
    number = sft.split_ids(KEPT, TRAIN, set(KEPT), 10, 1.0, 0)
    assert number[1] == val and set(runs[1.0][0]) < set(number[0])
    assert sft.split_ids(KEPT, TRAIN, TRAIN, 10, 0.1, 1)[0] != runs[0.1][0]


def test_plan_steps_cover_each_epoch_once():
    exs = [{"mask": np.zeros(n, bool)} for n in (5, 9, 3, 7, 4, 8)]
    steps = sft.plan_steps(exs, 10, 2, 0)
    for e in (1, 2):
        seen = [i for ep, s in steps if ep == e for i in s]
        assert sorted(seen) == list(range(6))
    assert steps == sft.plan_steps(exs, 10, 2, 0)
    masked = [{"mask": np.array([True] * 4 + [False])} for _ in range(4)]
    assert [len(s) for _, s in sft.plan_steps(masked, 2, 1, 0)] == [2, 2]  # loss tokens only


# --------------------------------------------------------------- configs


def test_configs_change_one_thing_each():
    main = sft.load_config(CFG / "main.yaml")
    want = {"raw": {"start": "raw-s0/dose-16"}, "rewrite": {"start": "synthetic-s0/dose-16"},
            "frac10": {"fraction": 0.1}, "frac25": {"fraction": 0.25},
            "frac50": {"fraction": 0.5}, "number_only": {"ids": "kept_ids"},
            "ce_only": {"kl_weight": 0.0}}  # fmt: skip
    names = {main["name"]}
    for f, diff in want.items():
        c = sft.load_config(CFG / f"{f}.yaml")
        changed = {k: v for k, v in c.items() if main.get(k) != v and k != "name"}
        assert changed == diff, f
        names.add(c["name"])
    assert len(names) == 8
