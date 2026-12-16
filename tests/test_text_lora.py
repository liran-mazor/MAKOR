import random
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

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


# ---------------------------------------------------------------- early exit (D89)


def _tiny(seed: int = 0):
    """A random 8-layer Qwen3.5 (3 linear-attention + 1 full-attention layers, twice) on CPU."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
                linear_conv_kernel_dim=4, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                layer_types=["linear_attention"] * 3 + ["full_attention"]
                + ["linear_attention"] * 3 + ["full_attention"])  # fmt: skip
    vis = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
               patch_size=2, spatial_merge_size=1, temporal_patch_size=1,
               num_position_embeddings=16)  # fmt: skip
    torch.manual_seed(seed)
    cfg = tf.Qwen3_5Config(text_config=text, vision_config=vis)
    return torch, tf.Qwen3_5ForConditionalGeneration(cfg).eval()


def _lora(torch, model):
    """The exit run's LoRA targets on the tiny model, with non-zero weights (B starts at 0)."""
    peft = pytest.importorskip("peft")
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/p3/rerank-4b-exits.yaml").read_text("utf-8")
    )
    pm = peft.get_peft_model(
        model, peft.LoraConfig(r=2, lora_alpha=2, target_modules=cfg["lora"]["target_regex"])
    )
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    return pm.eval()


def test_exit_reads_the_final_norm_on_the_exit_layer():
    torch, m = _tiny()
    ids = torch.randint(3, 64, (2, 11))
    with torch.no_grad():
        full = m.model(input_ids=ids, output_hidden_states=True)
        want = m.model.language_model.norm(full.hidden_states[4])
        assert tl.exit_at(m, 4) is m and len(m.model.language_model.layers) == 4
        got = m.model(input_ids=ids).last_hidden_state
    assert torch.equal(got, want)
    assert not torch.allclose(got, full.last_hidden_state)
    for n in (0, 5):  # 4 layers are left
        with pytest.raises(ValueError):
            tl.exit_at(m, n)


def test_exit_adapter_holds_the_kept_layers_only():
    torch, m = _tiny()
    pm = _lora(torch, tl.exit_at(m, 4))
    names = [n for n, _ in pm.named_parameters() if "lora_" in n]
    assert {int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in names} == {0, 1, 2, 3}
    assert any("linear_attn.in_proj_qkv" in n for n in names)  # both layer types are in the cut
    assert any("self_attn.q_proj" in n for n in names)


def test_full_depth_adapter_on_the_cut_model_is_its_own_layer_readout(tmp_path):
    """The dev check's control arm: the full-depth adapter read at the exit layer."""
    peft = pytest.importorskip("peft")
    torch, m = _tiny()
    pm = _lora(torch, m)
    pm.save_pretrained(tmp_path)
    ids = torch.randint(3, 64, (2, 11))
    with torch.no_grad():
        h = m.model(input_ids=ids, output_hidden_states=True).hidden_states[4]
        want = m.model.language_model.norm(h)
        base = _tiny()[1]  # the same weights (seed), no adapter
        plain = tl.exit_at(_tiny()[1], 4).model(input_ids=ids).last_hidden_state
        with pytest.warns(UserWarning, match="unexpected"):  # the adapter's layers 4-7
            cut = peft.PeftModel.from_pretrained(tl.exit_at(base, 4), tmp_path).eval()
        got = cut.base_model.model.model(input_ids=ids).last_hidden_state
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, plain, atol=1e-3)  # the adapter is on


def test_depth_is_the_exit_or_the_largest_exit():
    assert tl.depth({}) is None and tl.depth({"exit_layer": 16}) == 16
    assert tl.depth({"exit_layers": [16, 24]}) == 24


def test_several_exits_from_one_forward_match_the_cut_models():
    torch, m = _tiny()
    ids = torch.randint(3, 64, (3, 9))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0  # right padding: the last token of row 1 is position 5
    x = {"input_ids": ids, "attention_mask": mask}
    tl.exit_at(m, 6)  # the model is cut at the largest exit
    with torch.no_grad():
        a, b = tl.last_states(m.model, x, [4, 6])
        assert torch.allclose(b, tl.last_states(m.model, x), atol=1e-6)
        cut = tl.exit_at(_tiny()[1], 4)  # the same weights (seed), cut at the lower exit
        assert torch.allclose(a, tl.last_states(cut.model, x), atol=1e-6)
        assert torch.allclose(a[1], cut.model(**x).last_hidden_state[1, 5], atol=1e-6)
    assert not torch.allclose(a, b, atol=1e-3)


def test_an_exit_trains_only_the_layers_below_it():
    """The training path: PEFT, gradient checkpointing, train mode, one forward for both exits."""
    torch, m = _tiny()
    pm = _lora(torch, tl.exit_at(m, 6))
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pm.enable_input_require_grads()
    pm.train()
    ids = torch.randint(3, 64, (2, 9))
    x = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    lora = {n: p for n, p in pm.named_parameters() if "lora_" in n}

    def layers_with_grad(loss):
        pm.zero_grad()
        loss.backward(retain_graph=True)
        hit = [n for n, p in lora.items() if p.grad is not None and p.grad.abs().sum() > 0]
        return {int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in hit}

    a, b = tl.last_states(pm.base_model.model.model, x, [4, 6])
    assert layers_with_grad(a.sum()) == {0, 1, 2, 3}
    assert layers_with_grad(b.sum()) == {0, 1, 2, 3, 4, 5}
