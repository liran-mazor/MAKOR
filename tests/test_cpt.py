"""Continued pretraining (src/slim/train/cpt.py, chat_vector.py): mixing, passes, schedule,
branch-and-restore, chat-vector arithmetic. CPU only, tiny random Qwen3.5 models, no downloads."""

import json
from pathlib import Path

import numpy as np
import pytest

from slim.train.cpt import build_stream, load_config, pass_budget, plan

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
CFG = {
    "arm": "t",
    "passes": 4,
    "sources": {
        "reports": {"kind": "report"},
        "heb": {"share": 0.1},
        "eng": {"share": 0.05},
        "py": {"share": 0.05},
        "math": {"share": 0.05},
    },
}


def docs(rng, n, lo, hi, vocab=50):
    return [rng.integers(1, vocab, rng.integers(lo, hi)).astype(np.int32) for _ in range(n)]


def toy():
    rng = np.random.default_rng(0)
    return {
        "reports": docs(rng, 40, 20, 80),
        "heb": docs(rng, 400, 5, 30),
        "eng": docs(rng, 400, 5, 30),
        "py": docs(rng, 400, 5, 30),
        "math": docs(rng, 400, 5, 30),
    }


def test_pass_budget_shares():
    b = pass_budget(CFG, 7500)
    total = sum(b.values())
    assert b["reports"] == 7500 and total == pytest.approx(10000, abs=2)
    assert b["heb"] / total == pytest.approx(0.10, abs=1e-3)
    assert b["py"] / total == pytest.approx(0.05, abs=1e-3)


def test_placebo_budget_matches_total():
    plc = {
        "sources": {
            "heb": {"share": 0.4},
            "eng": {"share": 0.2},
            "py": {"share": 0.2},
            "math": {"share": 0.2},
        }
    }
    b = pass_budget(plc, None, 10000)
    assert sum(b.values()) == 10000 and b["heb"] == 4000


def test_stream_mix_and_passes():
    d = toy()
    rep_tok = sum(len(x) for x in d["reports"])
    budget = pass_budget(CFG, rep_tok)
    tokens, src, names, st = build_stream(d, budget, "reports", 4, seed=0)
    per_pass = sum(budget.values())
    assert len(tokens) == 4 * per_pass
    # every report doc appears exactly once per pass: report tokens = 4 passes x corpus
    assert st["tokens"]["reports"] == 4 * rep_tok
    for p in range(4):  # exact shares within each pass
        s = src[p * per_pass : (p + 1) * per_pass]
        for n, want in budget.items():
            assert (s == names.index(n)).sum() == want
    # even mix from step 0: the first 10% of the stream has roughly the pass share of reports
    head = src[: per_pass // 10]
    assert (head == names.index("reports")).mean() == pytest.approx(0.75, abs=0.12)


def test_general_text_never_repeats():
    d = toy() | {"eng": docs(np.random.default_rng(3), 3, 5, 30)}
    b = pass_budget(CFG, sum(len(x) for x in d["reports"]))
    with pytest.raises(ValueError, match="eng"):
        build_stream(d, b, "reports", 4, seed=0)


def test_synthetic_token_matched_to_raw():
    d = toy()
    raw_b = pass_budget(CFG, sum(len(x) for x in d["reports"]))
    rewrites = docs(np.random.default_rng(5), 100, 20, 80)  # a bigger rewrite corpus
    d_syn = d | {"reports": rewrites}
    syn_b = pass_budget(CFG, None, sum(raw_b.values()))
    assert sum(syn_b.values()) == pytest.approx(sum(raw_b.values()), abs=2)
    assert syn_b["reports"] == pytest.approx(raw_b["reports"], abs=2)
    t_raw, *_ = build_stream(d, raw_b, "reports", 4, seed=0)
    with pytest.raises(ValueError):  # rewrites are read more than once: only if allowed
        build_stream(d_syn, syn_b, None, 4, seed=0)
    t_syn, s_syn, names, st = build_stream(d_syn, syn_b, None, 4, seed=0, wrap_ok=("reports",))
    assert len(t_syn) == pytest.approx(len(t_raw), abs=8)  # same steps, same dose points
    rep_corpus = sum(len(x) for x in rewrites)
    assert 1 < st["tokens"]["reports"] / rep_corpus < 4  # derived, not 4 passes
    assert st["wraps"]["reports"] >= 1
    per = sum(syn_b.values())
    assert (s_syn[:per] == names.index("reports")).sum() == syn_b["reports"]


def test_stream_seed_control():
    d = toy()
    b = pass_budget(CFG, sum(len(x) for x in d["reports"]))
    a1, s1, _, st1 = build_stream(d, b, "reports", 2, seed=0)
    a2, _, _, st2 = build_stream(d, b, "reports", 2, seed=0)
    a3, _, _, st3 = build_stream(d, b, "reports", 2, seed=1)
    assert st1["sha"] == st2["sha"] != st3["sha"]
    assert np.array_equal(a1, a2) and not np.array_equal(a1, a3)


def test_plan_doses():
    p = plan(total_steps=1600, passes=16, doses=[1, 2, 4, 8], decay_frac=0.15, warmup=20)
    assert p[16] == (1360, 240)  # main: stable to 85%, decay to the end
    for d in (1, 2, 4, 8):
        start, decay = p[d]
        assert start + decay == d * 100  # dose d ends exactly after d passes
        assert decay == round(0.15 * d * 100)
    with pytest.raises(ValueError):
        plan(160, 16, [1], 0.15, warmup=20)  # dose-1 decay would start inside warmup


def test_configs_parse():
    for arm in ("raw", "synthetic", "placebo"):
        c = load_config(ROOT / "configs" / "cpt" / f"{arm}.yaml")
        assert c["passes"] == 16 and c["model"] == "Qwen/Qwen3.5-4B-Base"
    raw = load_config(ROOT / "configs" / "cpt" / "raw.yaml")
    plc = load_config(ROOT / "configs" / "cpt" / "placebo.yaml")
    g = sum(s["share"] for s in raw["sources"].values() if "share" in s)
    assert 0.20 <= g <= 0.25  # D83: general 20-25%
    syn = load_config(ROOT / "configs" / "cpt" / "synthetic.yaml")
    assert syn["match_tokens_of"].replace("\\", "/").endswith("cpt/raw.yaml")
    assert syn["sources"]["reports"]["path"].endswith("reports_synthetic.jsonl")
    for n, s in raw["sources"].items():  # same general shares as raw, so same mix per pass
        assert syn["sources"][n].get("share") == s.get("share")
    rb = pass_budget(raw, 77500)
    pb = pass_budget(plc, None, sum(rb.values()))
    assert sum(pb.values()) == pytest.approx(sum(rb.values()), abs=2)
    for n in pb:  # placebo keeps the raw arm's general proportions
        assert pb[n] / sum(pb.values()) == pytest.approx(
            rb[n] / (sum(rb.values()) - 77500), abs=1e-3
        )


# ---------------------------------------------------------------- tiny-model tests


def tiny_full(seed=0):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    cfg = Qwen3_5Config(
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            vocab_size=64,
            tie_word_embeddings=True,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
        ),
        vision_config=dict(
            depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32
        ),
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    return Qwen3_5ForConditionalGeneration(cfg)


def tiny_causal(tmp_path):
    """Base saved like the real one: bf16, with A_log and the linear-attention norms in F32."""
    from transformers import AutoModelForCausalLM

    d = tmp_path / "base"
    m = tiny_full().to(torch.bfloat16)
    for name, prm in m.named_parameters():
        if name.endswith("A_log") or ".linear_attn.norm." in name:
            prm.data = prm.data.float()
    m.save_pretrained(d)
    return d, AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)


TRAIN = {
    "arm": "t",
    "passes": 4,
    "seq_len": 16,
    "micro_batch": 1,
    "grad_accum": 2,
    "lr": 1e-3,
    "betas": [0.9, 0.95],
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "warmup_steps": 2,
    "decay_frac": 0.25,
    "decay_type": "1-sqrt",
    "doses": [2],
    "save_every_steps": 5,
    "sources": {"reports": {"kind": "report"}, "heb": {"share": 0.25}},
}


def tiny_stream():
    rng = np.random.default_rng(1)
    d = {"reports": docs(rng, 12, 10, 30, 64), "heb": docs(rng, 60, 10, 30, 64)}
    return build_stream(
        d, pass_budget(TRAIN, sum(len(x) for x in d["reports"])), "reports", 4, seed=0
    )


def run_once(tmp_path, name, branches):
    from slim.train.cpt import Run, checkpoint_dtypes

    base, model = tiny_causal(tmp_path)
    tokens, src, names, _ = tiny_stream()
    logs, exports = [], {}
    dt = checkpoint_dtypes(base)
    r = Run(TRAIN, model, tokens, src, names, 0, tmp_path / name, logs.append, dtypes=dt)
    assert model.training and model.is_activation_checkpointing
    r.train(None, on_export=lambda d, p: exports.__setitem__(d, p), branches=branches)
    return r, logs, exports


def test_branches_as_dose_list(tmp_path):
    _, logs, exports = run_once(tmp_path, "listed", branches=[2])
    _, logs_none, exports_none = run_once(tmp_path, "empty", branches=[])
    assert any("branch2/lr" in m for m in logs) and 2 in exports
    assert not any("branch2/lr" in m for m in logs_none) and 2 not in exports_none


def test_lr_schedule_and_branch_restore(tmp_path):
    r, logs, exports = run_once(tmp_path, "with", branches=True)
    _, logs_nb, exports_nb = run_once(tmp_path, "without", branches=False)
    main = [m for m in logs if "train/lr" in m]
    br = [m for m in logs if "branch2/lr" in m]
    start, decay = r.plan[2]
    assert len(main) == r.total and len(br) == decay
    assert br[0]["branch2/step"] == start + 1 and br[-1]["branch2/step"] == start + decay
    assert br[0]["branch2/lr"] == pytest.approx(TRAIN["lr"])  # branches off the stable phase
    assert br[-1]["branch2/lr"] < 0.6 * TRAIN["lr"]  # 1-sqrt decay heading to 0
    assert main[1]["train/lr"] < TRAIN["lr"]  # warmup
    assert main[-1]["train/lr"] < 0.6 * TRAIN["lr"]
    lrs_main = [m["train/lr"] for m in main]
    assert lrs_main == [m["train/lr"] for m in logs_nb if "train/lr" in m]
    # loss split by source is logged; report loss is what the D83 stop rule reads
    # (a 32-token toy step can miss a source, so "most steps", not "every step")
    assert sum("train/loss/report" in m and "train/loss/general" in m for m in main) > 10
    assert any("pass/report_loss" in m for m in main)
    # the branch does not change the main run: same losses, same final weights
    assert [m["train/loss"] for m in main] == pytest.approx(
        [m["train/loss"] for m in logs_nb if "train/loss" in m], rel=1e-5
    )
    from safetensors.torch import load_file

    a = load_file(exports[4] / "model.safetensors")
    b = load_file(exports_nb[4] / "model.safetensors")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert set(exports) == {2, 4} and set(exports_nb) == {4}
    # original key layout, text model only, tied lm_head not saved twice
    base_keys = load_file(tmp_path / "base" / "model.safetensors")
    assert set(a) == {k for k in base_keys if not k.startswith("model.visual.")}
    # each tensor keeps the base checkpoint's dtype (F32 A_log and norms stay F32)
    assert {a[k].dtype for k in a} == {torch.bfloat16, torch.float32}
    assert all(a[k].dtype == base_keys[k].dtype for k in a)
    assert json.loads((exports[2] / "cpt_meta.json").read_text())["dose_passes"] == 2


def test_resume_matches_uninterrupted(tmp_path):
    from slim.train.cpt import Run

    full, logs_full, _ = run_once(tmp_path, "full", branches=False)
    _, model = tiny_causal(tmp_path)
    tokens, src, names, _ = tiny_stream()
    logs = []
    r = Run(TRAIN, model, tokens, src, names, 0, tmp_path / "res", logs.append)
    r.train(None, max_steps=7, branches=False)  # crash after step 7; state saved at step 5
    _, model2 = tiny_causal(tmp_path)
    r2 = Run(TRAIN, model2, tokens, src, names, 0, tmp_path / "res", logs.append)
    assert r2.train(None, branches=False) == full.total
    tail = [m["train/loss"] for m in logs if "train/loss" in m][7:]
    assert tail[2:] == pytest.approx([m["train/loss"] for m in logs_full][7:], rel=1e-5)


def test_micro_batch_split_and_checkpointing_do_not_change_the_step(tmp_path):
    """Throughput knobs only: micro_batch x grad_accum at the same product, and activation
    checkpointing on or off, give the same tokens, loss and weights after each step."""
    from slim.train.cpt import Run

    tokens, src, names, _ = tiny_stream()
    out = []
    for i, (micro, accum, ckpt) in enumerate([(1, 4, True), (2, 2, False), (4, 1, False)]):
        cfg = TRAIN | {"micro_batch": micro, "grad_accum": accum, "grad_checkpointing": ckpt}
        _, model = tiny_causal(tmp_path)
        logs = []
        Run(cfg, model, tokens, src, names, 0, tmp_path / f"m{i}", logs.append).train(
            None, max_steps=3, branches=False
        )
        out.append(([m["train/loss"] for m in logs], [m["train/tokens"] for m in logs], model))
    for losses, toks, model in out[1:]:
        assert toks == out[0][1]
        assert losses == pytest.approx(out[0][0], rel=1e-5)
        for p1, p2 in zip(out[0][2].parameters(), model.parameters(), strict=True):
            assert torch.allclose(p1, p2, atol=1e-5)


def test_chunked_loss_matches_full_logits(tmp_path):
    import torch.nn.functional as F

    from slim.train.cpt import chunked_ce

    _, m1 = tiny_causal(tmp_path)
    _, m2 = tiny_causal(tmp_path)
    x = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(0))
    ce = chunked_ce(m1, x, 5)  # 30 targets in chunks of 5
    logits = m2(input_ids=x, use_cache=False).logits
    full = F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten(), reduction="none")
    assert torch.allclose(ce, full, atol=1e-5)
    ce.sum().backward()
    full.sum().backward()
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n


class CharTok:
    """Stand-in tokenizer for the smoke run: one id per character, vocab 64."""

    unk_token_id = None
    eos_token_id = 63

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + ord(c) % 62 for c in text]}

    def convert_tokens_to_ids(self, token):
        return 63


def test_smoke_config_runs_past_first_branch(tmp_path):
    from slim.train.cpt import Run, checkpoint_dtypes, stream_for

    cfg = load_config(ROOT / "configs" / "cpt" / "smoke.yaml")
    rng = np.random.default_rng(0)
    sizes = {"reports": 12, "hebrew_web": 60, "english_web": 60}
    for n, k in sizes.items():
        path = tmp_path / f"{n}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for _ in range(k):
                text = "".join(chr(97 + int(c)) for c in rng.integers(0, 26, rng.integers(8, 30)))
                f.write(json.dumps({"text": text}) + "\n")
        cfg["sources"][n]["path"] = str(path)
    tokens, src, names, stats = stream_for(cfg, CharTok(), seed=0)
    assert stats["report_corpus_passes"] == cfg["passes"]
    base, model = tiny_causal(tmp_path)
    logs, exports = [], {}
    r = Run(
        cfg,
        model,
        tokens,
        src,
        names,
        0,
        tmp_path / "out",
        logs.append,
        dtypes=checkpoint_dtypes(base),
    )
    first_branch_start = r.plan[1][0]
    assert r.train(None, on_export=lambda d, p: exports.__setitem__(d, p)) == r.total
    assert set(exports) == {1, 2, 4}
    steps = [m["train/step"] for m in logs if "train/step" in m]
    assert steps == list(range(1, r.total + 1)) and r.total > first_branch_start + 5
    assert len([m for m in logs if "branch1/step" in m]) == r.plan[1][1]


# ---------------------------------------------------------------- chat vector


def test_merge_tensors_rules():
    from slim.train.chat_vector import merge_tensors

    g = torch.Generator().manual_seed(0)
    base = {
        "a.w": torch.randn(3, 4, generator=g),
        "model.visual.x": torch.randn(2, generator=g),
        "model.language_model.embed_tokens.weight": torch.randn(5, 4, generator=g),
    }
    inst = {k: v + torch.randn(v.shape, generator=g) for k, v in base.items()}
    cpt = {
        "a.w": base["a.w"] + 1.0,
        "model.language_model.embed_tokens.weight": torch.randn(6, 4, generator=g),
    }
    rep = {"merged": 0, "kept_instruct": [], "embed_rows_mismatch": {}}
    m = merge_tensors(cpt, base, inst, rep)
    assert torch.allclose(m["a.w"], cpt["a.w"] + inst["a.w"] - base["a.w"])
    assert torch.equal(m["model.visual.x"], inst["model.visual.x"])
    e, k = m["model.language_model.embed_tokens.weight"], "model.language_model.embed_tokens.weight"
    assert torch.allclose(e[:5], cpt[k][:5] + inst[k] - base[k]) and torch.equal(e[5], cpt[k][5])
    assert rep["embed_rows_mismatch"] == {k: [6, 5]}
    with pytest.raises(ValueError):
        merge_tensors({"a.w": torch.zeros(3, 5)}, base, inst, rep)
    with pytest.raises(KeyError):
        merge_tensors({"stray": torch.zeros(1)}, base, inst, rep)


def test_chat_vector_tiny_model(tmp_path):
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForConditionalGeneration

    from slim.train.chat_vector import merge_dirs

    base_dir, causal = tiny_causal(tmp_path)
    inst = tiny_full()
    with torch.no_grad():
        for p in inst.parameters():
            p.add_(0.01 * torch.randn_like(p))
        for p in causal.parameters():
            p.add_(0.02 * torch.randn_like(p))
    inst.save_pretrained(tmp_path / "inst")
    causal.save_pretrained(tmp_path / "cpt")
    rep = merge_dirs(tmp_path / "cpt", base_dir, tmp_path / "inst", tmp_path / "merged")
    b_, i_, c_ = (load_file(tmp_path / d / "model.safetensors") for d in ("base", "inst", "cpt"))
    M = load_file(tmp_path / "merged" / "model.safetensors")
    assert set(M) == set(i_) and rep["merged"] == len(c_)
    for k in M:
        want = c_[k] + (i_[k] - b_[k]) if k in c_ else i_[k]
        assert torch.allclose(M[k], want, atol=1e-6), k
    assert "model.visual" in rep["kept_instruct_groups"]
    assert isinstance(
        Qwen3_5ForConditionalGeneration.from_pretrained(tmp_path / "merged"),
        Qwen3_5ForConditionalGeneration,
    )


# ---------------------------------------------------------------- LR override, eval sets


def test_lr_override_names_the_run():
    from slim.train.cpt import run_name, with_lr

    cfg = {"arm": "raw", "lr": 2e-5}
    assert with_lr(cfg, None) is cfg and run_name(cfg, 0) == "raw-s0"
    c = with_lr(cfg, 5e-5)
    assert c["lr"] == 5e-5 and cfg["lr"] == 2e-5  # the loaded config is not changed
    names = {run_name(with_lr(cfg, lr), 0) for lr in (1e-5, 2e-5, 5e-5)}
    assert names == {"raw-s0-lr1e-05", "raw-s0-lr2e-05", "raw-s0-lr5e-05"}


def test_pack_blocks():
    from slim.train.cpt import pack_blocks

    d = [np.arange(1, 8, dtype=np.int32), np.arange(10, 15, dtype=np.int32)]  # 12 tokens
    b = pack_blocks(d, 5, 10)
    assert b.shape == (2, 5) and b.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
    assert pack_blocks(d, 5, 1).shape == (1, 5)
    with pytest.raises(ValueError):
        pack_blocks(d, 20, 3)


def test_eval_sets_logged_every_pass_and_dose_without_changing_training(tmp_path):
    from slim.train.cpt import Run

    rng = np.random.default_rng(3)
    evals = {
        "heldout_a": ("heldout", rng.integers(1, 64, (3, 16)).astype(np.int32)),
        "heldout_b": ("heldout", rng.integers(1, 64, (2, 16)).astype(np.int32)),
        "dev": ("dev", rng.integers(1, 64, (2, 16)).astype(np.int32)),
    }
    _, model = tiny_causal(tmp_path)
    tokens, src, names, _ = tiny_stream()
    logs = []
    r = Run(TRAIN, model, tokens, src, names, 0, tmp_path / "ev", logs.append, evals=evals)
    r.train(None, branches=True)
    _, plain, _ = run_once(tmp_path, "plain", branches=True)
    assert [m["train/loss"] for m in logs if "train/loss" in m] == pytest.approx(
        [m["train/loss"] for m in plain if "train/loss" in m], rel=1e-5
    )
    passes = [m for m in logs if "pass/eval/heldout" in m]
    assert [m["pass/index"] for m in passes] == [0, 1, 2, 3, 4]
    p0 = passes[0]
    pooled = (3 * p0["pass/eval/heldout_a"] + 2 * p0["pass/eval/heldout_b"]) / 5  # block-weighted
    assert p0["pass/eval/heldout"] == pytest.approx(pooled, rel=1e-6)
    assert "pass/eval/dev" in p0
    br = [m for m in logs if "branch2/eval/heldout" in m]
    assert len(br) == 1 and br[0]["branch2/step"] == sum(r.plan[2])
    rows = [json.loads(x) for x in (tmp_path / "ev" / "eval.jsonl").read_text().splitlines()]
    assert len(rows) == 6 * 3 and {len(x["losses"]) for x in rows if x["set"] == "heldout_a"} == {3}
    assert {x["tag"] for x in rows} == {"pass0", "pass1", "pass2", "pass3", "pass4", "dose2"}
    assert model.training  # back in train mode after each eval
