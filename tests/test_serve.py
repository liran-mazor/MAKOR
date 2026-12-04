import json
import types

import numpy as np
import pytest

from slim.serve import adapters as ad
from slim.serve import lasthidden as lh


def test_rename_keys_adds_model_prefix_once():
    keys = ["base_model.model.language_model.layers.0.mlp.up_proj.lora_A.weight",
            "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight"]  # fmt: skip
    new = ad.rename_keys(keys)
    assert new[keys[0]] == keys[1].replace("lora_B", "lora_A")
    assert new[keys[1]] == keys[1]  # already in vLLM form: unchanged
    assert ad.rename_keys(list(new.values())) == {v: v for v in new.values()}  # idempotent


def test_target_modules_by_name():
    keys = ["a.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
            "a.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
            "a.layers.3.self_attn.q_proj.lora_A.weight"]  # fmt: skip
    assert ad.target_modules(keys) == ["in_proj_qkv", "q_proj"]


def test_vllm_adapter_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    src = tmp_path / "src"
    src.mkdir()
    sd = {"base_model.model.language_model.layers.0.mlp.up_proj.lora_A.weight": torch.ones(2, 3)}
    st.save_file(sd, src / "adapter_model.safetensors")
    (src / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ".*up_proj"}))
    dst = ad.vllm_adapter(src, tmp_path / "dst")
    out = st.load_file(dst / "adapter_model.safetensors")
    assert list(out) == ["base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight"]
    assert torch.equal(next(iter(out.values())), torch.ones(2, 3))
    cfg = json.loads((dst / "adapter_config.json").read_text())
    assert cfg["target_modules"] == ["up_proj"] and cfg["r"] == 2


def test_canary_passes_when_every_adapter_moves_the_vector():
    base = np.array([1.0, 0.0, 0.0])
    res = ad.canary(base, {"search": np.array([0.8, 0.6, 0.0])})
    assert res["search"]["changed"] and res["search"]["cos_vs_base"] == pytest.approx(0.8)


def test_canary_fails_closed_on_a_noop_adapter():
    base = np.array([1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError, match="noop"):
        ad.canary(base, {"good": np.array([3.0, 2.0, 1.0]), "noop": base * (1 + 1e-7)})


def test_canary_fails_on_nonfinite_and_on_no_adapters():
    base = np.ones(3)
    with pytest.raises(RuntimeError):
        ad.canary(base, {"nan": np.array([np.nan, 1, 1])})
    with pytest.raises(RuntimeError):
        ad.canary(base, {})


def test_final_rows_only_where_prefill_completes():
    # three requests: a (flagged, prefill done this step), b (flagged, non-final chunk),
    # c (not flagged). Batch order differs from the request-state slots (idx_mapping).
    req_ids = ["a", "b", "c"]
    idx_mapping = np.array([2, 0, 1])
    prompt_len = np.array([100, 7, 10])  # by slot: b=100, c=7, a=10
    num_computed = np.array([4, 0, 0])
    num_scheduled = np.array([6, 50, 7])
    qsl = np.array([0, 6, 56, 63])
    rows = lh.final_rows(req_ids, {"a", "b"}, idx_mapping, num_computed, num_scheduled,
                         prompt_len, qsl)  # fmt: skip
    assert rows == {"a": 5}


def test_final_rows_decode_step_gives_nothing():
    rows = lh.final_rows(["a"], {"a"}, np.array([0]), np.array([10]), np.array([1]),
                         np.array([10]), np.array([0, 1]))  # fmt: skip
    assert rows == {}


def test_zc_rmsnorm_matches_formula_and_zero_weight_is_plain_rms():
    x = np.array([[3.0, 4.0]])
    rms = np.sqrt((9 + 16) / 2)
    assert np.allclose(lh.zc_rmsnorm(x, np.zeros(2), 0.0), x / rms)
    assert np.allclose(lh.zc_rmsnorm(x, np.array([1.0, -1.0]), 0.0), [[3 / rms * 2, 0.0]])


def test_pack_vector_roundtrip_and_fail_closed():
    v = np.array([3.0, 4.0], dtype=np.float32)
    out = types.SimpleNamespace(request_id="r", kv_transfer_params={lh.KEY: lh.pack(v)})
    assert np.allclose(lh.vector(out, 2), [0.6, 0.8])
    with pytest.raises(RuntimeError, match="no last hidden"):
        lh.vector(types.SimpleNamespace(request_id="r", kv_transfer_params=None))
    with pytest.raises(RuntimeError, match="bad"):
        lh.vector(out, 3)
    bad = types.SimpleNamespace(request_id="r", kv_transfer_params={lh.KEY: lh.pack([np.inf, 1])})
    with pytest.raises(RuntimeError, match="bad"):
        lh.vector(bad)
