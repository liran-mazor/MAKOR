import json

import pytest
import torch

from slim.train.sft_merge import lora_pairs, merge_dirs, merge_tensors


def test_merge_matches_peft_formula():
    torch.manual_seed(0)
    w = torch.randn(6, 4).to(torch.bfloat16)
    a, b = torch.randn(2, 4), torch.randn(6, 2)
    ad = {"base_model.model.model.x.lora_A.weight": a, "base_model.model.model.x.lora_B.weight": b}
    weights = {"model.x.weight": w.clone(), "model.y.weight": torch.ones(2)}
    assert merge_tensors(weights, lora_pairs(ad), 0.5) == 1
    want = (w.float() + 0.5 * b @ a).to(torch.bfloat16)
    assert torch.equal(weights["model.x.weight"], want)
    assert torch.equal(weights["model.y.weight"], torch.ones(2))


def test_unmatched_adapter_key_fails(tmp_path):
    from safetensors.torch import save_file

    start, ad = tmp_path / "start", tmp_path / "ad"
    start.mkdir(), ad.mkdir()
    save_file({"model.x.weight": torch.zeros(3, 2)}, start / "model.safetensors")
    (start / "config.json").write_text("{}")
    save_file({"base_model.model.model.z.lora_A.weight": torch.zeros(1, 2),
               "base_model.model.model.z.lora_B.weight": torch.zeros(3, 1)},
              ad / "adapter_model.safetensors")  # fmt: skip
    (ad / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1}))
    with pytest.raises(KeyError):
        merge_dirs(start, ad, tmp_path / "out")
