"""Merge an SFT LoRA adapter (slim.train.sft) into its start model, in the start model's own
safetensors layout, so vLLM loads it like the instruct checkpoint (as chat_vector.merge_dirs).
W' = W + (alpha / r) * B @ A per targeted weight, in fp32, cast back to the weight's dtype. The
adapter's keys map onto the start model's keys by dropping PEFT's prefix and the lora_A/B suffix;
a key with no match is an error, never skipped.

    python -m slim.train.sft_merge START_DIR ADAPTER_DIR OUT_DIR
"""

import json
import shutil
import sys
from pathlib import Path

PREFIX = "base_model.model."


def lora_pairs(adapter: dict) -> dict:
    """{start-model key: (A, B)} from the adapter's tensors."""
    out = {}
    for k, a in adapter.items():
        if k.endswith(".lora_A.weight"):
            base = k[: -len(".lora_A.weight")]
            out[base.removeprefix(PREFIX) + ".weight"] = (a, adapter[base + ".lora_B.weight"])
    return out


def merge_tensors(weights: dict, pairs: dict, scale: float) -> int:
    """Add scale * B @ A into the matching weights in place; returns how many were merged."""
    n = 0
    for k, (a, b) in pairs.items():
        if k in weights:
            w = weights[k]
            weights[k] = (w.float() + scale * (b.float() @ a.float())).to(w.dtype)
            n += 1
    return n


def merge_dirs(start: Path, adapter: Path, out: Path) -> dict:
    from safetensors.torch import load_file, save_file

    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("modules_to_save"):
        raise ValueError("only plain LoRA is merged here")
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs = lora_pairs(load_file(adapter / "adapter_model.safetensors"))
    out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for shard in sorted(start.glob("*.safetensors")):
        w = load_file(shard)
        merged += merge_tensors(w, pairs, scale)
        save_file(w, out / shard.name, metadata={"format": "pt"})
    if merged != len(pairs):
        raise KeyError(f"merged {merged} of {len(pairs)} adapter weights")
    for p in start.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and not (out / p.name).exists():
            shutil.copy2(p, out / p.name)
    report = {"merged": merged, "scale": scale, "start": str(start), "adapter": str(adapter)}
    (out / "sft_merge.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    from slim.train.chat_vector import local

    start, adapter, out = sys.argv[1:4]
    print(merge_dirs(local(start), Path(adapter), Path(out)))


if __name__ == "__main__":
    main()
