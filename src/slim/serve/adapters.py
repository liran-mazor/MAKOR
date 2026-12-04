"""LoRA adapters for vLLM, and the canary that refuses an engine whose adapters do nothing.

A PEFT adapter saved from `AutoModel` (Qwen3_5Model) has keys `base_model.model.language_model.*`;
the HF checkpoint and vLLM's weight mapper expect `base_model.model.model.language_model.*`.
vLLM loads the unrenamed adapter without error as a no-op (oneengine PoC, 2026-12-03: output
equal to the base at cos 0.9999998). `vllm_adapter` renames the keys and lists target modules by
name; `canary` is the fail-closed check run at every engine start.
"""

import json
from pathlib import Path

import numpy as np

SAVED = "base_model.model.language_model."
EXPECTED = "base_model.model.model.language_model."
CANARY_MAX_COS = 0.999  # an adapter must move the canary vector below this cosine vs the base


def rename_keys(keys: list[str]) -> dict[str, str]:
    """old -> new key for every adapter tensor; keys already in vLLM form are kept."""
    return {k: EXPECTED + k[len(SAVED) :] if k.startswith(SAVED) else k for k in keys}


def target_modules(keys: list[str]) -> list[str]:
    """Module names (q_proj, in_proj_qkv, ...) of the LoRA tensors, for a name-list config."""
    return sorted({k.split(".lora_")[0].rsplit(".", 1)[1] for k in keys if ".lora_" in k})


def vllm_adapter(src: str | Path, dst: str | Path) -> Path:
    """Write a vLLM-loadable copy of the PEFT adapter at src: renamed keys, same tensors."""
    from safetensors.torch import load_file, save_file

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    sd = load_file(src / "adapter_model.safetensors")
    new = rename_keys(list(sd))
    save_file({new[k]: v for k, v in sd.items()}, dst / "adapter_model.safetensors")
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["target_modules"] = target_modules(list(new.values()))
    (dst / "adapter_config.json").write_text(json.dumps(cfg))
    return dst


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def canary(base: np.ndarray, with_lora: dict[str, np.ndarray],
           max_cos: float = CANARY_MAX_COS) -> dict[str, dict]:  # fmt: skip
    """Per adapter: the canary vector with the adapter vs without. An adapter passes only if
    it moves the vector (cos < max_cos) and the vector is finite. Raises if any adapter fails,
    so the engine never serves a silent no-op adapter."""
    res = {}
    for name, v in with_lora.items():
        ok = bool(np.isfinite(v).all())
        c = cosine(base, v) if ok else float("nan")
        res[name] = {"cos_vs_base": c, "changed": ok and c < max_cos}
    bad = [n for n, r in res.items() if not r["changed"]]
    if bad or not with_lora:
        raise RuntimeError(f"LoRA canary failed (adapter output equals the base): {bad or 'none'}"
                           f" {res}")  # fmt: skip
    return res
