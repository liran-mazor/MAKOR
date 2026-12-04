"""Chat vector: put chat skills back on the continued-pretrained base (D83).

    merged = cpt + (instruct - base)        ("Chat Vector", arXiv 2310.04799)

Works on safetensors files, key by key, in the instruct checkpoint's layout (full
Qwen3_5ForConditionalGeneration: text model, vision tower, MTP head), one shard at a time.

Key handling (the choices a reviewer will ask about):
- In all three: the arithmetic, in fp32, cast back to the instruct dtype.
- In base and instruct but not in the CPT checkpoint (vision tower `model.visual.*`, MTP head
  `mtp.*`): CPT trains the text model only, so these equal base there, and
  cpt + (instruct - base) = instruct. The instruct tensor is taken as is. The MTP head was not
  adapted to the CPT trunk; it matters only for speculative decoding.
- Embeddings: Qwen3.5 base and instruct share one tokenizer (248,320 rows, checked here), and
  lm_head is tied to embed_tokens (no separate key). The paper leaves embeddings and lm_head out
  because its CPT model had an extended vocabulary, so rows did not line up. Here they line up,
  and the instruct diff on chat control-token rows is part of what carries chat skills, so the
  vector is applied to embeddings too. If a CPT run ever adds rows, the shared rows get the
  diff and the extra rows keep their CPT values (logged). Any other shape mismatch is an error.
- A CPT key missing from instruct or base is an error.

    python -m slim.train.chat_vector --cpt DIR --out DIR \
        [--base Qwen/Qwen3.5-4B-Base] [--instruct Qwen/Qwen3.5-4B]
"""

import argparse
import json
import shutil
from pathlib import Path

EMBED_KEYS = ("embed_tokens.weight", "lm_head.weight")


def merge_tensors(cpt: dict, base: dict, inst: dict, report: dict) -> dict:
    """merged = cpt + (inst - base) over the keys of `inst`; see the module doc for the rules."""

    out = {}
    for k, vi in inst.items():
        if k not in base:
            raise KeyError(f"{k} in instruct but not in base")
        vb = base[k]
        if vb.shape != vi.shape:
            raise ValueError(f"{k}: base {tuple(vb.shape)} vs instruct {tuple(vi.shape)}")
        if k not in cpt:
            out[k] = vi
            report["kept_instruct"].append(k)
            continue
        vc = cpt[k]
        diff = vi.float() - vb.float()
        if vc.shape == vi.shape:
            out[k] = (vc.float() + diff).to(vi.dtype)
            report["merged"] += 1
        elif k.endswith(EMBED_KEYS) and vc.shape[1:] == vi.shape[1:]:
            n = min(vc.shape[0], vi.shape[0])
            m = vc.float().clone()
            m[:n] += diff[:n]
            out[k] = m.to(vi.dtype)
            report["embed_rows_mismatch"][k] = [vc.shape[0], vi.shape[0]]
        else:
            raise ValueError(f"{k}: cpt {tuple(vc.shape)} vs instruct {tuple(vi.shape)}")
    extra = set(cpt) - set(inst)
    if extra:
        raise KeyError(f"cpt keys not in instruct: {sorted(extra)[:5]}")
    return out


def key_files(d: Path) -> dict[str, Path]:
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: d / f for k, f in wm.items()}
    from safetensors import safe_open

    f = d / "model.safetensors"
    with safe_open(f, "pt") as h:
        return dict.fromkeys(h.keys(), f)


def read(files: dict[str, Path], keys) -> dict:
    from safetensors import safe_open

    out, by_file = {}, {}
    for k in keys:
        if k in files:
            by_file.setdefault(files[k], []).append(k)
    for f, ks in by_file.items():
        with safe_open(f, "pt") as h:
            out |= {k: h.get_tensor(k) for k in ks}
    return out


def merge_dirs(cpt: Path, base: Path, inst: Path, out: Path) -> dict:
    """Write the merged checkpoint to `out` in the instruct layout, with the instruct's config,
    tokenizer and chat template."""
    from safetensors.torch import save_file

    fc, fb, fi = key_files(cpt), key_files(base), key_files(inst)
    report = {"merged": 0, "kept_instruct": [], "embed_rows_mismatch": {}}
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(set(fi.values()))
    seen = set()
    for shard in shards:
        keys = [k for k, f in fi.items() if f == shard]
        merged = merge_tensors(read(fc, keys), read(fb, keys), read(fi, keys), report)
        save_file(merged, out / shard.name, metadata={"format": "pt"})
        seen |= set(keys)
    extra = set(fc) - seen
    if extra:
        raise KeyError(f"cpt keys not in instruct: {sorted(extra)[:5]}")
    for p in inst.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and not (out / p.name).exists():
            shutil.copy2(p, out / p.name)
    report["kept_instruct_groups"] = sorted(
        {".".join(k.split(".")[:2]) for k in report.pop("kept_instruct")}
    )
    (out / "chat_vector.json").write_text(
        json.dumps(
            report
            | {
                "cpt": str(cpt),
                "base": str(base),
                "instruct": str(inst),
                "rule": "cpt + (instruct - base); arXiv 2310.04799",
            },
            indent=1,
        )
    )
    return report


def local(repo_or_dir: str) -> Path:
    p = Path(repo_or_dir)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_or_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B-Base")
    ap.add_argument("--instruct", default="Qwen/Qwen3.5-4B")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    base, inst = local(a.base), local(a.instruct)
    if (
        AutoTokenizer.from_pretrained(base).get_vocab()
        != AutoTokenizer.from_pretrained(inst).get_vocab()
    ):
        raise SystemExit("base and instruct vocabularies differ: rows would not line up")
    print(json.dumps(merge_dirs(Path(a.cpt), base, inst, Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
