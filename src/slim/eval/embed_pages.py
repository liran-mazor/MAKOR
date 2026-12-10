"""Add page vectors for pages the trained embedder (D67, ft-b) has not encoded yet, e.g. D69's
new dev filings. Same text and settings as the ft-b dev encoding (runs/kaggle/embed-train):
load_pages(True)'s text, fp16, 8,192 tokens, normalized. Existing vectors are kept as they are.
Needs a GPU; runs on the harness pod before the job (runs/runpod/harness.sh).

    python -m slim.eval.embed_pages
"""

import json

import numpy as np

from slim.eval.search_report import EMBEDDERS, SEALED_VECS
from slim.eval.search_test import PROC, load_pages


def main(embed: str = "ft-b", sealed: bool = False, root=None, out=None) -> None:
    """sealed: the sealed test reports (D75), into their own folder, encoded from scratch.
    root + out: another load_pages root (the SFT teacher's stage) into its own folder."""
    import torch
    from sentence_transformers import SentenceTransformer

    model, d = EMBEDDERS[embed]
    d = out or (SEALED_VECS[embed] if sealed else d)
    d.mkdir(parents=True, exist_ok=True)
    new_dir = not (d / "ids.json").exists()
    ids = [] if new_dir else json.loads((d / "ids.json").read_text())
    vecs = np.zeros((0, 1024), np.float32) if new_dir else np.load(d / "pages_ctx.npy")
    have = set(ids)
    pages = load_pages(True, root or (PROC / "test" if sealed else PROC))
    rows = [(pid, t) for v in pages.values() for pid, t in v if pid not in have]
    print(f"{len(ids)} pages encoded, {len(rows)} to add", flush=True)
    if not rows:
        return
    m = SentenceTransformer(model, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = 8192
    texts = [t for _, t in rows]
    order = np.argsort([-len(t) for t in texts])
    v = m.encode([texts[i] for i in order], batch_size=4, normalize_embeddings=True,
                 convert_to_numpy=True)  # fmt: skip
    new = np.empty_like(v)
    new[order] = v
    assert np.isfinite(new).all(), "non-finite vectors"
    np.save(d / "pages_ctx.npy", np.concatenate([vecs, new.astype(vecs.dtype)]))
    (d / "ids.json").write_text(json.dumps(ids + [pid for pid, _ in rows]))
    print(f"added {len(rows)} -> {len(ids) + len(rows)} pages", flush=True)


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:2], sealed="--sealed" in sys.argv)  # embedder: ft-b (default) or bgem3
