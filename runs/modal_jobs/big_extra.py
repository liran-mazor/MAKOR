# Exploratory, added after the sealed look (2026-12-04, Liran): two more untrained baselines for
# paper 2, ported from runs/runpod/extra_baselines.py (never ran there) to Modal.
#   harrier-27b  microsoft/harrier-oss-v1-27b, dense: bf16, 8,192 tokens, the card's
#                "web_search_query" prompt on queries only (as harrier-0.6b in D65 / B2), the
#                card's Transformers path (left padding, last token, L2 norm; checked against
#                B2's sentence-transformers harrier-0.6b vectors: cos >= 0.9998), sealed
#                questions one at a time (as the sealed run's embedders)
#   qwen3-rr-8b  Qwen/Qwen3-Reranker-8B (official CausalLM repo) on the MAKOR-Embed hybrid top 20,
#                scored as the untrained 0.6B (06b-base): search_report PRE / TASK / SUF, page cut
#                at MAX_LEN - 256 tokens, MAX_LEN truncation, batches of 8 sorted by length;
#                score = logit("yes") - logit("no") at the last token (= the seq-cls logit)
#   check06b     official Qwen3-Reranker-0.6B through the same code on 30 dev B2 items, compared
#                locally with B2's cached seq-cls 0.6B scores (setup check)
# Restart-safe: every GPU call writes its result to the Modal volume "makor-big-extra" as it
# goes (rerankers every 50 questions, the embedder per page chunk) and skips work already there,
# so run it with --detach; `uvx modal volume get makor-big-extra / data/processed/extra_big/vol` and
# `uv run python -m slim.eval.big_extra assemble` puts the files where report() reads them.
# Each call has its own hard timeout (TIMEOUTS), so the spend is bounded by their sum.
# Inputs: `uv run --extra search python -m slim.eval.big_extra prep` (SEC top 20) plus
# data/processed/extra_runpod/in (B2 rows, held-out pages, sealed top 20).
# Run: uvx modal run --detach runs/modal_jobs/big_extra.py [--only rr|harrier]
import json
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data/processed"
HARRIER = "microsoft/harrier-oss-v1-27b"
RR8 = "Qwen/Qwen3-Reranker-8B"
RR06 = "Qwen/Qwen3-Reranker-0.6B"
WEB_Q = (  # harrier card, config_sentence_transformers.json "web_search_query"
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
GPU = "H100"
USD_S = 0.001192  # Modal H100 per second, modal.com/pricing, checked 2026-12-04
# Per-call hard timeouts (s), ~1.4-1.6x the smoke / first-run estimates (H100: harrier ~5,200
# page tokens/s, chunks ~2.8M tokens; 8B reranker ~1.2-1.5 s per 20-page list). Sum 11,600 s
# = $13.8 at most, inside what was left of the $22 cap after $7.4 spent before the restart.
TIMEOUTS = {"rr_sealed": 1100, "rr_b2": 1700, "rr_sec": 750, "emb_chunk": 850, "emb_q": 400}
N_CHUNKS = {"sealed": 2, "dev": 6, "held": 1}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "sentence-transformers>=5.4.1",
        "accelerate",
        "numpy",
        "bm25s",
        "huggingface_hub[hf_xet]",
    )  # fmt: skip
    .env({"PYTHONPATH": "/root/src", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
app = modal.App("makor-big-extra")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
outvol = modal.Volume.from_name("makor-big-extra", create_if_missing=True)
VOLS = {"/root/.cache/huggingface": hf_cache, "/out": outvol}
OUT = Path("/out")


def _versions() -> dict:
    import torch
    import transformers

    return {"torch": str(torch.__version__), "transformers": str(transformers.__version__),
            "gpu": torch.cuda.get_device_name()}  # fmt: skip


def _save(rel: str, obj) -> None:
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    if isinstance(obj, bytes):
        tmp.write_bytes(obj)
    else:
        tmp.write_text(json.dumps(obj))
    tmp.rename(p)
    outvol.commit()


def _load_harrier():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HARRIER, padding_side="left")
    model = AutoModel.from_pretrained(HARRIER, dtype=torch.bfloat16).cuda().eval()

    def encode(texts, prompt=False, batch_size=2):
        import numpy as np
        import torch.nn.functional as F

        pre = WEB_Q if prompt else ""
        vs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b = tok(
                    [pre + t for t in texts[i : i + batch_size]],
                    padding=True,
                    truncation=True,
                    max_length=8192,
                    return_tensors="pt",
                ).to("cuda")
                h = model(**b).last_hidden_state[:, -1].float()  # fmt: skip
                vs.append(F.normalize(h, p=2, dim=1).cpu().numpy())
        out = np.concatenate(vs)
        assert np.isfinite(out).all(), "non-finite vectors"
        return out

    return encode


def _npy(x) -> bytes:
    import io

    import numpy as np

    b = io.BytesIO()
    np.save(b, x.astype(np.float16))
    return b.getvalue()


@app.function(image=image, gpu=GPU, timeout=TIMEOUTS["emb_chunk"], volumes=VOLS, retries=0)
def embed_chunk(name: str, ids: list[str], texts: list[str]) -> dict:
    """One page chunk -> /out/harrier/<name>.npy (+ .ids.json), rows in `ids` order."""
    import numpy as np
    import torch

    outvol.reload()
    if (OUT / f"harrier/{name}.npy").exists():
        return {"name": name, "skipped": True}
    t_start = time.time()
    encode = _load_harrier()
    load_s = round(time.time() - t_start, 1)
    order = np.argsort([-len(t) for t in texts])  # longest first, so memory fails early
    v = encode([texts[i] for i in order])
    P = np.empty_like(v)
    P[order] = v
    _save(f"harrier/{name}.ids.json", ids)
    _save(f"harrier/{name}.npy", _npy(P))
    meta = {"name": name, "pages": len(ids), "load_s": load_s, "versions": _versions(),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "container_s": round(time.time() - t_start, 1)}  # fmt: skip
    _save(f"harrier/{name}.meta.json", meta)
    print("chunk", json.dumps(meta), flush=True)
    return meta


@app.function(image=image, gpu=GPU, timeout=TIMEOUTS["emb_q"], volumes=VOLS, retries=0)
def embed_queries(sealed_q: list[str], b2_q: list[str], sec_q: list[str]) -> dict:
    """Query vectors with the web_search_query prompt: sealed one at a time (with ms), B2 and
    SEC in batches of 16."""
    import numpy as np
    import torch

    outvol.reload()
    if (OUT / "harrier/q_sec.npy").exists():
        return {"skipped": True}
    t_start = time.time()
    encode = _load_harrier()
    ms, Q = [], []
    for t in sealed_q:
        torch.cuda.synchronize()
        t1 = time.time()
        Q.append(encode([t], prompt=True, batch_size=1)[0])
        torch.cuda.synchronize()
        ms.append(round(1000 * (time.time() - t1), 1))
    _save("harrier/q_sealed.npy", _npy(np.array(Q)))
    _save("harrier/q_ms_sealed.json", ms)
    _save("harrier/q_b2.npy", _npy(encode(b2_q, prompt=True, batch_size=16)))
    _save("harrier/q_sec.npy", _npy(encode(sec_q, prompt=True, batch_size=16)))
    meta = {"versions": _versions(), "container_s": round(time.time() - t_start, 1)}
    _save("harrier/q.meta.json", meta)
    return meta


@app.function(image=image, gpu=GPU, timeout=TIMEOUTS["rr_b2"], volumes=VOLS, retries=0)
def rerank(name: str, jobs: list[tuple[str, list[dict]]], text: dict) -> dict:
    """jobs [(repo, rows [{key, question, cands}])] -> /out/rr/<name>.json
    {"scores": {key: [[page, score], ...]}, "ms": {key: ms}}, checkpointed every 50 rows."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from slim.eval.search_report import MAX_LEN, PRE, SUF, TASK

    outvol.reload()
    t_start = time.time()
    metas = []
    for repo, rows in jobs:
        tag = name if repo == RR8 else f"{name}_{repo.split('-')[-1]}"
        path = OUT / f"rr/{tag}.json"
        done = json.loads(path.read_text()) if path.exists() else {"scores": {}, "ms": {}}
        todo = [r for r in rows if r["key"] not in done["scores"]]
        if not todo:
            continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()
        yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
        load_s = round(time.time() - t0, 1)

        def cut(p, tok=tok):  # search_report.Search.cut: leave 256 tokens for the prompt
            ids = tok(text[p], add_special_tokens=False)["input_ids"]
            return text[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])

        def score(q, pids, tok=tok, model=model, cut=cut, yes=yes, no=no):
            head = f"{PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: "
            xs = sorted(((f"{head}{cut(p)}{SUF}", p) for p in pids), key=lambda z: len(z[0]))
            out = {}
            with torch.no_grad():
                for i in range(0, len(xs), 8):
                    b = tok([x for x, _ in xs[i : i + 8]], padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors="pt").to("cuda")  # fmt: skip
                    lg = model(**b, logits_to_keep=1).logits[:, -1, :].float()
                    s = (lg[:, yes] - lg[:, no]).tolist()
                    out |= dict(zip([p for _, p in xs[i : i + 8]], s, strict=True))
            return [[p, out[p]] for p in pids]

        for i, r in enumerate(todo):
            torch.cuda.synchronize()
            t1 = time.time()
            done["scores"][r["key"]] = score(r["question"], r["cands"])
            torch.cuda.synchronize()
            done["ms"][r["key"]] = round(1000 * (time.time() - t1), 1)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                _save(f"rr/{tag}.json", done)
                print(repo, name, len(done["scores"]), "of", len(rows), flush=True)
        metas.append({"model": repo, "set": name, "max_len": MAX_LEN, "task": TASK,
                      "load_s": load_s, "scored_here": len(todo)})  # fmt: skip
        del model
        torch.cuda.empty_cache()
    meta = {"name": name, "runs": metas, "versions": _versions(),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "container_s": round(time.time() - t_start, 1)}  # fmt: skip
    _save(f"rr/{name}.meta.{int(time.time())}.json", meta)
    return meta


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8")]


def _chunks(rows: list[dict], k: int) -> list[list[dict]]:
    """Round-robin over pages sorted by length, so chunks carry about the same tokens."""
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["text"]))
    return [[rows[i] for i in order[j::k]] for j in range(k)]


@app.local_entrypoint()
def main(only: str = ""):
    inp_r = PROC / "extra_runpod/in"
    inp = PROC / "extra_big/in"
    sealed = PROC / "test/sealed_run"
    b2 = _jl(inp_r / "b2_qs.jsonl")
    sec = _jl(inp / "sec_qs.jsonl")
    dev = _jl(PROC / "sealed_run/dev/corpus.jsonl")
    held = _jl(inp_r / "held_corpus.jsonl")
    corpus = _jl(sealed / "corpus.jsonl")
    want = set(only.split(",")) if only else {"rr", "harrier"}
    hs = {}
    if "rr" in want:
        dev_text = {r["page_id"]: r["text"] for r in dev}
        held_text = {r["page_id"]: r["text"] for r in held}
        s_text = {r["page_id"]: r["text"] for r in corpus}
        sq = {q["id"]: q["question"] for q in _jl(sealed / "questions.jsonl")}
        cands = json.loads((inp_r / "sealed_cands.json").read_text())

        def keep(rows):
            return [{k: r[k] for k in ("key", "question", "cands")} for r in rows]

        check = keep([r for r in b2 if r["set"].startswith("dev")][::12][:30])
        jobs = {
            "sealed": ([(RR8, [{"key": q, "question": sq[q], "cands": c}
                               for q, c in cands.items()])], s_text),
            "b2": ([(RR8, keep(b2))], dev_text | held_text),
            "sec": ([(RR8, keep(sec)), (RR06, check)], dev_text),
        }  # fmt: skip
        for k, (js, text) in jobs.items():
            need = {p for _, rows in js for r in rows for p in r["cands"]}
            fn = rerank.with_options(timeout=TIMEOUTS[f"rr_{k}"], volumes=VOLS, retries=0)
            hs[f"rr_{k}"] = fn.spawn(k, js, {p: text[p] for p in need})
    if "harrier" in want:
        for part, rows in (("sealed", corpus), ("dev", dev), ("held", held)):
            for j, ch in enumerate(_chunks(rows, N_CHUNKS[part])):
                hs[f"emb_{part}{j}"] = embed_chunk.spawn(
                    f"{part}{j}", [r["page_id"] for r in ch], [r["text"] for r in ch]
                )
        hs["emb_q"] = embed_queries.spawn(
            [q["question"] for q in _jl(sealed / "questions.jsonl")],
            [r["question"] for r in b2],
            [r["question"] for r in sec],
        )
    print("spawned", list(hs), flush=True)
    for k, h in hs.items():
        try:
            print(k, json.dumps(h.get()), flush=True)
        except Exception as e:  # a timeout must not hide the other calls
            print("FAILED", k, repr(e), flush=True)
