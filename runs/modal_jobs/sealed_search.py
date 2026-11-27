# Sealed search run (D75, amended by D77), the open-model part, on Modal. For one split it writes
# every first-stage list (top 100 with scores) and every reranker score on every page read, with
# per-question timings per stage, into the split's folder (slim.eval.sealed_run.out_dir):
#   first.json.gz   {list: {qid: [[page, score] x 100]}}: bm25, bgem3, ft-b, ft-b.14, ft-b.15,
#                   bgem3-sparse, bgem3-mv, bgem3-m3all (BGE-M3's three modes, FlagEmbedding)
#   cands.json.gz   {reranker: {qid: [pages]}}: what each reranker read (union of top 50s)
#   rerank.json.gz  {"scores": {reranker: {qid: [[page, score]]}}, "ms": {...}, "n": {...}}
#   timing.json     per stage: page-encoding seconds and per-question query/score milliseconds
#   meta.json       commit, model ids, adapters, library versions, GPU, input SHA-256s
# Inputs from `sealed_run prep` and `sealed_run api` (corpus.jsonl, questions.jsonl,
# first-api.json.gz). Replay splits run only the three end-to-end stacks (D73).
# Run: uvx modal run runs/modal_jobs/sealed_search.py --split dev [--smoke 5]
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
sys.path.insert(0, str(ROOT / "src"))

ADAPTERS = ROOT / "data/processed/train_search/runs"
TAG_06B = "20261125-1255-de44580-06b"  # D70 / D75: MAKOR-Rerank seeds 0, 1, 2
RERANK_06B = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
EMBED = {"bgem3": "BAAI/bge-m3", "ft-b": "/emb/out/ft-b/model", "ft-b.14": "/emb/out/ft-b.14/model",
         "ft-b.15": "/emb/out/ft-b.15/model"}  # fmt: skip
# D77 addition: Dicta's Hebrew embedder, rerun after D65's setup bug: fp32, one page per batch,
# its 4,096-token limit, "query: " on queries (model card); fp16 / batches gave NaN vectors
DICTA = "dicta-il/neodictabert-bilingual-embed"
RUN_DICTA = False  # still NaN after the fix (D77, 2026-11-27): left out of the sealed run
OTHER_RR = {"bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3", "zerank-2": "zeroentropy/zerank-2"}
# D77 addition: listwise, so its scores depend on the list it reads; it reads each list itself
# ("jina-v3.5" the top 20, "jina-v3.5-50" the top 50), never the union
JINA = "jinaai/jina-reranker-v3.5"
TF = "transformers==5.23.0"  # the version of the D65 industry and 0.6B runs

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch", TF, "sentence-transformers>=5.4.1", "peft==0.22.0", "accelerate", "bm25s", "numpy"
    )  # fmt: skip
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s0/frac1.0/adapter", "/root/adapters/06b-s0")
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s1/frac1.0/adapter", "/root/adapters/06b-s1")
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s2/frac1.0/adapter", "/root/adapters/06b-s2")
)
image_m3 = (  # FlagEmbedding needs transformers < 5 (as runs/runpod/embed_dev.sh)
    modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "torch", "FlagEmbedding", "transformers>=4.44,<5", "numpy"
    )
)
app = modal.App("makor-sealed-search")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
emb_vol = modal.Volume.from_name("slim-embed-ft")
VOLS = {"/root/.cache/huggingface": hf_cache, "/emb": emb_vol}


def _top(ids, scores, k=100):
    import numpy as np

    s = np.asarray(scores, dtype=np.float32)
    return [[ids[j], float(s[j])] for j in np.argsort(-s)[:k]]


def _by_filing(corpus):
    out = {}
    for i, r in enumerate(corpus):
        out.setdefault(r["filing"], []).append(i)
    return out


@app.function(image=image_m3, gpu="L40S", timeout=3 * 3600, volumes=VOLS)
def m3(corpus: list[dict], qs: list[dict]) -> dict:
    """BGE-M3 sparse, multi-vector and the model card's 0.4/0.2/0.4 sum, per filing."""
    import torch
    from FlagEmbedding import BGEM3FlagModel

    m = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices=["cuda:0"])
    enc = dict(return_dense=True, return_sparse=True, return_colbert_vecs=True)
    lists = {k: {} for k in ("bgem3-sparse", "bgem3-mv", "bgem3-m3all")}
    ms, t_pages = {}, 0.0
    rows = _by_filing(corpus)
    for filing, idx in sorted(rows.items()):
        mine = [q for q in qs if q["filing"] == filing]
        if not mine:
            continue
        t0 = time.time()
        P = m.encode([corpus[i]["text"] for i in idx], batch_size=8, max_length=8192, **enc)
        t_pages += time.time() - t0
        ids = [corpus[i]["page_id"] for i in idx]
        for q in mine:
            t0 = time.time()
            Q = m.encode([q["question"]], batch_size=1, max_length=512, **enc)
            dense = torch.tensor(P["dense_vecs"] @ Q["dense_vecs"][0]).float()
            sparse = torch.tensor([m.compute_lexical_matching_score(Q["lexical_weights"][0], w)
                                   for w in P["lexical_weights"]]).float()  # fmt: skip
            mv = torch.tensor([float(m.colbert_score(Q["colbert_vecs"][0], v))
                               for v in P["colbert_vecs"]])  # fmt: skip
            allm = 0.4 * dense + 0.2 * sparse + 0.4 * mv
            for k, s in (("bgem3-sparse", sparse), ("bgem3-mv", mv), ("bgem3-m3all", allm)):
                lists[k][q["id"]] = _top(ids, s.tolist())
            ms[q["id"]] = round(1000 * (time.time() - t0), 1)
        print("m3", filing, len(idx), "pages", flush=True)
    return {"lists": lists, "timing": {"bgem3-m3/pages_s": round(t_pages, 1), "bgem3-m3/q_ms": ms}}


@app.function(image=image, gpu="L40S", timeout=8 * 3600, volumes=VOLS)
def main_job(corpus: list[dict], qs: list[dict], api_first: dict, e2e_only: bool) -> dict:
    import gc
    import os

    # Jina reads 50 pages in one pass; without this the L40S runs out of memory on fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import bm25s
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from slim.eval.sealed_run import E2E, STACK_LISTS, UNION_K, rrf
    from slim.eval.search_report import MAX_LEN, PRE, SUF, TASK
    from slim.eval.search_test import tokens

    rows = _by_filing(corpus)
    ids_all = [r["page_id"] for r in corpus]
    first, timing = {"bm25": {}}, {"bm25/q_ms": {}}
    for filing, idx in rows.items():  # BM25 per filing, as search_report
        mine = [q for q in qs if q["filing"] == filing]
        if not mine:
            continue
        r = bm25s.BM25()
        r.index([tokens(corpus[i]["text"]) for i in idx], show_progress=False)
        for q in mine:
            t0 = time.time()
            res, sc = r.retrieve([tokens(q["question"])], k=min(100, len(idx)), show_progress=False)
            first["bm25"][q["id"]] = [[corpus[idx[j]]["page_id"], float(s)]
                                      for j, s in zip(np.asarray(res)[0], np.asarray(sc)[0], strict=True)]  # fmt: skip  # noqa: E501
            timing["bm25/q_ms"][q["id"]] = round(1000 * (time.time() - t0), 2)
    embedders = ("bgem3", "ft-b") if e2e_only else tuple(EMBED)
    texts = [r["text"] for r in corpus]
    order = np.argsort([-len(t) for t in texts])  # longest first, so memory fails early
    if not e2e_only and RUN_DICTA:
        embedders += ("dicta",)
    for name in embedders:  # as embed_pages: fp16, 8,192 tokens, normalized
        dicta = name == "dicta"
        m = SentenceTransformer(DICTA if dicta else EMBED[name], device="cuda",
                                trust_remote_code=dicta,
                                model_kwargs={"torch_dtype": torch.float32 if dicta else torch.float16})  # fmt: skip  # noqa: E501
        m.max_seq_length = 4096 if dicta else 8192
        qp = "query: " if dicta else ""
        t0 = time.time()
        v = m.encode([texts[i] for i in order], batch_size=1 if dicta else 4,
                     normalize_embeddings=True, convert_to_numpy=True)  # fmt: skip
        P = np.empty_like(v)
        P[order] = v
        assert np.isfinite(P).all(), f"{name}: non-finite page vectors"
        timing[f"{name}/pages_s"] = round(time.time() - t0, 1)
        first[name], timing[f"{name}/q_ms"] = {}, {}
        for q in qs:  # one query at a time: the latency the agent's search sees
            t0 = time.time()
            qv = m.encode([qp + q["question"]], normalize_embeddings=True, convert_to_numpy=True)[0]
            c = rows[q["filing"]]
            first[name][q["id"]] = _top([ids_all[i] for i in c], P[c] @ qv)
            timing[f"{name}/q_ms"][q["id"]] = round(1000 * (time.time() - t0), 2)
        print(name, "ranked", len(qs), flush=True)
        del m
        torch.cuda.empty_cache()
    lists = first | api_first
    hyb = {e: {q["id"]: [p for p, _ in rrf(lists["bm25"][q["id"]], lists[e][q["id"]])][:UNION_K]
               for q in qs} for e in STACK_LISTS if e in lists}  # fmt: skip
    if e2e_only:  # D73 stacks: each reranker reads its own stack's top 20
        cands = {rr: {q["id"]: hyb[e][q["id"]][:20] for q in qs} for e, rr in E2E.values()}
    else:
        union = {q["id"]: list(dict.fromkeys(p for e in hyb for p in hyb[e][q["id"]])) for q in qs}
        own = {q["id"]: hyb["ft-b"][q["id"]] for q in qs}
        both = {q["id"]: list(dict.fromkeys(hyb["ft-b"][q["id"]] + hyb["gemini"][q["id"]]))
                for q in qs}  # fmt: skip
        cands = {f"06b-{s}": union for s in ("base", "s0", "s1", "s2")}
        cands |= {name: own for name in OTHER_RR} | {"cohere": both, "voyage": both}
        cands |= {"jina-v3.5": {q: v[:20] for q, v in own.items()}, "jina-v3.5-50": own}
    text = {r["page_id"]: r["text"] for r in corpus}
    scores, ms, n = {}, {}, {}
    for name in [c for c in cands if c not in ("cohere", "voyage")]:
        if name.startswith("06b"):  # the seq-cls 0.6B, LoRA merged, prompt as search_report
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(RERANK_06B, padding_side="left")
            model = AutoModelForSequenceClassification.from_pretrained(
                RERANK_06B, dtype=torch.bfloat16
            )
            model.config.pad_token_id = tok.pad_token_id
            if name != "06b-base":
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model, f"/root/adapters/{name}"
                ).merge_and_unload()
            model = model.cuda().eval()

            def cut(p, tok=tok):  # search_report.Search.cut: leave 256 tokens for the prompt
                ids = tok(text[p], add_special_tokens=False)["input_ids"]
                return text[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])

            def score(q, pids, tok=tok, model=model, cut=cut):
                head = f"{PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: "
                xs = sorted(((f"{head}{cut(p)}{SUF}", p) for p in pids), key=lambda z: len(z[0]))
                out = {}
                with torch.no_grad():
                    for i in range(0, len(xs), 8):
                        b = tok([x for x, _ in xs[i : i + 8]], padding=True, truncation=True,
                                max_length=MAX_LEN, return_tensors="pt").to("cuda")  # fmt: skip
                        s = model(**b).logits.float().view(-1).tolist()
                        out |= dict(zip([p for _, p in xs[i : i + 8]], s, strict=True))
                return [[p, out[p]] for p in pids]
        elif name.startswith("jina"):  # model card usage: model.rerank(query, documents)
            from transformers import AutoModel, AutoTokenizer

            model = AutoModel.from_pretrained(JINA, dtype="auto", trust_remote_code=True)
            model = model.cuda().eval()
            tok = AutoTokenizer.from_pretrained(JINA)

            def score(q, pids, model=model, tok=tok):
                def cut(p):  # the same per-page window as every other reranker
                    ids = tok(text[p], add_special_tokens=False)["input_ids"]
                    keep = MAX_LEN - 256
                    return text[p] if len(ids) <= keep else tok.decode(ids[:keep])

                with torch.no_grad():
                    res = model.rerank(q, [cut(p) for p in pids])
                return [[pids[r["index"]], float(r["relevance_score"])] for r in res]
        else:  # as runs/runpod/industry_open.py: CrossEncoder, the same 2,048-token window
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(OTHER_RR[name], device="cuda", max_length=MAX_LEN,
                                 model_kwargs={"dtype": torch.bfloat16})  # fmt: skip
            tok = model.tokenizer

            def score(q, pids, model=model, tok=tok):
                def cut(p):
                    ids = tok(text[p], add_special_tokens=False)["input_ids"]
                    return (
                        text[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])
                    )

                s = model.predict([(q, cut(p)) for p in pids], batch_size=8,
                                  show_progress_bar=False)  # fmt: skip
                return [[p, float(v)] for p, v in zip(pids, s, strict=True)]

        scores[name], ms[name], n[name] = {}, {}, {}
        for i, q in enumerate(qs):
            pids = cands[name][q["id"]]
            torch.cuda.synchronize()
            t0 = time.time()
            scores[name][q["id"]] = score(q["question"], pids)
            torch.cuda.synchronize()
            ms[name][q["id"]], n[name][q["id"]] = round(1000 * (time.time() - t0), 1), len(pids)
            if i % 100 == 0:
                print(name, i, len(qs), flush=True)
        del model, score  # the score closure holds the model too
        gc.collect()
        torch.cuda.empty_cache()
    import peft
    import sentence_transformers
    import transformers

    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "peft": peft.__version__, "gpu": torch.cuda.get_device_name()}  # fmt: skip
    return {"first": first, "cands": cands, "rerank": {"scores": scores, "ms": ms, "n": n},
            "timing": timing, "versions": versions}  # fmt: skip


@app.local_entrypoint()
def main(split: str = "dev", smoke: int = 0):
    from slim.eval.sealed_run import _dump, _jl, _load, out_dir

    d = out_dir(split)
    corpus, qs = _jl(d / "corpus.jsonl"), _jl(d / "questions.jsonl")
    if smoke:  # a few questions, only their filings' pages: checks the job end to end
        qs = qs[:smoke]
        corpus = [r for r in corpus if r["filing"] in {q["filing"] for q in qs}]
        d = d / "smoke"
        d.mkdir(parents=True, exist_ok=True)
    api_first = _load(out_dir(split) / "first-api.json.gz")
    api_first = {k: {q["id"]: v[q["id"]] for q in qs} for k, v in api_first.items()}
    e2e = split.endswith("-replay")
    handle = None if e2e else m3.spawn(corpus, qs)
    res = main_job.remote(corpus, qs, api_first, e2e)
    first, timing = res["first"], res["timing"]
    if handle:
        got = handle.get()
        first |= got["lists"]
        timing |= got["timing"]
    _dump(d / "first.json.gz", first)
    _dump(d / "cands.json.gz", res["cands"])
    _dump(d / "rerank.json.gz", res["rerank"])
    (d / "timing.json").write_text(json.dumps(timing))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "runs"], capture_output=True,
                           text=True).stdout.strip() != ""  # fmt: skip
    meta = {"split": split, "smoke": smoke, "commit": sha.strip(), "dirty": dirty,
            "date": time.strftime("%Y-%m-%d %H:%M"), "embedders": EMBED, "rerank_06b": RERANK_06B,
            "adapters": f"{TAG_06B}-s{{0,1,2}}", "other_rerankers": OTHER_RR | {"jina": JINA},
            "dicta": DICTA,
            "versions": res["versions"], "questions": len(qs), "pages": len(corpus),
            "inputs_sha256": {f: hashlib.sha256((out_dir(split) / f).read_bytes()).hexdigest()
                              for f in ("corpus.jsonl", "questions.jsonl", "first-api.json.gz")}}  # fmt: skip  # noqa: E501
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {d}: {len(first)} lists, {len(res['rerank']['scores'])} rerankers, "
          f"{len(qs)} questions")  # fmt: skip
