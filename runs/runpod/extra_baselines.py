# Exploratory baselines added after the sealed look (2026-12-04), run on the pod by
# extra_baselines.sh; scoring is local (slim.eval.runpod_extra). Inputs in /app/in:
#   sealed_corpus.jsonl, sealed_questions.jsonl  the sealed run's corpus / questions (read, never
#                                                printed); sealed_cands.json  hybrid ft-b top 20
#   b2_qs.jsonl (key, set, id, filing, question, cands), held_corpus.jsonl, dev_corpus.jsonl
# Jobs (one per call), outputs under /out/{sealed,b2}:
#   harrier   microsoft/harrier-oss-v1-27b page + query vectors (fp16 .npy)
#   qwen8b    Qwen/Qwen3-Reranker-8B scores on each question's top 20
#   check06b  Qwen/Qwen3-Reranker-0.6B through the same code, 30 dev items (setup check)
#   hebsr     the Hebrew Semantic Retrieval 1st-place pipeline (their model.py), top 20 per question
import contextlib
import importlib.util
import io
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

IN, OUT = Path("/app/in"), Path("/out")


def jl(name):
    return [json.loads(x) for x in (IN / name).open(encoding="utf-8")]


def versions():
    import transformers

    v = {"torch": torch.__version__, "transformers": transformers.__version__,
         "gpu": torch.cuda.get_device_name()}  # fmt: skip
    try:
        import sentence_transformers

        v["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return v


def npy(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x.astype(np.float16))


def harrier():
    """As harrier-0.6b in industry_open.py / analyst_rank.py: bf16, 8,192 tokens, the card's
    web_search_query prompt on queries only, normalized; pages longest first."""
    from sentence_transformers import SentenceTransformer

    repo = "microsoft/harrier-oss-v1-27b"
    m = SentenceTransformer(repo, device="cuda", model_kwargs={"dtype": torch.bfloat16})
    m.max_seq_length = 8192
    args = {"normalize_embeddings": True, "convert_to_numpy": True}
    meta = {"model": repo, "dtype": "bfloat16", "max_seq_length": 8192,
            "query_prompt": "web_search_query", "versions": versions(), "pages_s": {}}  # fmt: skip

    def pages(rows, path, ids_path):
        texts = [r["text"] for r in rows]
        order = np.argsort([-len(t) for t in texts])
        t0 = time.time()
        v = m.encode([texts[i] for i in order], batch_size=2, **args)
        P = np.empty_like(v)
        P[order] = v
        assert np.isfinite(P).all(), path
        npy(path, P)
        ids_path.write_text(json.dumps([r["page_id"] for r in rows]))
        meta["pages_s"][path.parent.name + "/" + path.name] = round(time.time() - t0, 1)
        print("harrier", path, len(rows), "pages", meta["pages_s"], flush=True)

    sq = jl("sealed_questions.jsonl")
    (OUT / "sealed").mkdir(parents=True, exist_ok=True)
    pages(jl("sealed_corpus.jsonl"), OUT / "sealed/pages.npy", OUT / "sealed/ids.json")
    Q, ms = [], []
    for q in sq:  # one at a time, as the sealed run's open embedders
        torch.cuda.synchronize()
        t0 = time.time()
        Q.append(m.encode([q["question"]], prompt_name="web_search_query", **args)[0])
        torch.cuda.synchronize()
        ms.append(round(1000 * (time.time() - t0), 1))
    Q = np.array(Q)
    assert np.isfinite(Q).all()
    npy(OUT / "sealed/q.npy", Q)
    (OUT / "sealed/q_ms.json").write_text(json.dumps(ms))
    b2 = jl("b2_qs.jsonl")
    Qb = m.encode(
        [r["question"] for r in b2], prompt_name="web_search_query", batch_size=16, **args
    )
    assert np.isfinite(Qb).all()
    npy(OUT / "b2/q.npy", Qb)
    pages(jl("held_corpus.jsonl"), OUT / "b2/held_pages.npy", OUT / "b2/held_ids.json")
    pages(jl("dev_corpus.jsonl"), OUT / "b2/dev_pages.npy", OUT / "b2/dev_ids.json")
    (OUT / "harrier_meta.json").write_text(json.dumps(meta, indent=1))


def _qwen_scorer(repo):
    """The untrained 0.6B's scoring (sealed_search.main_job "06b-*"): search_report prompt and
    task, page cut at MAX_LEN - 256 tokens, MAX_LEN truncation, batches of 8 sorted by length.
    The official CausalLM checkpoint gives logit(yes) - logit(no) at the last token, which is the
    single logit of the seq-cls conversion the 0.6B runs used."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app/src")
    from slim.eval.search_report import MAX_LEN, PRE, SUF, TASK

    tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

    def score(q, pids, text):
        def cut(p):
            ids = tok(text[p], add_special_tokens=False)["input_ids"]
            return text[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])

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

    return score, {"model": repo, "max_len": MAX_LEN, "task": TASK, "versions": versions()}


def _texts(*names):
    t = {}
    for n in names:
        t |= {r["page_id"]: r["text"] for r in jl(n)}
    return t


def qwen8b():
    score, meta = _qwen_scorer("Qwen/Qwen3-Reranker-8B")
    sq = {q["id"]: q["question"] for q in jl("sealed_questions.jsonl")}
    cands = json.loads((IN / "sealed_cands.json").read_text())
    text = _texts("sealed_corpus.jsonl")
    res, ms = {}, {}
    for i, (qid, pids) in enumerate(cands.items()):
        torch.cuda.synchronize()
        t0 = time.time()
        res[qid] = score(sq[qid], pids, text)
        torch.cuda.synchronize()
        ms[qid] = round(1000 * (time.time() - t0), 1)
        if i % 100 == 0:
            print("qwen8b sealed", i, len(cands), flush=True)
    (OUT / "sealed").mkdir(parents=True, exist_ok=True)
    (OUT / "sealed/rr.json").write_text(json.dumps(res))
    (OUT / "sealed/rr_ms.json").write_text(json.dumps(ms))
    text = _texts("held_corpus.jsonl", "dev_corpus.jsonl")
    b2, res = jl("b2_qs.jsonl"), {}
    for i, r in enumerate(b2):
        res[r["key"]] = score(r["question"], r["cands"], text)
        if i % 100 == 0:
            print("qwen8b b2", i, len(b2), flush=True)
    (OUT / "b2").mkdir(parents=True, exist_ok=True)
    (OUT / "b2/rr.json").write_text(json.dumps(res))
    (OUT / "qwen8b_meta.json").write_text(json.dumps(meta, indent=1))


def check06b():
    score, _ = _qwen_scorer("Qwen/Qwen3-Reranker-0.6B")
    text = _texts("dev_corpus.jsonl")
    rows = [r for r in jl("b2_qs.jsonl") if r["set"].startswith("dev")][::12][:30]
    res = {r["key"]: score(r["question"], r["cands"], text) for r in rows}
    (OUT / "check06b.json").write_text(json.dumps(res))
    print("check06b scored", len(res), flush=True)


def hebsr():
    """Their model.py as published: preprocess() once (loads the 7 models, indexes the first
    report), then each report is indexed with preprocess()'s own steps and every question of
    that report goes through predict(). Their 1.85 s per-query rerank budget is turned off."""
    from huggingface_hub import snapshot_download

    repo = "HebArabNlpProject/Semantic-Retrieval-1st-place"
    root = Path(snapshot_download(repo, local_dir="/app/hebsr"))
    sha = __import__("huggingface_hub").HfApi().model_info(repo).sha
    import os

    os.environ.pop("HF_TOKEN", None)  # their code needs no token (it runs offline)
    spec = importlib.util.spec_from_file_location("hebsr_model", root / "victord/sub19/model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.time = types.SimpleNamespace(time=lambda: 0.0)  # budget off: the clock never advances

    def index(rows):
        ids, passages = [r["page_id"] for r in rows], [r["text"] for r in rows]
        if m.retrievers is None:
            m.preprocess({i: {"passage": t} for i, t in zip(ids, passages, strict=True)})
            return
        for ret in m.retrievers:  # preprocess()'s per-corpus steps, models already loaded
            ret.corpus_embeddings = None
            ret.corpus_embeddings, ret.corpus_ids, ret.id2idx = ret.prepare_corpus(
                passages, ids, batch_size=32
            )
        m.corpus_texts = dict(zip(ids, passages, strict=True))
        m.reranker.prepare_corpus(passages, ids)
        m.retrieverBM5 = m.BM25sRetriever(passages, ids)
        torch.cuda.empty_cache()

    meta = {"repo": repo, "revision": sha, "versions": versions(), "budget": "off",
            "errors": 0, "index_s": 0.0}  # fmt: skip

    def run(corpus, qs, key):
        by = {}
        for r in corpus:
            by.setdefault(r["filing"], []).append(r)
        out, ms = {}, {}
        for f in sorted({q["filing"] for q in qs}):
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                index(by[f])
            meta["index_s"] += time.time() - t0
            for q in [q for q in qs if q["filing"] == f]:
                buf = io.StringIO()
                torch.cuda.synchronize()
                t0 = time.time()
                with contextlib.redirect_stdout(buf):
                    res = m.predict({"query": q["question"]}, None)
                torch.cuda.synchronize()
                if "Error in prediction" in buf.getvalue() or len(res) < 10:
                    meta["errors"] += 1
                out[q[key]] = [[r["paragraph_uuid"], r["score"]] for r in res]
                ms[q[key]] = round(1000 * (time.time() - t0), 1)
            print("hebsr", f, len(by[f]), "pages", len(out), "done", flush=True)
        return out, ms

    for part, corpus, qs, key in (
        ("sealed", jl("sealed_corpus.jsonl"), jl("sealed_questions.jsonl"), "id"),
        ("b2", jl("held_corpus.jsonl") + jl("dev_corpus.jsonl"), jl("b2_qs.jsonl"), "key"),
    ):
        ranked, ms = run(corpus, qs, key)
        (OUT / part).mkdir(parents=True, exist_ok=True)
        (OUT / part / "hebsr.json").write_text(json.dumps({"ranked": ranked, "ms": ms}))
    meta["index_s"] = round(meta["index_s"], 1)
    (OUT / "hebsr_meta.json").write_text(json.dumps(meta, indent=1))
    print("hebsr errors", meta["errors"], flush=True)


if __name__ == "__main__":
    {"harrier": harrier, "qwen8b": qwen8b, "check06b": check06b, "hebsr": hebsr}[sys.argv[1]]()
