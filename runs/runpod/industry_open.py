# D65 industry benchmark, open models, run on the pod by industry_open.sh (one model per call).
#   embed <name>: 504 held-out questions + 1,193 held-out pages (+ctx) -> /out/emb/<name>/held/
#   rerank <name>: each question's union of 2x2 candidate pages -> /out/rr/scores-<name>.json
# Usage follows each model card (query prompts, pooling); pages are cut at 8,192 tokens for
# embedders (as BGE-M3) and rerankers read the same text and 2,048-token window as ours.
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

D = Path("/app/data")
HELD = ("jerusalem", "ayalon", "meitav")
EMB = {  # name: (repo, how the query is marked, extra load kwargs)
    "harrier-27b": ("microsoft/harrier-oss-v1-27b", "prompt:web_search_query", {}),
    "harrier-0.6b": ("microsoft/harrier-oss-v1-0.6b", "prompt:web_search_query", {}),
    "nemotron-3-embed-8b": ("nvidia/Nemotron-3-Embed-8B-BF16", "encode_query", {}),
    "qwen3-emb-8b": ("Qwen/Qwen3-Embedding-8B", "prompt:query", {}),
    "dicta-neodictabert-embed": (
        "dicta-il/neodictabert-bilingual-embed",
        "text:query: ",
        {"trust_remote_code": True},
    ),  # fmt: skip
}
RR = {
    "zerank-2": "zeroentropy/zerank-2",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "qwen3-reranker-8b": "tomaarsen/Qwen3-Reranker-8B-seq-cls",
}


def held():
    qs = [json.loads(x) for x in open(D / "rerank_train_v2.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["held_out"]]
    rows = [json.loads(x) for x in open(D / "corpus.jsonl", encoding="utf-8")]
    pages = [(r["page_id"], f"{r['ctx']}\n{r['text']}") for r in rows
             if r["page_id"].split("_")[0] in HELD]  # fmt: skip
    return qs, pages


def embed(name):
    from sentence_transformers import SentenceTransformer

    repo, how, kw = EMB[name]
    qs, pages = held()
    padding = {"tokenizer_kwargs": {"padding_side": "left"}} if "qwen" in repo.lower() else {}
    m = SentenceTransformer(repo, device="cuda", model_kwargs={"dtype": torch.bfloat16}, **kw,
                            **padding)  # fmt: skip
    m.max_seq_length = 8192
    qt = [q["question"] for q in qs]
    order = np.argsort([-len(t) for _, t in pages])  # longest first, so memory fails early
    pt = [pages[i][1] for i in order]
    args = {"normalize_embeddings": True, "convert_to_numpy": True}
    t0 = time.time()
    if how == "encode_query":
        Q = m.encode_query(qt, batch_size=16, **args)
        P = m.encode_document(pt, batch_size=2, **args)
    elif how.startswith("prompt:"):
        Q = m.encode(qt, prompt_name=how[7:], batch_size=16, **args)
        P = m.encode(pt, batch_size=2, **args)
    else:
        Q = m.encode([how[5:] + t for t in qt], batch_size=16, **args)
        P = m.encode(pt, batch_size=2, **args)
    Pf = np.empty_like(P)
    Pf[order] = P
    out = Path(f"/out/emb/{name}/held")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "q.npy", Q.astype(np.float32))
    np.save(out / "pages_ctx.npy", Pf.astype(np.float32))
    (out / "ids.json").write_text(json.dumps([p for p, _ in pages]))
    (out / "qids.json").write_text(json.dumps([q["id"] for q in qs]))
    print(name, "embedded", len(qs), "questions", len(pages), "pages",
          round(time.time() - t0), "s", flush=True)  # fmt: skip


def rerank(name):
    sys.path.insert(0, "/app")
    import train_4b
    from sentence_transformers import CrossEncoder

    union = json.loads((D / "union_cands.json").read_text(encoding="utf-8"))
    text = json.loads((D / "pages.json").read_text(encoding="utf-8"))
    text |= json.loads((D / "union_pages.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q["question"] for q in held()[0]}
    L = train_4b.CFG["max_len"]
    qwen = name.startswith("qwen3")
    if qwen:  # seq-cls conversion: one string per pair, the same prompt as our trained rerankers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(RR[name], padding_side="left")
        m = AutoModelForSequenceClassification.from_pretrained(RR[name], dtype=torch.bfloat16)
        m = m.cuda().eval()
        m.config.pad_token_id = tok.pad_token_id
    else:
        m = CrossEncoder(RR[name], device="cuda", max_length=L,
                         model_kwargs={"dtype": torch.bfloat16})  # fmt: skip
        tok = m.tokenizer

    def cut(p):  # the page cut our rerankers use: leave 256 tokens for the question and prompt
        ids = tok(text[p], add_special_tokens=False)["input_ids"]
        return text[p] if len(ids) <= L - 256 else tok.decode(ids[: L - 256])

    def score(q, docs):
        if not qwen:
            return m.predict([(q, d) for d in docs], batch_size=8, show_progress_bar=False)
        s = []
        with torch.no_grad():
            for i in range(0, len(docs), 8):
                head = f"{train_4b.PRE}<Instruct>: {train_4b.TASK}\n<Query>: {q}\n<Document>: "
                x = [f"{head}{d}{train_4b.SUF}" for d in docs[i : i + 8]]
                b = tok(x, padding=True, truncation=True, max_length=L, return_tensors="pt")
                s += m(**b.to("cuda")).logits.float().view(-1).tolist()
        return s

    t0, out = time.time(), {}
    for i, (qid, q) in enumerate(qs.items(), 1):
        s = score(q, [cut(p) for p in union[qid]])
        out[qid] = [[p, float(v)] for p, v in zip(union[qid], s, strict=True)]
        if i % 50 == 0:
            print(name, i, "/", len(qs), round(time.time() - t0), "s", flush=True)
    Path("/out/rr").mkdir(parents=True, exist_ok=True)
    Path(f"/out/rr/scores-{name}.json").write_text(json.dumps(out))
    print(name, "reranked", len(out), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    {"embed": embed, "rerank": rerank}[sys.argv[1]](sys.argv[2])
