"""Amazon Titan Text Embeddings V2 (Bedrock), off the shelf, on the 504 held-out questions.

Same pages (+ctx text, train_search/kaggle/corpus.jsonl), same per-filing search, same
recall@k and BM25 fusion as the D63/D65 embedder checks, so it sits beside BGE-M3 and the
fine-tuned run b. Vectors go to search_test/embed_out/titan-v2/held/ in the kernel layout.
Pages over Titan's 50,000-character input limit are cut (none expected). Needs AWS keys in .env.

    uv run --extra aws python -m slim.eval.titan_embed
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from slim.eval.embed_compare import corpus_pages, dense, held_questions, recall, vectors
from slim.eval.search_test import PROC, bm25_rank, bootstrap, rrf
from slim.eval.track import load_env

MODEL = "amazon.titan-embed-text-v2:0"
HELD = ("jerusalem", "ayalon", "meitav")
OUT = PROC / "search_test" / "embed_out" / "titan-v2" / "held"
CORPUS = PROC / "train_search" / "kaggle" / "corpus.jsonl"


def embed(texts: list[str]) -> np.ndarray:
    import boto3
    from botocore.config import Config

    retry = Config(retries={"max_attempts": 20, "mode": "adaptive"})  # new accounts are throttled
    br = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"], config=retry)

    def one(t: str) -> list[float]:
        body = json.dumps({"inputText": t[:50000], "dimensions": 1024, "normalize": True})
        r = br.invoke_model(modelId=MODEL, body=body)
        return json.loads(r["body"].read())["embedding"]

    with ThreadPoolExecutor(2) as ex:
        return np.array(list(ex.map(one, texts)), dtype=np.float32)


def main() -> None:
    load_env()
    qs = held_questions()
    pages = corpus_pages(CORPUS)
    held_pages = [(pid, t) for f, v in pages.items() if f.split("_")[0] in HELD for pid, t in v]
    if not (OUT / "pages_ctx.npy").exists():
        OUT.mkdir(parents=True, exist_ok=True)
        Q = embed([q["question"] for q in qs])
        P = embed([t for _, t in held_pages])
        np.save(OUT / "q.npy", Q)
        np.save(OUT / "pages_ctx.npy", P)
        (OUT / "ids.json").write_text(json.dumps([pid for pid, _ in held_pages]))
        (OUT / "qids.json").write_text(json.dumps([q["id"] for q in qs]))
        print(f"embedded {len(qs)} questions, {len(held_pages)} pages")
    bm25 = bm25_rank(pages, qs, 100)
    res = {}
    for name in ("titan-v2", "ft-b"):
        alone = dense(*vectors(PROC / "search_test" / "embed_out" / name / "held", qs), qs)
        res[name] = {"alone": alone, "hybrid": rrf(bm25, alone, k=100)}
        for mode, r in res[name].items():
            print(name, mode, recall(r, qs))
    base = json.loads((PROC / "train_search" / "hybrid+ctx.json").read_text(encoding="utf-8"))
    print("bge-m3 hybrid (today)", recall(base, qs))
    for k in (10, 20):
        for mode in ("alone", "hybrid"):
            d, ci = bootstrap(res["titan-v2"][mode], res["ft-b"][mode], qs, k)
            print(f"ft-b - titan, {mode}, r@{k}: {d}, CI {ci}")
        d, ci = bootstrap(base, res["titan-v2"]["hybrid"], qs, k)
        print(f"titan hybrid - bge-m3 hybrid, r@{k}: {d}, CI {ci}")


if __name__ == "__main__":
    main()
