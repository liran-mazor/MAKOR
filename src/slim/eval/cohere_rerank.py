"""Cohere reranker arm for the search test (D49 follow-up): a closed commercial reference.

Same 45 dev questions and the same top-50 candidate pages (hybrid+ctx, same text) as the
Kaggle reranker runs, sent to Cohere's /v2/rerank. Output has the same shape, so
`search_test rerank` scores it. Dev only. Needs COHERE_API_KEY in .env (trial key: rate
limited, so calls are spaced out).

    uv run python -m slim.eval.cohere_rerank CANDS_JSONL [model ...]
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

from slim.data.context_lines import load_env
from slim.eval.search_test import PROC

URL = "https://api.cohere.com/v2/rerank"
MODELS = ("rerank-v3.5", "rerank-v4.0-pro", "rerank-v4.0-fast")
GAP = 6.5  # seconds between calls (trial keys allow ~10 rerank calls a minute)


def rerank(model: str, query: str, docs: list[str]) -> list[tuple[int, float]]:
    body = {"model": model, "query": query, "documents": docs, "top_n": len(docs)}
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['COHERE_API_KEY']}",
        },
    )
    for wait in (0, 20, 60, 120):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                res = json.loads(r.read())
            return [(x["index"], x["relevance_score"]) for x in res["results"]]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise RuntimeError(f"{e.code}: {e.read().decode()[:300]}") from None
    raise RuntimeError("rate limited 4 times")


def main(cands_path: str, *models: str) -> None:
    load_env()
    cands = [json.loads(line) for line in open(cands_path, encoding="utf-8")]
    for model in models or MODELS:
        out, t0 = {}, time.time()
        for q in cands:
            ids = [p for p, _ in q["cands"]]
            ranked = rerank(model, q["question"], [t for _, t in q["cands"]])
            out[q["qid"]] = [[ids[i], s] for i, s in ranked]
            time.sleep(GAP)
        f = PROC / "search_test" / "rerank" / f"cohere-{model}.json"
        f.write_text(json.dumps(out), encoding="utf-8")
        print(f"{f.name}: {len(out)} questions, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
