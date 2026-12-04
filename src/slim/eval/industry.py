"""D65 industry benchmark: commercial and open embedders and rerankers on the 504 held-out
questions, next to MAKOR-Embed (our trained BGE-M3, run b) and MAKOR-Rerank (our trained 0.6B
reranker).

Embedders write vectors to search_test/embed_out/<name>/held/ in the kernel layout (same +ctx
pages as titan_embed). Rerankers score each question's union of candidate pages once
(stage2/grid/union_cands.json, same page text as our rerankers) into stage2/grid/scores-<name>.json;
each list is then re-sorted by those scores, as in grid_report.

    uv run python -m slim.eval.industry embed gemini-embedding-2
    uv run python -m slim.eval.industry embed embed-v5.0-pro
    uv run python -m slim.eval.industry rerank rerank-v5.0-pro
    uv run python -m slim.eval.industry report
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from slim.eval.embed_compare import corpus_pages, dense, held_questions, vectors
from slim.eval.search_test import PROC, bm25_rank, rrf
from slim.eval.track import load_env

HELD = ("jerusalem", "ayalon", "meitav")
OUT = PROC / "search_test" / "embed_out"
GRID = PROC / "stage2" / "grid"
CORPUS = PROC / "train_search" / "kaggle" / "corpus.jsonl"
TOO_BIG = {"qwen3-emb-8b", "nemotron-3-embed-8b", "qwen3-reranker-8b"}  # 8B: not size-comparable
TOO_BIG |= {"dicta-neodictabert-embed"}  # dropped (Liran): broken run, NaN vectors


def _post(url: str, body: dict, headers: dict) -> dict:
    h = headers | {"Content-Type": "application/json"}
    req = urllib.request.Request(url, json.dumps(body).encode(), h)
    last = ""
    for wait in (0, 5, 20, 60, 120, 240, 300, 600):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = f"{e.code}: {e.read().decode()[:400]}"
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(last) from None
            print("retry", last[:200], flush=True)
        except (urllib.error.URLError, TimeoutError):
            pass
    raise RuntimeError(f"{url}: gave up after retries; {last}")


def _gemini(model: str, texts: list[str], query: bool) -> list[list[float]]:
    """Batches of 20, one at a time: the free tier throttles parallel single calls."""
    task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    key = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    out = []
    for i in range(0, len(texts), 20):
        reqs = [{"model": f"models/{model}", "content": {"parts": [{"text": t}]}, "taskType": task}
                for t in texts[i : i + 20]]  # fmt: skip
        out += [e["values"] for e in _post(url, {"requests": reqs}, key)["embeddings"]]
        print(f"{model}: {len(out)}/{len(texts)}", flush=True)
    return out


def _cohere(model: str, texts: list[str], query: bool) -> list[list[float]]:
    key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
    out = []
    for i in range(0, len(texts), 16):
        kind = "search_query" if query else "search_document"
        body = {"model": model, "texts": texts[i : i + 16], "embedding_types": ["float"]}
        body |= {"input_type": kind, "truncate": "END"}
        out += _post("https://api.cohere.com/v2/embed", body, key)["embeddings"]["float"]
    return out


def _openai(model: str, texts: list[str], query: bool) -> list[list[float]]:
    """No query/document types; pages cut to 12k chars to stay under the 8,192-token input cap."""
    key = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    out = []
    for i in range(0, len(texts), 32):
        batch = [t[:12000] for t in texts[i : i + 32]]
        while True:
            try:
                res = _post("https://api.openai.com/v1/embeddings", {"model": model,
                            "input": batch}, key)  # fmt: skip
                break
            except RuntimeError as e:  # dense pages pass 8,192 tokens at 12k chars: cut that one
                m = re.search(r"input\[(\d+)\]': maximum input length", str(e))
                if not m:
                    raise
                j = int(m.group(1))
                batch[j] = batch[j][: int(len(batch[j]) * 0.8)]
        out += [e["embedding"] for e in res["data"]]
    return out


def _voyage(model: str, texts: list[str], query: bool) -> list[list[float]]:
    """Voyage (D77 addition): query/document input types, the API truncates long pages."""
    key = {"Authorization": f"Bearer {os.environ['VOYAGE_API_KEY']}"}
    out = []
    for i in range(0, len(texts), 32):  # 32 pages stay under voyage-4-large's 120K per call
        body = {"model": model, "input": texts[i : i + 32], "truncation": True,
                "input_type": "query" if query else "document"}  # fmt: skip
        res = _post("https://api.voyageai.com/v1/embeddings", body, key)["data"]
        out += [e["embedding"] for e in sorted(res, key=lambda e: e["index"])]
    return out


def embed(model: str) -> None:
    load_env()
    qs = held_questions()
    pages = corpus_pages(CORPUS)
    held = [(pid, t) for f, v in pages.items() if f.split("_")[0] in HELD for pid, t in v]
    fn = (
        _gemini if model.startswith("gemini") else _openai if model.startswith("text-") else _cohere
    )
    d = OUT / model / "held"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Q = np.array(fn(model, [q["question"] for q in qs], True), dtype=np.float32)
    P = np.array(fn(model, [t for _, t in held], False), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    np.save(d / "q.npy", Q)
    np.save(d / "pages_ctx.npy", P)
    (d / "ids.json").write_text(json.dumps([pid for pid, _ in held]))
    (d / "qids.json").write_text(json.dumps([q["id"] for q in qs]))
    print(f"{model}: {len(qs)} questions, {len(held)} pages, {time.time() - t0:.0f} s")


def embed_dev(model: str = "gemini-embedding-2") -> None:
    """D73: every searchable dev page (load_pages(True), the text MAKOR-Embed's dev vectors use)
    for the commercial end-to-end arm. Resumable: saves every 400 pages."""
    from slim.eval.search_test import load_pages

    load_env()
    rows = [(pid, t) for v in load_pages(True).values() for pid, t in v]
    d = OUT / model / "dev"
    d.mkdir(parents=True, exist_ok=True)
    part = d / "partial.json"
    done = json.loads(part.read_text()) if part.exists() else {}
    todo = [(p, t) for p, t in rows if p not in done]
    for i in range(0, len(todo), 400):
        chunk = todo[i : i + 400]
        for (pid, _), v in zip(chunk, _gemini(model, [t for _, t in chunk], False), strict=True):
            done[pid] = v
        part.write_text(json.dumps(done))
    P = np.array([done[p] for p, _ in rows], dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    np.save(d / "pages_ctx.npy", P)
    (d / "ids.json").write_text(json.dumps([p for p, _ in rows]))
    part.unlink()
    print(f"{model}: {len(rows)} dev pages")


def rerank(model: str) -> None:
    load_env()
    union = json.loads((GRID / "union_cands.json").read_text(encoding="utf-8"))
    text = json.loads((PROC / "train_search/modal/pages.json").read_text(encoding="utf-8"))
    text |= json.loads((GRID / "union_pages.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q["question"] for q in held_questions()}
    key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
    path = GRID / f"scores-{model}.json"
    out = json.loads(path.read_text()) if path.exists() else {}  # resumable

    def one(qid: str) -> tuple[str, list]:
        ids = union[qid]
        docs = [text[p] for p in ids]
        body = {"model": model, "query": qs[qid], "documents": docs, "top_n": len(ids)}
        res = _post("https://api.cohere.com/v2/rerank", body, key)["results"]
        return qid, [[ids[r["index"]], r["relevance_score"]] for r in res]

    todo = [q for q in qs if q not in out]
    with ThreadPoolExecutor(4) as ex:
        for i, (qid, s) in enumerate(ex.map(one, todo), 1):
            out[qid] = s
            if i % 50 == 0 or i == len(todo):
                path.write_text(json.dumps(out), encoding="utf-8")
                print(f"{model}: {len(out)}/{len(qs)}", flush=True)


VOYAGE_USD = {"voyage-4-large": 0.12, "rerank-3": 0.05}  # $/M tokens, docs.voyageai.com 2026-12-04
VOYAGE_CAP = 2.0  # $ cap for the held-out Voyage fill-in (Liran, 2026-12-04)


def voyage_held() -> None:
    """Voyage on the 504 held-out questions, as its dev / sealed runs (D77), so the paper 2
    leaderboard has no held-out blank: voyage-4-large embeds the held-out +ctx pages and the
    questions (query / document input types, API truncation), and rerank-3 scores each
    question's MAKOR-Embed hybrid top 20 (ft-b@20, the list every held-out reranker reads),
    full page text, truncation on. Billed tokens are counted; stops before passing VOYAGE_CAP
    (as if no free tokens were left). Writes embed_out/voyage-4-large/held/ and
    stage2/grid/scores-rerank-3.json; resumable."""
    from slim.eval.stage2 import _grid_lists

    load_env()
    key = {"Authorization": f"Bearer {os.environ['VOYAGE_API_KEY']}"}
    qs = held_questions()
    log = GRID / "voyage_held_usage.json"
    used = json.loads(log.read_text()) if log.exists() else {"voyage-4-large": 0, "rerank-3": 0}

    def spend() -> float:
        return sum(VOYAGE_USD[m] * n / 1e6 for m, n in used.items())

    def call(url: str, body: dict, model: str) -> dict:
        if spend() > VOYAGE_CAP:
            raise SystemExit(f"Voyage spend ${spend():.2f} passed the ${VOYAGE_CAP} cap; stopped")
        res = _post(url, body, key)
        used[model] += res["usage"]["total_tokens"]
        log.write_text(json.dumps(used))
        return res

    d = OUT / "voyage-4-large" / "held"
    if not (d / "pages_ctx.npy").exists():
        pages = corpus_pages(CORPUS)
        held = [(pid, t) for f, v in pages.items() if f.split("_")[0] in HELD for pid, t in v]

        def emb(texts: list[str], query: bool) -> np.ndarray:
            out = []
            for i in range(0, len(texts), 32):  # 32 pages stay under 120K tokens per call
                kind = "query" if query else "document"
                body = {"model": "voyage-4-large", "input": texts[i : i + 32],
                        "truncation": True, "input_type": kind}  # fmt: skip
                res = call("https://api.voyageai.com/v1/embeddings", body, "voyage-4-large")
                out += [e["embedding"] for e in sorted(res["data"], key=lambda e: e["index"])]
            x = np.array(out, dtype=np.float32)
            return x / np.linalg.norm(x, axis=1, keepdims=True)

        Q = emb([q["question"] for q in qs], True)
        P = emb([t for _, t in held], False)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "q.npy", Q)
        np.save(d / "pages_ctx.npy", P)
        (d / "ids.json").write_text(json.dumps([pid for pid, _ in held]))
        (d / "qids.json").write_text(json.dumps([q["id"] for q in qs]))
        print(f"voyage-4-large: {len(qs)} questions, {len(held)} pages; ${spend():.3f}")
    _, lists = _grid_lists()
    top = lists["ft-b@20"]
    text = json.loads((PROC / "train_search/modal/pages.json").read_text(encoding="utf-8"))
    text |= json.loads((GRID / "union_pages.json").read_text(encoding="utf-8"))
    qtext = {q["id"]: q["question"] for q in qs}
    path = GRID / "scores-rerank-3.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for i, qid in enumerate([q for q in top if q not in out], 1):
        ids = top[qid]
        body = {"model": "rerank-3", "query": qtext[qid], "documents": [text[p] for p in ids],
                "truncation": True}  # fmt: skip
        res = call("https://api.voyageai.com/v1/rerank", body, "rerank-3")
        out[qid] = [[ids[r["index"]], r["relevance_score"]] for r in res["data"]]
        if i % 50 == 0:
            path.write_text(json.dumps(out), encoding="utf-8")
            print(f"rerank-3: {len(out)}/{len(top)}; ${spend():.3f}", flush=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"rerank-3: {len(out)} questions; tokens {used}; at list price ${spend():.3f}")


def report() -> None:
    from slim.eval.stage2 import _grid_lists

    qs = held_questions()
    ng = np.array([len(q["gold"]) for q in qs])
    rng = np.random.default_rng(0).integers(0, len(qs), (10000, len(qs)))

    def hits(rankings: list[dict], k: int) -> np.ndarray:
        h = [[sum(g in r[q["id"]][:k] for g in q["gold"]) for q in qs] for r in rankings]
        return np.mean(h, 0)

    def vs(ours: np.ndarray, other: np.ndarray) -> str:
        d = (ours[rng].sum(1) - other[rng].sum(1)) / ng[rng].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return f"{(ours.sum() - other.sum()) / ng.sum():+.3f} ({lo:+.3f} – {hi:+.3f})"

    bm25 = bm25_rank(corpus_pages(CORPUS), qs, 100)
    ours = [dense(*vectors(OUT / r / "held", qs), qs) for r in ("ft-b", "ft-b.14", "ft-b.15")]
    res: dict[str, dict] = {"embedders": {}, "rerankers": {}}
    print("EMBEDDERS (alone; ours = run b, 3 seeds)   r@10  r@20   ours − it, r@10 (CI)")
    o10, o20 = hits(ours, 10), hits(ours, 20)
    print(f"{'MAKOR-Embed':38} {o10.sum() / ng.sum():.3f} {o20.sum() / ng.sum():.3f}")
    d = PROC / "train_search" / "bgem3"  # untrained BGE-M3: its training-time vectors
    allq = [json.loads(x) for x in (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")]
    keep = [i for i, q in enumerate(allq) if q["held_out"]]
    assert [allq[i]["id"] for i in keep] == [q["id"] for q in qs]
    base = (json.loads((d / "ids.json").read_text()), np.load(d / "pages_ctx.npy"),
            np.load(d / "q.npy")[keep])  # fmt: skip
    names = sorted(p.parent.parent.name for p in OUT.glob("*/held/pages_ctx.npy"))
    for name in ["bge-m3 (untrained)"] + names:
        if name.startswith("ft-") or name in TOO_BIG:
            continue
        r = dense(*(base if name.startswith("bge-m3") else vectors(OUT / name / "held", qs)), qs)
        h10, h20 = hits([r], 10), hits([r], 20)
        hy = hits([rrf(bm25, r, k=100)], 10)
        n = ng.sum()
        row = {"r@10": h10.sum() / n, "r@20": h20.sum() / n, "hybrid_r@10": hy.sum() / n}
        res["embedders"][name] = row | {"ours_minus_r@10": vs(o10, h10)}
        print(f"{name:38} {h10.sum() / ng.sum():.3f} {h20.sum() / ng.sum():.3f}   {vs(o10, h10)}")
    _, lists = _grid_lists()

    def reranked(scores: str, cell: str) -> dict:
        raw = json.loads((GRID / f"scores-{scores}.json").read_text())
        s = {q: dict(v) for q, v in raw.items()}
        return {q: sorted(lst, key=lambda p: -s[q][p]) for q, lst in lists[cell].items()}

    print("RERANKERS (r@10; ours = trained 0.6B, 3 seeds)   it   ours − it (CI)")
    for cell in ("base@50", "ft-b@20"):
        mine = hits([reranked(f"06b.s{s}", cell) for s in (0, 1, 2)], 10)
        print(f"[{cell}] MAKOR-Rerank: {mine.sum() / ng.sum():.3f}")
        for f in sorted(GRID.glob("scores-*.json")):
            name = f.stem.removeprefix("scores-")
            if name in ("base", "s0", "s1", "s2") or name.startswith("06b.") or "@" in name:
                continue
            if name in TOO_BIG:
                continue
            try:
                h = hits([reranked(name, cell)], 10)
            except KeyError:
                continue  # an older scores file that does not cover this list
            row = {"r@10": h.sum() / ng.sum(), "ours_minus": vs(mine, h)}
            res["rerankers"].setdefault(name, {})[cell] = row
            print(f"  {name:36} {h.sum() / ng.sum():.3f}   {vs(mine, h)}")
    (PROC / "stage2" / "industry.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def by_company() -> None:
    """r@10 per held-out company (one per sector) for the headline rows; paired bootstrap CIs."""
    from slim.eval.stage2 import _grid_lists

    qs = held_questions()
    _, lists = _grid_lists()

    def hits(rankings: list[dict]) -> np.ndarray:
        h = [[sum(g in r[q["id"]][:10] for g in q["gold"]) for q in qs] for r in rankings]
        return np.mean(h, 0)

    def reranked(scores: str) -> dict:
        s = {
            q: dict(v) for q, v in json.loads((GRID / f"scores-{scores}.json").read_text()).items()
        }
        return {q: sorted(lst, key=lambda p: -s[q][p]) for q, lst in lists["ft-b@20"].items()}

    d = PROC / "train_search" / "bgem3"
    allq = [json.loads(x) for x in (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")]
    keep = [i for i, q in enumerate(allq) if q["held_out"]]
    base = (json.loads((d / "ids.json").read_text()), np.load(d / "pages_ctx.npy"),
            np.load(d / "q.npy")[keep])  # fmt: skip
    rows = {  # name -> (hits per question, the MAKOR row it is compared with)
        "MAKOR-Embed": hits(
            [dense(*vectors(OUT / r / "held", qs), qs) for r in ("ft-b", "ft-b.14", "ft-b.15")]
        ),
        "BGE-M3 (untrained)": hits([dense(*base, qs)]),
        "Gemini embedding 2": hits([dense(*vectors(OUT / "gemini-embedding-2" / "held", qs), qs)]),
        "Cohere embed v5 pro": hits([dense(*vectors(OUT / "embed-v5.0-pro" / "held", qs), qs)]),
        "MAKOR-Rerank": hits([reranked(f"06b.s{s}") for s in (0, 1, 2)]),
        "0.6B reranker (untrained)": hits([reranked("06b-base")]),
        "Cohere rerank v5 pro": hits([reranked("rerank-v5.0-pro")]),
    }  # fmt: skip
    ng = np.array([len(q["gold"]) for q in qs])
    comp = np.array([next(iter(q["gold"])).split("_")[0] for q in qs])
    res: dict = {}
    for c in HELD:
        m = comp == c
        idx = np.random.default_rng(0).integers(0, m.sum(), (10000, m.sum()))
        n, res[c] = ng[m], {"questions": int(m.sum())}
        print(f"\n{c}: {m.sum()} questions")
        for name, h in rows.items():
            ref = rows["MAKOR-Rerank" if "rerank" in name.lower() else "MAKOR-Embed"][m]
            h = h[m]
            dd = (ref[idx].sum(1) - h[idx].sum(1)) / n[idx].sum(1)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            r10, gap = h.sum() / n.sum(), (ref.sum() - h.sum()) / n.sum()
            res[c][name] = {"r@10": r10, "makor_minus": gap, "ci": [lo, hi]}
            print(f"  {name:28} {r10:.3f}   MAKOR {gap:+.3f} ({lo:+.3f} – {hi:+.3f})")
    (PROC / "stage2" / "industry_by_company.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmds = {"embed": embed, "embed_dev": embed_dev, "rerank": rerank, "report": report}
    cmds["by_company"] = by_company
    cmds["voyage_held"] = voyage_held
    cmds[sys.argv[1]](*sys.argv[2:])
