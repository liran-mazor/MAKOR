# Exploratory, added after the sealed look (2026-12-04, Liran: "start it now on modal"): the
# Hebrew Semantic Retrieval National Challenge 1st-place system (HebArabNlpProject/
# Semantic-Retrieval-1st-place, author victord; card asks only for credit) as one more untrained
# paper 2 baseline. Port of the "hebsr" job of runs/runpod/extra_baselines.py (never ran there):
# their model.py as published, pinned revision; preprocess() once loads the 7 models (6 dense
# encoders + their fine-tuned bge-reranker-v2-m3) and each report is indexed alone with
# preprocess()'s own steps, then every question of that report goes through predict(). Their own
# truncation: encoders read 512 tokens (Snowflake 1,024) in 50%-overlap windows, max per page; the
# reranker 2,048 with the same windows. Their 1.85 s per-query rerank budget is off (time shim), so
# every one of the top 250 is reranked and the result does not depend on the GPU. predict()
# returns their top 20. Page text is what every other system read:
#   sealed  data/processed/test/sealed_run/corpus.jsonl "text", 615 questions (never printed)
#   B2      data/processed/extra_runpod/in/{b2_qs,held_corpus}.jsonl + sealed_run/dev/corpus.jsonl
#   SEC     data/processed/sec_qs/dev_sec.jsonl (237, dev corpus)
# Outputs: sealed -> data/processed/test/sealed_run/extra/hebsr-1st/; B2 + SEC ->
# data/processed/extra_hebsr/. Scoring: uv run python -m slim.eval.hebsr report|wandb
# Run: uvx modal run runs/modal_jobs/hebsr.py [--smoke 8] [--gpu L4] [--shards 4]
import json
import subprocess
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data/processed"
REPO = "HebArabNlpProject/Semantic-Retrieval-1st-place"
REV = "d51957a8f0d2485c7f60631d5f6f417ab84b3328"  # main on 2026-12-04
USD_HR = {"L4": 0.80, "L40S": 1.95, "A100-80GB": 2.50, "H100": 3.95}  # Modal list, not re-checked
TIMEOUT_S = 30 * 60  # per container: 12 x 30 min on L4 caps the run at $4.80 (budget $5)

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch", "transformers==4.57.1", "bm25s", "scikit-learn", "numpy", "huggingface_hub"
)
app = modal.App("makor-hebsr")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="L4", timeout=TIMEOUT_S, retries=0,
              volumes={"/root/.cache/huggingface": hf_cache})  # fmt: skip
def run(work: list[dict]) -> dict:
    """work: [{filing, pages: [[page_id, text]], qs: [[key, question]]}] -> ranked top 20."""
    import contextlib
    import importlib.util
    import io
    import os
    import types

    import bm25s
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    t_start = time.time()
    root = Path(snapshot_download(REPO, revision=REV))
    hf_cache.commit()
    spec = importlib.util.spec_from_file_location("hebsr_model", root / "victord/sub19/model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.time = types.SimpleNamespace(time=lambda: 0.0)  # budget off: the clock never advances
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    def index(ids, passages):  # as extra_baselines.hebsr.index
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

    ranked, ms = {}, {}
    meta = {"index_s": 0.0, "index_errors": 0, "errors": 0, "short": 0}
    for w in work:
        ids, passages = [p for p, _ in w["pages"]], [t for _, t in w["pages"]]
        t0 = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            index(ids, passages)
        meta["index_s"] += time.time() - t0
        meta["index_errors"] += buf.getvalue().count("Failed to process")
        for key, q in w["qs"]:
            buf = io.StringIO()
            torch.cuda.synchronize()
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                res = m.predict({"query": q}, None)
            torch.cuda.synchronize()
            ms[key] = round(1000 * (time.time() - t0), 1)
            meta["errors"] += "Error in" in buf.getvalue() or "time limit" in buf.getvalue()
            meta["short"] += len(res) < min(10, len(ids))
            ranked[key] = [[r["paragraph_uuid"], r["score"]] for r in res]
        print(w["filing"], len(ids), "pages", len(w["qs"]), "qs", flush=True)
    meta |= {"repo": REPO, "revision": REV, "torch": str(torch.__version__),
             "transformers": str(transformers.__version__), "bm25s": str(bm25s.__version__),
             "gpu": torch.cuda.get_device_name(),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
             "index_s": round(meta["index_s"], 1),
             "container_s": round(time.time() - t_start, 1)}  # fmt: skip
    return {"ranked": ranked, "ms": ms, "meta": meta}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8")]


def _work() -> list[dict]:
    """One unit per report: its pages and every question on it, keys '<part>|<id>'."""
    units: dict[str, dict] = {}

    def add(pages, qs, part, key):
        for r in pages:
            units.setdefault(r["filing"], {"filing": r["filing"], "pages": [], "qs": []})
            units[r["filing"]]["pages"].append([r["page_id"], r["text"]])
        for q in qs:
            units[q["filing"]]["qs"].append([f"{part}|{q[key]}", q["question"]])

    sealed = PROC / "test/sealed_run"
    add(_jl(sealed / "corpus.jsonl"), _jl(sealed / "questions.jsonl"), "sealed", "id")
    held = _jl(PROC / "extra_runpod/in/held_corpus.jsonl")
    add(held, [], "b2", "key")
    add(_jl(PROC / "sealed_run/dev/corpus.jsonl"), [], "b2", "key")
    add([], _jl(PROC / "extra_runpod/in/b2_qs.jsonl"), "b2", "key")
    add([], _jl(PROC / "sec_qs/dev_sec.jsonl"), "sec", "id")
    return [u for u in units.values() if u["qs"]]


def _secs(u: dict) -> float:
    """Expected L4 seconds (smoke, 2026-12-04: 6.6 s per question with 250 candidates and 60 s to
    index a 266-page report of ~4,600 characters a page), scaled by page length."""
    f = sum(len(t) for _, t in u["pages"]) / len(u["pages"]) / 4600
    return f * (6.6 * len(u["qs"]) * min(250, len(u["pages"])) / 250 + 60 * len(u["pages"]) / 266)


def _shards(units: list[dict], n: int, chunk: int = 60) -> list[list[dict]]:
    """Reports with many questions are split into chunks (each re-indexes its report); then a
    greedy balance on expected seconds."""
    parts = [u | {"qs": u["qs"][i : i + chunk]} for u in units
             for i in range(0, len(u["qs"]), chunk)]  # fmt: skip
    out, load = [[] for _ in range(n)], [0.0] * n
    for u in sorted(parts, key=lambda u: -_secs(u)):
        i = load.index(min(load))
        out[i].append(u)
        load[i] += _secs(u)
    print("expected L4 minutes per container:", sorted(round(x / 60) for x in load))
    return [s for s in out if s]


@app.local_entrypoint()
def main(smoke: int = 0, gpu: str = "L4", shards: int = 12, dry: int = 0):
    fn = run.with_options(gpu=gpu)
    units = _work()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    if smoke:  # dev only: the median-size dev report, its first `smoke` B2 / SEC questions
        dev = sorted((u for u in units if not u["qs"][0][0].startswith("sealed|")),
                     key=lambda u: len(u["pages"]))  # fmt: skip
        u = dev[len(dev) // 2]
        u = u | {"qs": u["qs"][:smoke]}
        t0 = time.time()
        res = fn.remote([u])
        ms = sorted(res["ms"].values())
        n_q = sum(len(x["qs"]) for x in units)
        est_s = n_q * ms[len(ms) // 2] / 1000 + res["meta"]["index_s"] * len(units)
        print(json.dumps({"pages": len(u["pages"]), "qs": len(ms), "ms": ms,
                          "meta": res["meta"], "wall_s": round(time.time() - t0),
                          "all_questions": n_q, "est_gpu_h": round(est_s / 3600, 2),
                          "est_usd": round(est_s / 3600 * USD_HR[gpu], 2)}, indent=1))  # fmt: skip
        return
    t0 = time.time()
    parts = _shards(units, shards)
    if dry:
        return
    results = list(fn.map(parts, return_exceptions=True))
    wall = round(time.time() - t0)
    bad = [i for i, r in enumerate(results) if isinstance(r, BaseException)]
    if bad:  # a container hit the timeout (the budget cap) or failed: keep the rest, then stop
        print("failed containers", bad, [repr(results[i])[:200] for i in bad])
        results = [r for r in results if not isinstance(r, BaseException)]
    ranked, ms, metas = {}, {}, [r["meta"] for r in results]
    for r in results:
        ranked |= r["ranked"]
        ms |= r["ms"]
    n_q = sum(len(u["qs"]) for u in units)
    gpu_h = round(sum(x["container_s"] for x in metas) / 3600 + len(bad) * TIMEOUT_S / 3600, 3)
    meta = {"repo": REPO, "revision": REV, "author_credit": "victord (HebArabNlpProject)",
            "budget": "off", "commit": sha.strip(), "date": time.strftime("%Y-%m-%d %H:%M"),
            "platform": "Modal", "gpu_type": gpu, "containers": len(parts),
            "usd_per_hr": USD_HR[gpu], "gpu_hours": gpu_h, "usd": round(gpu_h * USD_HR[gpu], 2),
            "wall_s": wall, "errors": sum(x["errors"] for x in metas),
            "short": sum(x["short"] for x in metas),
            "index_errors": sum(x["index_errors"] for x in metas), "containers_meta": metas,
            "questions": {p: sum(k.startswith(p + "|") for k in ranked)
                          for p in ("sealed", "b2", "sec")}}  # fmt: skip
    for part, d in (("sealed", PROC / "test/sealed_run/extra/hebsr-1st"),
                    ("b2", PROC / "extra_hebsr"), ("sec", PROC / "extra_hebsr")):  # fmt: skip
        d.mkdir(parents=True, exist_ok=True)
        pre = part + "|"
        (d / f"ranked_{part}.json").write_text(json.dumps({
            "ranked": {k[len(pre):]: v for k, v in ranked.items() if k.startswith(pre)},
            "ms": {k[len(pre):]: v for k, v in ms.items() if k.startswith(pre)}}))  # fmt: skip
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "containers_meta"}, indent=1))
    if len(ranked) != n_q:
        raise SystemExit(f"{len(ranked)} of {n_q} questions ranked; rerun the missing ones")
