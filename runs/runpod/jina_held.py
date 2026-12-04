# Jina reranker v3.5 on the 504 held-out questions (2026-12-04), run on the pod by jina_held.sh;
# scoring is local (slim.eval.jina_held). Exactly as sealed_search.main_job "jina*" (D77): the
# model card's model.rerank(query, documents), each page cut at MAX_LEN - 256 Jina tokens, the
# listwise model reading its own list in hybrid order ("20" = the MAKOR-Embed hybrid top 20,
# "50" = top 50), never a union. Inputs in /app/in (from `jina_held prep`):
#   held_qs.jsonl  id, question, c20, c50 (the ft-b@20 / ft-b@50 lists every held-out reranker
#                  read); held_text.json  page -> the text the held-out rerankers read
#   dev_check.jsonl  10 dev questions with their sealed-run dev candidates and cached Jina scores;
#                  dev_text.json  their pages (setup check: does this pod reproduce the dev run?)
# Jobs: check | 20 | 50 -> /out/<job>.json  {"scores": {qid: [[page, score]]}, "ms": {qid: ms}}
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # 50 pages, one pass
import torch  # noqa: E402

sys.path.insert(0, "/app/src")
from slim.eval.search_report import MAX_LEN  # noqa: E402

JINA = "jinaai/jina-reranker-v3.5"
REV = "e8a93f33f0b22108f8c2364f8484ce3422552fbc"  # main since 2026-07-30, so also the D77 runs'
IN, OUT = Path("/app/in"), Path("/out")


def jl(name):
    return [json.loads(x) for x in (IN / name).open(encoding="utf-8")]


def load():
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(JINA, revision=REV, dtype="auto", trust_remote_code=True)
    return model.cuda().eval(), AutoTokenizer.from_pretrained(JINA, revision=REV)


def run(rows, key, text, model, tok, path):
    def cut(p):  # the same per-page window as every other reranker
        ids = tok(text[p], add_special_tokens=False)["input_ids"]
        keep = MAX_LEN - 256
        return text[p] if len(ids) <= keep else tok.decode(ids[:keep])

    scores, ms = {}, {}
    for i, r in enumerate(rows):
        pids = r[key]
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            res = model.rerank(r["question"], [cut(p) for p in pids])
        torch.cuda.synchronize()
        ms[r["id"]] = round(1000 * (time.time() - t0), 1)
        scores[r["id"]] = [[pids[x["index"]], float(x["relevance_score"])] for x in res]
        assert len(scores[r["id"]]) == len(pids), r["id"]
        if i % 50 == 0:
            print(key, i, len(rows), ms[r["id"]], "ms", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scores": scores, "ms": ms}))
    print(key, "done", len(scores), flush=True)


def main(job):
    import transformers

    model, tok = load()
    meta = {"model": JINA, "revision": REV, "max_len": MAX_LEN, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
            "peak_gb": None}  # fmt: skip
    if job == "check":
        text = json.loads((IN / "dev_text.json").read_text(encoding="utf-8"))
        run(jl("dev_check.jsonl"), "cands", text, model, tok, OUT / "check.json")
    else:
        text = json.loads((IN / "held_text.json").read_text(encoding="utf-8"))
        run(jl("held_qs.jsonl"), f"c{job}", text, model, tok, OUT / f"{job}.json")
    meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    (OUT / f"meta_{job}.json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
