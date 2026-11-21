"""Experiment tracking: W&B runs and a private HF dataset of run records (D3, D6).

One W&B project per part of SLiM, so parts never share a table:
  slim-harness  one run per (records file, variant, sample): totals + a per-question table
  slim-search   one run per reranker scored on dev (hit@k)
  slim-rerank   one run per reranker training run (config + loss curve)
Backfill is idempotent: a run ID is derived from its source, and an existing run is skipped.

    uv run --extra track python -m slim.eval.track            # backfill everything found locally
    uv run --extra track python -m slim.eval.track --meta DIR # also training meta.json files in DIR
"""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from slim.eval.search_test import PROC, dev_questions, score

ROOT = PROC.parents[1]
ENTITY = "liranm-slim"
HF_REPO = "LiranMazor/slim-runs"  # private dataset


def load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() and v.strip() and not k.startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def run_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def exists(api, project: str, rid: str) -> bool:
    try:
        api.run(f"{ENTITY}/{project}/{rid}")
        return True
    except Exception:
        return False


def tag_meta(stem: str) -> dict:
    """r2-20261121-0945-3078bde-qwen3-8b -> date, sha, model (older files carry less)."""
    m = re.match(r"r2-(\d{8}-\d{4})-([0-9a-f]{7})-(.+?)(-smoke)?$", stem)
    if m:
        return {"date": m[1], "sha": m[2], "model": m[3], "smoke": bool(m[4])}
    return {"model": "dicta" if "dicta" in stem else "olala" if "olala" in stem else "qwen"}


def harness(api, wandb) -> None:
    for path in sorted((PROC / "harness").glob("*.jsonl")):
        recs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        groups = defaultdict(list)
        for r in recs:
            groups[r.get("variant", "base"), r.get("sample", 0)].append(r)
        for (var, s), rs in groups.items():
            rid = run_id("harness", path.stem, var, str(s))
            if exists(api, "slim-harness", rid):
                continue
            cfg = tag_meta(path.stem) | {"file": path.name, "variant": var, "sample": s}
            mtime = time.localtime(path.stat().st_mtime)
            cfg.setdefault("date", time.strftime("%Y%m%d-%H%M", mtime))
            g = [r["grade"] for r in rs]
            n = len(rs)
            summ = {
                "questions": n,
                "correct": sum(x["correct"] for x in g),
                "cited_ok": sum(x.get("cited_ok", 0) for x in g),
                "answered": sum(x.get("answered", 0) for x in g),
                "hallucination": sum(x.get("hallucination", 0) for x in g),
                "avg_turns": sum(r.get("turns", 0) for r in rs) / n,
                "tokens_out": sum(r.get("tokens_out", 0) for r in rs),
                "seconds": sum(r.get("seconds", 0) for r in rs),
            }
            summ["accuracy"] = summ["correct"] / n
            summ |= {f"tag/{t}": c for t, c in Counter(t for r in rs for t in r["tags"]).items()}
            run = wandb.init(
                entity=ENTITY,
                project="slim-harness",
                id=rid,
                name=f"{path.stem}/{var}-s{s}",
                group=cfg["model"],
                job_type="dev-eval",
                tags=["backfill", var],
                config=cfg,
            )
            cols = ["id", "correct", "cited_ok", "answered", "turns", "tags", "final", "gold_pages"]
            table = wandb.Table(columns=cols)
            for r in rs:
                gr = r["grade"]
                table.add_data(
                    r["id"], gr["correct"], gr.get("cited_ok"), gr.get("answered"),
                    r.get("turns"), ",".join(r["tags"]),
                    json.dumps(r.get("final"), ensure_ascii=False),
                    json.dumps(r.get("gold_pages")),
                )  # fmt: skip
            run.log({"questions": table})
            run.summary.update(summ)
            run.finish()
            print("harness", path.stem, var, s, summ["correct"], "/", n)


def search(api, wandb) -> None:
    qs = dev_questions()
    for f in sorted((PROC / "search_test" / "rerank").glob("*.json")):
        rid = run_id("search", f.stem)
        if exists(api, "slim-search", rid):
            continue
        ranked = {
            qid: list(dict.fromkeys(pid for pid, _ in v))
            for qid, v in json.loads(f.read_text("utf-8")).items()
        }
        if not all(q["id"] in ranked for q in qs):
            continue  # not a dev ranking
        run = wandb.init(
            entity=ENTITY, project="slim-search", id=rid, name=f.stem, group="dev",
            job_type="dev-eval", tags=["backfill"], config={"reranker": f.stem, "file": f.name},
        )  # fmt: skip
        run.summary.update(score(ranked, qs))
        run.finish()
        print("search", f.stem)


def rerank_train(api, wandb, meta_dir: Path) -> None:
    for f in sorted(meta_dir.glob("*.json")):
        m = json.loads(f.read_text("utf-8"))
        rid = run_id("rerank", meta_dir.name, f.stem)
        if exists(api, "slim-rerank", rid):
            continue
        run = wandb.init(
            entity=ENTITY, project="slim-rerank", id=rid, name=f"{meta_dir.name}/{f.stem}",
            job_type="train", tags=["backfill"],
            config=m["cfg"] | {k: m[k] for k in ("frac", "groups", "questions", "versions")},
        )  # fmt: skip
        for row in m.get("log", []):
            run.log({"loss": row["loss"], "seconds": row["s"]}, step=row["group"])
        run.summary.update({"train_s": m.get("train_s"), "total_s": m.get("total_s")})
        run.finish()
        print("rerank", f.stem)


def hf_upload(meta_dir: Path | None) -> None:
    from huggingface_hub import HfApi

    hf = HfApi(token=os.environ["HF_TOKEN"])
    hf.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    hf.upload_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=PROC / "harness",
                     path_in_repo="harness", allow_patterns="*.jsonl")  # fmt: skip
    rr = PROC / "search_test" / "rerank"
    hf.upload_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=rr,
                     path_in_repo="search/rerank")  # fmt: skip
    if meta_dir:
        hf.upload_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=meta_dir,
                         path_in_repo=f"rerank-train/{meta_dir.name}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, help="folder of training meta.json files, named by run")
    ap.add_argument("--no-hf", action="store_true")
    a = ap.parse_args()
    load_env()
    import wandb

    api = wandb.Api()
    harness(api, wandb)
    search(api, wandb)
    if a.meta:
        rerank_train(api, wandb, a.meta)
    if not a.no_hf:
        hf_upload(a.meta)


if __name__ == "__main__":
    main()
