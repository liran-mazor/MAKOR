"""Teacher check (D89 plan step 1), dev only, exploratory: Qwen3-VL-Reranker-8B, zero-shot on the
page image, against MAKOR-Rerank (D52's 4B adapter, page text) on the same (question, page) pairs:
paper 2's 115 answerable dev questions x MAKOR-Embed's top 20 (stage2/error_analysis_rankings_dev
.json, the lists the 0.6B MAKOR-Rerank row and the Yev check reranked). Rule in D89.

    uv run python -m slim.eval.teacher_check inputs           # -> p3_eval/teacher_check/
    bash runs/runpod/teacher_check.sh                         # GPU: both rerankers score the pairs
    uv run --extra track python -m slim.eval.teacher_check report [--wandb]

Text side: `p3_heldout pairs` with the rerank specialist config and D52's adapter, page text as
search_test.load_pages(True) (context line, heading, page, Sonnet text on chart pages: the dev
reranker input). Image side (`vision`, on the pod, in the card's stack: transformers 4.57,
torch 2.8): the model card's own script
(scripts/qwen3_vl_reranker.py at the pinned revision), its system prompt, pair format and pixel
limits; pages rendered at 150 DPI as vision_search; the document is the page image alone. The
score kept is the logit (yes - no) before the card's sigmoid: same order, no bf16 ties near 1.
"""

import csv
import json
import sys
import time
from pathlib import Path

REPO, REV = "Qwen/Qwen3-VL-Reranker-8B", "b212dc8c91a8164aef1ea2de9c1a867611e75c04"
INSTRUCTION = ("Given a question about a company's financial report, retrieve the report page "
               "that contains the information needed to answer it.")  # fmt: skip
TEXT_CFG = "configs/p3/rerank-qwen3-reranker-4b.yaml"
ADAPTER = "data/processed/rerank_4b_lora/adapter"
CHART = ("chart", "image-only")


def _dir() -> Path:
    from slim.eval.search_test import PROC

    return PROC / "p3_eval" / "teacher_check"


def _dev() -> tuple[list[dict], dict]:
    from slim.eval.search_test import PROC, dev_questions

    rk = json.loads((PROC / "stage2" / "error_analysis_rankings_dev.json").read_text("utf-8"))
    return [q for q in dev_questions() if q["id"] in rk["makor"]], rk


def inputs() -> None:
    """cands.jsonl (qid, question, MAKOR-Embed's top 20) and pages.json (dev reranker text)."""
    from slim.eval.search_test import load_pages

    qs, rk = _dev()
    text = {p: t for v in load_pages(True).values() for p, t in v}
    rows = [{"qid": q["id"], "question": q["question"], "cands": rk["makor"][q["id"]]["first"]}
            for q in qs]  # fmt: skip
    pids = sorted({p for r in rows for p in r["cands"]})
    d = _dir()
    d.mkdir(parents=True, exist_ok=True)
    with (d / "cands.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pages = {p: text[p] for p in pids}
    (d / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    filings = sorted({p.rsplit("_p", 1)[0] for p in pids})
    (d / "filings.txt").write_text("\n".join(filings) + "\n", encoding="utf-8")
    print(f"{d}: {len(rows)} questions, {sum(len(r['cands']) for r in rows)} pairs, "
          f"{len(pids)} pages, {len(filings)} filings")  # fmt: skip


# ---------------------------------------------------------------- GPU: vision


def vision(data: str, pdfs: str, out: str, limit: int = 0) -> None:
    """Every pair of DATA/cands.jsonl through Qwen3-VL-Reranker-8B on the page image; one line
    per question {qid, scores: [[page, logit]]} best first; a rerun skips scored questions."""
    import importlib.util

    import torch
    from huggingface_hub import snapshot_download

    from slim.eval.p3_heldout import top_pages
    from slim.train import vision_lora as vl

    path = snapshot_download(REPO, revision=REV)
    spec = importlib.util.spec_from_file_location("qvr", f"{path}/scripts/qwen3_vl_reranker.py")
    qvr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qvr)

    class Logit(qvr.Qwen3VLReranker):
        @torch.no_grad()
        def compute_scores(self, inputs):  # the card's, without the final sigmoid
            h = self.model(**inputs).last_hidden_state[:, -1]
            return self.score_linear(h).float().squeeze(-1).cpu().tolist()

    rows = [json.loads(x) for x in (Path(data) / "cands.jsonl").open(encoding="utf-8")]
    out = Path(out)
    done = {json.loads(x)["qid"] for x in out.open(encoding="utf-8")} if out.exists() else set()
    rows = [r for r in rows if r["qid"] not in done][: limit or None]
    need = {}
    for r in rows:
        for p in r["cands"]:
            f, n = p.rsplit("_p", 1)
            need.setdefault(f, set()).add(int(n))
    cache = Path("/tmp/pages")
    t0 = time.time()
    render = {"dpi": 150, "max_pixels": qvr.MAX_PIXELS, "min_pixels": qvr.MIN_PIXELS}
    vl.render({f: sorted(v) for f, v in need.items()}, Path(pdfs), render, cache, procs=8)
    print(f"rendered {sum(map(len, need.values()))} pages in {time.time() - t0:.0f} s", flush=True)
    model = Logit(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    from PIL import Image

    t0, seen = time.time(), 0
    with out.open("a", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            docs = [{"image": Image.open(cache / f"{p}.png").convert("RGB")} for p in r["cands"]]
            s = model.process({"instruction": INSTRUCTION, "query": {"text": r["question"]},
                               "documents": docs})  # fmt: skip
            if not all(map(lambda x: x == x and abs(x) < 1e4, s)):
                raise FloatingPointError(f"{r['qid']}: non-finite scores")
            f.write(json.dumps({"qid": r["qid"], "scores": top_pages(r["cands"], s, len(s))})
                    + "\n")  # fmt: skip
            f.flush()
            seen += len(s)
            print(f"{k + 1}/{len(rows)} questions, {seen / (time.time() - t0):.2f} pairs/s",
                  flush=True)  # fmt: skip
    print(f"done: {seen} pairs in {time.time() - t0:.0f} s, peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, {torch.cuda.get_device_name()}",
          flush=True)  # fmt: skip


# ---------------------------------------------------------------- local: report


def _ranked(f: Path) -> dict[str, list[str]]:
    rows = map(json.loads, f.open(encoding="utf-8"))
    return {r["qid"]: [p for p, _ in r["scores"]] for r in rows}


def report(log_wandb: bool = False) -> dict:
    from slim.eval.search_test import PROC, bootstrap, score

    d = _dir()
    qs, rk = _dev()
    kind = {r["page_id"]: r["kind"] for r in csv.DictReader((PROC / "page_labels.csv").open(
        encoding="utf-8"))}  # fmt: skip
    arms = {
        "MAKOR-Embed top 20 (no reranker)": {q: rk["makor"][q]["first"] for q in rk["makor"]},
        "MAKOR-Rerank 0.6B (paper 2, D65 run)": {
            q: [p for p, _ in rk["makor"][q]["rerank"]] for q in rk["makor"]
        },  # fmt: skip
        "MAKOR-Rerank 4B (D52 adapter, text)": _ranked(d / "text" / "scores.jsonl"),
        "Qwen3-VL-Reranker-8B (zero-shot, image)": _ranked(d / "vision" / "scores.jsonl"),
    }
    assert all(set(r) >= {q["id"] for q in qs} for r in arms.values()), "unscored questions"
    chart = [q | {"gold": {p for p in q["gold"] if kind[p] in CHART}} for q in qs]
    chart = [q for q in chart if q["gold"]]
    text_arm, vis_arm = list(arms)[2:]
    res = {"questions": len(qs), "pairs": 20 * len(qs), "chart_questions": len(chart),
           "chart_gold_pages": sum(len(q["gold"]) for q in chart), "arms": {}}  # fmt: skip
    for name, r in arms.items():
        res["arms"][name] = {
            "all": score(r, qs) | {"d_r@10_vs_text_teacher": bootstrap(arms[text_arm], r, qs, 10)},
            "chart": score(r, chart) | {"d_r@10_vs_text_teacher":
                                        bootstrap(arms[text_arm], r, chart, 10)},
        }  # fmt: skip
    d_all = res["arms"][vis_arm]["all"]["d_r@10_vs_text_teacher"][0]
    d_chart = res["arms"][vis_arm]["chart"]["d_r@10_vs_text_teacher"][0]
    res["rule"] = {"d_all": d_all, "d_chart": d_chart,
                   "passes": bool(d_all >= -0.02 or d_chart > 0)}  # fmt: skip
    jobs = [json.loads(x) for f in d.glob("job_*.jsonl") for x in f.open() if x.strip()]
    res["cost"] = {"usd": round(sum(j.get("usd", 0) for j in jobs), 2),
                   "gpu_hours": round(sum(j.get("gpu_hours", 0) for j in jobs), 3),
                   "jobs": jobs}  # fmt: skip
    (d / "report.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    for name, r in res["arms"].items():
        a, c = r["all"], r["chart"]
        print(f"{name:42s} r@10 {a['hit@10']:.3f} d {a['d_r@10_vs_text_teacher']}  |  chart "
              f"{c['hit@10']:.3f} d {c['d_r@10_vs_text_teacher']}")  # fmt: skip
    print("rule", res["rule"], "cost", {k: v for k, v in res["cost"].items() if k != "jobs"})
    if log_wandb:
        import subprocess

        import wandb
        from slim.eval.track import ENTITY, load_env, run_id

        load_env()
        sha = (
            next((j["commit"] for j in jobs if j.get("commit")), None)
            or subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
        )
        cfg = {"split": "dev", "questions": len(qs), "pairs": res["pairs"],
               "candidates": "stage2/error_analysis_rankings_dev.json makor first (top 20)",
               "vision_model": REPO, "vision_revision": REV, "instruction": INSTRUCTION,
               "vision_input": "page image only, 150 dpi, card script pixel limits",
               "text_config": TEXT_CFG, "text_adapter": ADAPTER, "seed": 0, "bootstrap": 10000,
               "commit": sha, "plan": "docs/decisions/D89.md teacher check rule"}  # fmt: skip
        rid = run_id("teacher-check", "dev", REV, str(len(qs)))
        run = wandb.init(entity=ENTITY, project="makor-search", id=rid, resume="allow",
                         name="p3-teacher-check/dev", group="p3-teacher-check",
                         job_type="dev-eval", tags=["exploratory", "dev"], config=cfg)  # fmt: skip
        summ = {"usd": res["cost"]["usd"], "gpu_hours": res["cost"]["gpu_hours"],
                "rule_passes": res["rule"]["passes"]}  # fmt: skip
        for name, r in res["arms"].items():
            for s in ("all", "chart"):
                dd, (lo, hi) = r[s]["d_r@10_vs_text_teacher"]
                summ |= {f"{s}/{name}/r@10": r[s]["hit@10"], f"{s}/{name}/d": dd,
                         f"{s}/{name}/d_lo": lo, f"{s}/{name}/d_hi": hi}  # fmt: skip
        run.summary.update(summ)
        art = wandb.Artifact("teacher_check_dev", type="analysis")
        for f in ("report.json", "text/scores.jsonl", "vision/scores.jsonl"):
            art.add_file(str(d / f), name=f.replace("/", "_"))
        run.log_artifact(art)
        run.finish()
        res["wandb"] = rid
        print(f"W&B run {ENTITY}/makor-search/{rid}")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "vision":
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--data", required=True)
        ap.add_argument("--pdfs", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--limit", type=int, default=0)
        a = ap.parse_args()
        vision(a.data, a.pdfs, a.out, a.limit)
    elif sys.argv[1] == "inputs":
        inputs()
    else:
        report("--wandb" in sys.argv)
