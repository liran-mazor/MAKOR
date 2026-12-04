# Exploratory (paper-3 baseline check), dev only: HallD/Yev-Decision-1, UNTRAINED, as a zero-shot
# reranker. One Noul (yes/no) question per (question, page): its calibrated P(yes) is the score.
# Candidates = the saved top-20 first-stage lists of the D65 error analysis
# (stage2/error_analysis_rankings_dev.json, 115 answerable dev questions):
#   untrained stack: BGE-M3 + BM25 (RRF) -> compared with the untrained Qwen3-Reranker-0.6B
#   MAKOR stack:     ft-b + BM25 (RRF)   -> compared with MAKOR-Rerank (0.6B + LoRA 06b-s0)
# Page text = Search.text (context line + heading + Docling + vision), the reranker input before
# its token cut; yev's own default handles length (start of the page, 4,096-token budget).
# Card input format, no prompt tuning: one fixed instruction, Noul with no criteria, windows=None.
# Run:   uvx modal run runs/modal_jobs/yev_rerank.py --smoke   (5 questions, cost estimate)
#        uvx modal run runs/modal_jobs/yev_rerank.py           (all 115)
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data" / "processed"
RANKINGS = PROC / "stage2" / "error_analysis_rankings_dev.json"
OUT = PROC / "stage2" / "yev_rerank_dev.json"
MODEL, MODEL_REV = "HallD/Yev-Decision-1", "31e44b666d3a6c5bad24b2ee4da1ee878a8e67df"
CLIENT_REV = "ba578b8152874b8d901be57429104f1d4a340e9e"  # HallD/yev package
GPU, USD_HR = "L40S", 1.95  # COST_MODEL.md, Modal L40S
INSTR = "Does this report page contain the information needed to answer this question: {q}"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("huggingface_hub")
    .run_commands(  # the Hub's git rejects pip's partial clone, so install from a snapshot
        'python -c "from huggingface_hub import snapshot_download as s; '
        f"s('HallD/yev', revision='{CLIENT_REV}', local_dir='/opt/yev')\"",
        "pip install '/opt/yev[inference]' flash-linear-attention",
        "rm -rf /root/.cache/huggingface",  # the hf-cache volume mounts here
    )
)
app = modal.App("makor-yev-rerank")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def score(items: list[dict], texts: dict[str, str]) -> dict:
    import importlib.metadata as md

    import torch
    from yev import Noul, YevClient

    t0 = time.perf_counter()
    client = YevClient(MODEL, revision=MODEL_REV, lazy=False)
    load_s = time.perf_counter() - t0
    out, lat = {}, []
    for i, it in enumerate(items):
        qs = {"answers": Noul(instructions=INSTR.format(q=it["question"]))}
        t = time.perf_counter()
        res = client.system_one_batch([texts[p] for p in it["pids"]], qs)
        dt = time.perf_counter() - t
        lat.append(dt / len(it["pids"]))
        out[it["qid"]] = {
            p: {"p_yes": r.answers["answers"].noul, "tokens": r.usage.input_tokens}
            for p, r in zip(it["pids"], res, strict=True)
        }
        if i % 10 == 0:
            print(i, len(items), f"{dt:.1f}s for {len(it['pids'])} pages", flush=True)
    hf_cache.commit()
    return {
        "scores": out, "per_pair_s": lat, "load_s": load_s,
        "score_s": time.perf_counter() - t0 - load_s, "gpu": torch.cuda.get_device_name(0),
        "versions": {k: md.version(k) for k in ("yev", "transformers", "torch", "peft")}
        | {"fla": _ver("flash-linear-attention")},
    }  # fmt: skip


def _ver(pkg: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


# --- local side ------------------------------------------------------------------------------


def _texts(pids: set[str]) -> dict[str, str]:
    """Search.text for these pages: load_pages(True) built over only the pages needed."""
    sys.path.insert(0, str(ROOT / "src"))
    from slim.eval.search_test import _IMG

    ctx = {}
    for line in (PROC / "context_lines.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ctx[r["page_id"]] = r["context"]
    out = {}
    for r in csv.DictReader((PROC / "page_labels.csv").open(encoding="utf-8")):
        pid = r["page_id"]
        if pid not in pids:
            continue
        parts = [
            ctx[pid],
            r["heading"],
            _IMG.sub(" ", (PROC / "pages" / f"{pid}.md").read_text("utf-8")),
        ]
        vision = PROC / "vision" / "md" / f"{pid}.md"
        if vision.exists():
            parts.insert(3, vision.read_text(encoding="utf-8"))
        out[pid] = "\n".join(parts)
    assert pids <= out.keys(), pids - out.keys()
    return out


def _ndcg(ranked: list[str], gold: set[str], k: int = 10):
    import numpy as np

    dcg = sum(1 / np.log2(i + 2) for i, p in enumerate(ranked[:k]) if p in gold)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg


def _boot_ndcg(a: dict, b: dict, qs: list[dict], n: int = 10000) -> tuple:
    import numpy as np

    da = np.array([_ndcg(a[q["id"]], q["gold"]) for q in qs])
    db = np.array([_ndcg(b[q["id"]], q["gold"]) for q in qs])
    idx = np.random.default_rng(0).integers(0, len(qs), (n, len(qs)))
    d = (db - da)[idx].mean(1)
    return round(float((db - da).mean()), 3), tuple(np.round(np.percentile(d, [2.5, 97.5]), 3))


@app.local_entrypoint()
def main(smoke: bool = False):
    import numpy as np

    sys.path.insert(0, str(ROOT / "src"))
    from slim.eval.search_test import bootstrap, dev_questions
    from slim.eval.search_test import score as hit_score

    rk = json.loads(RANKINGS.read_text(encoding="utf-8"))
    qs = [q for q in dev_questions() if q["id"] in rk["makor"]]
    qs = qs[:5] if smoke else qs
    items = [{"qid": q["id"], "question": q["question"],
              "pids": list(dict.fromkeys(rk["untrained"][q["id"]]["first"] + rk["makor"][q["id"]]["first"]))}  # noqa: E501
             for q in qs]  # fmt: skip
    texts = _texts({p for it in items for p in it["pids"]})
    n_pairs = sum(len(it["pids"]) for it in items)
    print(f"{len(qs)} questions, {n_pairs} unique (question, page) pairs")

    t = time.perf_counter()
    res = score.remote(items, texts)
    wall = time.perf_counter() - t
    sc = res["scores"]
    lat = np.array(res["per_pair_s"])
    print(
        f"GPU {res['gpu']}, load {res['load_s']:.0f}s, scoring {res['score_s']:.0f}s, wall {wall:.0f}s"  # noqa: E501
    )
    print(
        f"per pair: median {np.median(lat) * 1000:.0f} ms, p90 {np.percentile(lat, 90) * 1000:.0f} ms"  # noqa: E501
    )
    print("versions", res["versions"])

    if smoke:
        full = 115 * 1.0
        est_h = (res["load_s"] + res["score_s"] * full / len(qs) + 240) / 3600
        print(f"projected full run: {est_h:.2f} GPU-h, ${est_h * USD_HR:.2f} (+ this smoke "
              f"${wall / 3600 * USD_HR:.2f})")  # fmt: skip
        for q in qs:
            top = sorted(sc[q["id"]].items(), key=lambda z: -z[1]["p_yes"])
            gold = [(p, round(sc[q["id"]][p]["p_yes"], 3)) for p in q["gold"] if p in sc[q["id"]]]
            print(q["id"], q["question"][:80], "| gold", gold,
                  "| top3", [(p, round(v["p_yes"], 3)) for p, v in top[:3]])  # fmt: skip
        return

    # rankings: Yev on each stack's own 20 candidates
    first = {s: {q: rk[s][q]["first"] for q in rk[s]} for s in ("untrained", "makor")}
    rr = {s: {q: [p for p, _ in rk[s][q]["rerank"]] for q in rk[s]} for s in ("untrained", "makor")}
    yev = {s: {q: sorted(first[s][q], key=lambda p: -sc[q][p]["p_yes"]) for q in first[s]}
           for s in first}  # fmt: skip
    arms = {
        "untrained first stage (no reranker)": first["untrained"],
        "untrained FS + Qwen3-Reranker-0.6B": rr["untrained"],
        "untrained FS + Yev (zero-shot)": yev["untrained"],
        "MAKOR-Embed FS (no reranker)": first["makor"],
        "MAKOR-Embed FS + MAKOR-Rerank": rr["makor"],
        "MAKOR-Embed FS + Yev (zero-shot)": yev["makor"],
    }
    table = {}
    for name, r in arms.items():
        base = first["untrained"] if name.startswith("untrained") else first["makor"]
        table[name] = hit_score(r, qs) | {
            "ndcg@10": round(float(np.mean([_ndcg(r[q["id"]], q["gold"]) for q in qs])), 3),
            "d_r@10_vs_no_reranker": bootstrap(base, r, qs, 10),
            "d_ndcg@10_vs_no_reranker": _boot_ndcg(base, r, qs),
            "d_r@10_vs_makor_rerank": bootstrap(rr["makor"], r, qs, 10),
            "d_ndcg@10_vs_makor_rerank": _boot_ndcg(rr["makor"], r, qs),
        }
    p = np.array([v["p_yes"] for q in sc.values() for v in q.values()])
    is_gold = np.array([pid in g["gold"] for g in qs for pid in sc[g["id"]]])
    dist = {
        "pairs": int(len(p)), "quantiles_5_25_50_75_95": np.round(np.percentile(p, [5, 25, 50, 75, 95]), 4).tolist(),  # noqa: E501
        "share_lt_0.01": round(float((p < 0.01).mean()), 3), "share_gt_0.99": round(float((p > 0.99).mean()), 3),  # noqa: E501
        "share_0.1_0.9": round(float(((p > 0.1) & (p < 0.9)).mean()), 3),
        "mean_gold": round(float(p[is_gold].mean()), 3), "mean_nongold": round(float(p[~is_gold].mean()), 3),  # noqa: E501
        "hist10": np.histogram(p, bins=10, range=(0, 1))[0].tolist(),
        "tokens_median": int(np.median([v["tokens"] for q in sc.values() for v in q.values()])),
    }  # fmt: skip
    gpu_h = wall / 3600
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    )
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
    )
    cfg = {
        "model": MODEL, "model_revision": MODEL_REV, "yev_client_revision": CLIENT_REV,
        "question_type": "noul", "instruction": INSTR, "windows": None, "split": "dev",
        "questions": len(qs), "pairs_scored": n_pairs, "candidates": str(RANKINGS.relative_to(ROOT)),  # noqa: E501
        "seed": 0, "bootstrap": 10000, "commit": sha.stdout.strip(), "dirty": dirty, "gpu": res["gpu"],  # noqa: E501
        "gpu_hours": round(gpu_h, 3), "usd": round(gpu_h * USD_HR, 2), "versions": res["versions"],
    }  # fmt: skip
    result = {"config": cfg, "table": table, "p_yes_distribution": dist,
              "latency_per_pair_ms": {"median": round(float(np.median(lat)) * 1000, 1),
                                      "p90": round(float(np.percentile(lat, 90)) * 1000, 1)},
              "load_s": res["load_s"], "scores": sc}  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=list), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "scores"},
            indent=1,
            ensure_ascii=False,
            default=list,
        )
    )

    import wandb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    rid = run_id("yev-rerank", "dev", MODEL_REV, str(len(qs)))
    run = wandb.init(entity=ENTITY, project="makor-search", id=rid, resume="allow",
                     name=f"yev-rerank/dev-{len(qs)}q", group="yev-rerank", job_type="dev-eval",
                     tags=["exploratory", "dev", "decision-model"], config=cfg)  # fmt: skip
    summ = {}
    for name, row in table.items():
        k = name.replace(" ", "_")
        summ |= {f"{k}/r@10": row["hit@10"], f"{k}/ndcg@10": row["ndcg@10"]}
        for m in ("d_r@10_vs_no_reranker", "d_r@10_vs_makor_rerank", "d_ndcg@10_vs_no_reranker",
                  "d_ndcg@10_vs_makor_rerank"):  # fmt: skip
            d, (lo, hi) = row[m]
            summ |= {f"{k}/{m}": d, f"{k}/{m}_lo": lo, f"{k}/{m}_hi": hi}
    summ |= {f"p_yes/{k}": v for k, v in dist.items() if not isinstance(v, list)}
    summ |= {"latency_ms_median": result["latency_per_pair_ms"]["median"], "load_s": res["load_s"]}
    run.summary.update(summ)
    art = wandb.Artifact("yev_rerank_dev", type="analysis")
    art.add_file(str(OUT))
    run.log_artifact(art)
    run.finish()
    print(f"W&B run {ENTITY}/makor-search/{rid}  -> {OUT}")
