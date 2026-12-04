# Exploratory vision first stage (docs/notes/vision_search_plan.md): an off-the-shelf page-image
# retriever ranks every page of the 3 held-out reports for the 504 held-out questions, inside
# each question's own report. Pages are rendered here with pymupdf; settings come from the YAML
# (kind: nemotron = multi-vector MaxSim, qwen3vl-embed = single-vector cosine).
# Out: data/processed/vision_search/<name>[-smoke]/{ranked.json.gz, meta.json}
#   ranked.json.gz  {qid: [[page_id, score] x top_k]}
# Score afterwards: uv run python -m slim.eval.vision_search report <name>
# Run: uvx modal run runs/modal_jobs/vision_search.py [--cfg configs/vision/X.yaml] [--smoke 5]
import json
import subprocess
import sys
import time
from pathlib import Path

import modal
import yaml

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
sys.path.insert(0, str(ROOT / "src"))
CFG = "configs/vision/nemotron-colembed-8b.yaml"
_cfg_path = ROOT / CFG if (ROOT / CFG).exists() else Path("/root/cfg.yaml")
GPU = yaml.safe_load(_cfg_path.read_text())["gpu"]
FA = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
      "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl")  # fmt: skip

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==4.57.3",
        "accelerate",
        "datasets",
        "pymupdf==1.28.2",
        "qwen-vl-utils==0.0.14",
        "pillow",
        "pyyaml",
        "numpy",
        FA,
    )  # fmt: skip
    .add_local_file(ROOT / CFG, "/root/cfg.yaml")
)
app = modal.App("makor-vision-search")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=3 * 3600, memory=65536,
              volumes={"/root/.cache/huggingface": hf_cache})  # fmt: skip
def rank(cfg: dict, pdfs: dict[str, bytes], pages: dict[str, list[int]], qs: list[dict]) -> dict:
    """pdfs: filing -> bytes; pages: filing -> 1-based page numbers to rank; qs: id, filing,
    question. Returns the top_k [[page_id, score]] per question, timings, versions."""
    import pymupdf
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel

    dtype = getattr(torch, cfg["dtype"])
    if cfg["kind"] == "nemotron":  # model card: forward_images / forward_queries / get_scores
        model = AutoModel.from_pretrained(
            cfg["model"], revision=cfg["revision"], device_map="cuda", trust_remote_code=True,
            torch_dtype=dtype, attn_implementation=cfg["attn"],
        ).eval()  # fmt: skip

        def enc_pages(imgs):
            return model.forward_images(imgs, batch_size=cfg["batch_pages"])

        def enc_queries(texts):
            return model.forward_queries(texts, batch_size=cfg["batch_queries"])

        def score(Q, P):
            return model.get_scores(Q, P, batch_size=cfg["score_batch"])
    else:  # "qwen3vl-embed": the card's transformers script, scripts/qwen3_vl_embedding.py
        from huggingface_hub import snapshot_download

        local = snapshot_download(cfg["model"], revision=cfg["revision"])
        sys.path.insert(0, local)
        from scripts.qwen3_vl_embedding import Qwen3VLEmbedder

        emb = Qwen3VLEmbedder(model_name_or_path=local, max_pixels=cfg["max_pixels"],
                              torch_dtype=dtype, attn_implementation=cfg["attn"])  # fmt: skip

        def batched(items, bs):
            out = [emb.process(items[i : i + bs]).float().cpu() for i in range(0, len(items), bs)]
            return torch.cat(out)

        def enc_pages(imgs):  # documents: default instruction ("Represent the user's input.")
            return batched([{"image": im} for im in imgs], cfg["batch_pages"])

        def enc_queries(texts):
            qi = cfg["query_instruction"]
            return batched([{"text": t, "instruction": qi} for t in texts], cfg["batch_queries"])

        def score(Q, P):
            return Q @ P.T

    hf_cache.commit()
    ranked, timing, sizes = {}, {}, {}
    for filing, nums in sorted(pages.items()):
        mine = [q for q in qs if q["filing"] == filing]
        doc = pymupdf.open(stream=pdfs[filing], filetype="pdf")
        t0 = time.time()
        imgs = []
        for n in nums:
            pix = doc[n - 1].get_pixmap(dpi=cfg["dpi"])
            imgs.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        sizes[filing] = [imgs[0].size, imgs[-1].size]
        timing[f"{filing}/render_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        P = enc_pages(imgs)
        timing[f"{filing}/pages_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        Q = enc_queries([q["question"] for q in mine])
        timing[f"{filing}/queries_s"] = round(time.time() - t0, 1)
        S = score(Q, P).float().cpu()
        assert torch.isfinite(S).all(), f"{filing}: non-finite scores"
        ids = [f"{filing}_p{n}" for n in nums]
        for qi, q in enumerate(mine):
            top = torch.argsort(-S[qi])[: cfg["top_k"]].tolist()
            ranked[q["id"]] = [[ids[j], float(S[qi, j])] for j in top]
        print(filing, len(nums), "pages", len(mine), "questions", timing, flush=True)
        del P, Q, S, imgs
        torch.cuda.empty_cache()
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "pymupdf": pymupdf.__version__, "gpu": torch.cuda.get_device_name()}  # fmt: skip
    return {"ranked": ranked, "timing": timing, "versions": versions, "image_px": sizes}


@app.local_entrypoint()
def main(cfg: str = CFG, smoke: int = 0):
    from slim.eval.vision_search import OUT, held_questions, pdf_path

    c = yaml.safe_load((ROOT / cfg).read_text())
    qs = held_questions()
    if smoke:
        qs = qs[:smoke]
    filings = sorted({q["filing"] for q in qs})
    pdfs = {f: pdf_path(f).read_bytes() for f in filings}
    import pymupdf

    n_pages = {f: len(pymupdf.open(pdf_path(f))) for f in filings}
    if smoke:  # gold pages plus the first pages: checks the job end to end, cheaply
        gold = {f: {int(p.rsplit("_p", 1)[1]) for q in qs if q["filing"] == f
                    for p in q["positives"]} for f in filings}  # fmt: skip
        pages = {f: sorted(gold[f] | set(range(1, c["smoke_extra_pages"] + 1))) for f in filings}
    else:
        pages = {f: list(range(1, n_pages[f] + 1)) for f in filings}
    slim_qs = [{"id": q["id"], "filing": q["filing"], "question": q["question"]} for q in qs]
    t0 = time.time()
    res = rank.remote(c, pdfs, pages, slim_qs)
    wall = round(time.time() - t0, 1)
    d = OUT / (c["name"] + ("-smoke" if smoke else ""))
    d.mkdir(parents=True, exist_ok=True)
    import gzip

    with gzip.open(d / "ranked.json.gz", "wt", encoding="utf-8") as f:
        json.dump(res["ranked"], f)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "runs", "configs"],
                           capture_output=True, text=True).stdout.strip() != ""  # fmt: skip
    meta = {"cfg": c, "cfg_path": cfg, "smoke": smoke, "commit": sha.strip(), "dirty": dirty,
            "date": time.strftime("%Y-%m-%d %H:%M"), "questions": len(qs),
            "pages": {f: len(v) for f, v in pages.items()}, "pdf_pages": n_pages,
            "wall_s": wall, "timing": res["timing"], "versions": res["versions"],
            "image_px": res["image_px"]}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {d}: {len(res['ranked'])} questions, wall {wall} s")
