"""Page-image retriever LoRA pilots (docs/notes/vision_pilot_plan.md), exploratory, held-out;
paper 3's page-image training runs (D89, configs/p3/image-search-*.yaml) use the same trainer.

A chat VLM encodes a question (text) or a report page (image only) as the last token's final
hidden state (the Qwen3-VL-Embedding card's format and pooling); a LoRA on the language model
is trained with InfoNCE over in-batch and hard negatives, all pages of a batch from one report.
The held-out reports are ranked before (step 0) and after training, in the
`slim.eval.vision_search` format, then scored by `vision_search.report`.

    python -m slim.train.vision_lora run CFG --data DIR --out DIR [--smoke]   # GPU job
    uv run python -m slim.train.vision_lora report NAME          # data/processed/vision_pilot
    uv run --extra track python -m slim.train.vision_lora wandb NAME

DIR holds rows.jsonl (rerank_train_v2 rows), negs.jsonl (rerank_train_negs) and pdfs/*.pdf.
OUT gets base/ and lora/ (ranked.json.gz), ckpt/ (resume), adapter/, meta.json, history.json.
A config with `score_adapter: DIR` trains nothing: that saved adapter ranks the run's held-out
rows (a trained arm scored on other question sets, D92). A config with `distill` adds the KL
to a reranker's scores over each batch's pages (D89 item 8); DIR then also holds teacher.jsonl,
one line per question {qid, scores: [[page, logit]]} (slim.data.p3_sets distill_in / distill_out).
"""

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

PAGE_INSTR = "Represent the user's input."  # the card's default instruction
GEN = "<|im_start|>assistant\n"  # the card ends every input with the generation prompt


# ---------------------------------------------------------------- data (pure)


def page_num(pid: str) -> int:
    """`<filing>_p<N>`: N is the 1-based PDF page."""
    return int(pid.rsplit("_p", 1)[1])


def train_items(rows: list[dict], negs: list[dict]) -> list[dict]:
    """Training questions with, per gold page, its hard negatives hardest first."""
    by = defaultdict(dict)
    for g in negs:
        by[g["id"]][g["pos"][0]] = [p for p, _ in g["negs"]]
    out = []
    for r in rows:
        if r["held_out"]:
            continue
        pos = list(dict.fromkeys(r["positives"]))
        neg = {p: by[r["id"]].get(p, []) for p in pos}
        out.append({"id": r["id"], "filing": r["filing"], "question": r["question"],
                    "positives": pos, "negs": neg})  # fmt: skip
    return out


def schedule(items: list[dict], bs: int, epochs: int, hard_top: int, seed: int) -> list[list]:
    """Every step's batch, fixed up front from the seed (so a resumed run is the same run):
    `bs` questions of one report, each with one gold page drawn from its positives and one
    hard negative drawn from that page's `hard_top` hardest (None if it has none). A report's
    last partial batch is kept if it has at least 2 questions."""
    rng = random.Random(seed)
    steps = []
    for _ in range(epochs):
        by = defaultdict(list)
        for it in items:
            by[it["filing"]].append(it)
        batches = []
        for f in sorted(by):
            mine = by[f][:]
            rng.shuffle(mine)
            for i in range(0, len(mine), bs):
                chunk = mine[i : i + bs]
                if len(chunk) < 2:
                    continue
                b = []
                for it in chunk:
                    pos = rng.choice(it["positives"])
                    pool = it["negs"][pos][:hard_top]
                    b.append([it["id"], pos, rng.choice(pool) if pool else None])
                batches.append(b)
        rng.shuffle(batches)
        steps += batches
    return steps


def batch_pages(batch: list, gold: dict[str, set]) -> tuple[list[str], np.ndarray]:
    """The batch's page list (positives first, in question order, then hard negatives) and a
    questions x pages mask: True where page j is a gold page of question i other than its own
    positive column i (a false negative, excluded from the softmax). A page drawn twice keeps
    one column per draw; a duplicate of a question's own positive is masked too."""
    pages = [pos for _, pos, _ in batch] + [n for _, _, n in batch if n is not None]
    mask = np.zeros((len(batch), len(pages)), dtype=bool)
    for i, (qid, _, _) in enumerate(batch):
        for j, p in enumerate(pages):
            if j != i and p in gold[qid]:
                mask[i, j] = True
    return pages, mask


def info_nce(q, d, mask, tau: float):
    """InfoNCE of normalised queries q (B x D) against pages d (P x D), positive of query i in
    column i, masked columns removed."""
    import torch
    import torch.nn.functional as F

    s = (q @ d.T) / tau
    s = s.masked_fill(torch.as_tensor(mask, device=s.device), float("-inf"))
    return F.cross_entropy(s.float(), torch.arange(len(q), device=s.device))


def distill_kl(q, d, teacher, tau: float, temperature: float):
    """KL(teacher || student) over the batch's pages (D89 item 8): the softmax of a reranker's
    logits (questions x pages) / temperature against the student's softmax of cosine / tau.
    Nothing is masked: the teacher scores a question's other gold pages itself."""
    import torch.nn.functional as F

    logp = F.log_softmax(((q @ d.T) / tau).float(), dim=-1)
    p = F.softmax(teacher.float() / temperature, dim=-1)
    return F.kl_div(logp, p, reduction="batchmean")


def schedule_pairs(steps: list[list], gold: dict[str, set]) -> dict[str, list[str]]:
    """The pages each question meets in its batches, in first-seen order: every (question,
    page) pair a teacher has to score for a run's distillation."""
    out = defaultdict(dict)
    for b in steps:
        pages, _ = batch_pages(b, gold)
        for qid, _, _ in b:
            out[qid].update(dict.fromkeys(pages))
    return {q: list(p) for q, p in out.items()}


def lr_at(step: int, total: int, lr: float, warmup: float) -> float:
    w = max(1, round(warmup * total))
    return lr * (step + 1) / w if step < w else lr * max(0.0, (total - step) / (total - w))


# ---------------------------------------------------------------- rendering


def smart_resize(h: int, w: int, factor: int, min_pixels: int, max_pixels: int) -> tuple:
    """Qwen-VL's resize rule (qwen_vl_utils / Qwen2VLImageProcessor): sides to multiples of
    `factor`, aspect kept, pixel count inside [min_pixels, max_pixels]."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def _render_one(args) -> tuple[str, list[int]]:
    import pymupdf
    from PIL import Image

    pdf, nums, dpi, max_px, min_px, cache = args
    doc, filing, size = pymupdf.open(pdf), Path(pdf).stem, None
    for n in nums:
        f = Path(cache) / f"{filing}_p{n}.png"
        if f.exists():
            continue
        pix = doc[n - 1].get_pixmap(dpi=dpi)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        h, w = smart_resize(im.height, im.width, factor=32, min_pixels=min_px, max_pixels=max_px)
        im.resize((w, h), Image.BICUBIC).save(f)
        size = [w, h]
    return filing, size


def render(pages: dict[str, list[int]], pdf_dir: Path, cfg: dict, cache: Path, procs: int = 4):
    """150 DPI pymupdf render (as vision_search), then the card's smart_resize (factor 32) to
    at most cfg max_pixels, saved as PNG; the processor then runs with do_resize=False."""
    from multiprocessing import Pool

    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f, nums in sorted(pages.items()):  # split each report so the pool stays busy
        for k in range(0, len(nums), 40):
            jobs.append((str(pdf_dir / f"{f}.pdf"), nums[k : k + 40], cfg["dpi"],
                         cfg["max_pixels"], cfg["min_pixels"], str(cache)))  # fmt: skip
    with Pool(procs) as pool:
        return [s for s in pool.map(_render_one, jobs) if s[1]]


# ---------------------------------------------------------------- model


def patch_embed_as_matmul(pe) -> None:
    """The Qwen-VL patch embedding is a Conv3d with kernel = stride over pre-cut patches, i.e.
    one matmul. torch 2.9's cuDNN path ran it at ~20 s per page in bf16 on an L40S (82 s for 4
    pages, vs 0.00 s as a matmul; max |diff| 0.016, bf16 rounding; 2026-12-03), so run the
    same weights as F.linear. Same math, same parameters."""
    import torch.nn.functional as F

    conv = pe.proj
    assert tuple(conv.kernel_size) == tuple(conv.stride) and not any(conv.padding)
    n_in = conv.weight[0].numel()

    def forward(hidden_states):
        w = conv.weight.view(conv.out_channels, n_in)
        x = hidden_states.view(-1, n_in).to(w.dtype)
        return F.linear(x, w, conv.bias)

    pe.forward = forward


class Encoder:
    """Processor + model; `encode` returns L2-normalised last-token vectors."""

    def __init__(self, cfg: dict, cache: Path):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.cfg, self.cache, self.torch = cfg, cache, torch
        self.dtype = getattr(torch, cfg["dtype"])
        self.proc = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])
        self.proc.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            cfg["model"], revision=cfg["revision"], dtype=self.dtype,
            attn_implementation=cfg["attn"],
        ).to("cuda")  # fmt: skip
        self.model.config.use_cache = False
        patch_embed_as_matmul(self.model.visual.patch_embed)
        if cfg.get("vision_fp32"):  # D89 build #2: tower in fp32 (run without bf16 autocast)
            self.model.visual.float()

    def text(self, instr: str, question: str | None) -> str:
        content = [{"type": "text", "text": question}] if question else [{"type": "image"}]
        conv = [{"role": "system", "content": [{"type": "text", "text": instr}]},
                {"role": "user", "content": content}]  # fmt: skip
        s = self.proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        return s + GEN

    def inputs(self, questions: list[str] | None = None, pages: list[str] | None = None):
        from PIL import Image

        if questions is not None:
            texts = [self.text(self.cfg["query_instruction"], q) for q in questions]
            kw = dict(truncation=True, max_length=self.cfg["query_max_len"])
            return self.proc(text=texts, padding=True, return_tensors="pt", **kw).to("cuda")
        texts = [self.text(PAGE_INSTR, None) for _ in pages]
        imgs = [Image.open(self.cache / f"{p}.png").convert("RGB") for p in pages]
        x = self.proc(text=texts, images=imgs, padding=True, do_resize=False, return_tensors="pt")
        return x.to("cuda")

    def encode(self, x, model=None):
        import torch.nn.functional as F

        out = (model or self.model)(**x).last_hidden_state
        last = x["attention_mask"].sum(1) - 1  # right padding
        v = out[self.torch.arange(len(out), device=out.device), last]
        return F.normalize(v.float(), dim=-1)


def rank(enc: Encoder, held: list[dict], pages: dict[str, list[int]], cfg: dict, model=None):
    """Top-k [[page_id, score]] per question, inside each question's report; timings."""
    torch = enc.torch
    ranked, timing = {}, {}
    m = model or enc.model
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=enc.dtype):
        for f, nums in sorted(pages.items()):
            ids = [f"{f}_p{n}" for n in nums]
            mine = [q for q in held if q["filing"] == f]
            t = time.time()
            bs = cfg["eval_batch_pages"]
            P = torch.cat([enc.encode(enc.inputs(pages=ids[i : i + bs]), m)
                           for i in range(0, len(ids), bs)])  # fmt: skip
            timing[f"{f}/pages_s"] = round(time.time() - t, 1)
            t = time.time()
            qs = [q["question"] for q in mine]
            Q = torch.cat([enc.encode(enc.inputs(questions=qs[i : i + 32]), m)
                           for i in range(0, len(qs), 32)])  # fmt: skip
            timing[f"{f}/queries_s"] = round(time.time() - t, 1)
            if not (torch.isfinite(P).all() and torch.isfinite(Q).all()):
                raise FloatingPointError(f"{f}: non-finite eval vectors")
            S = (Q @ P.T).cpu()
            for i, q in enumerate(mine):
                top = torch.argsort(-S[i])[: cfg["top_k"]].tolist()
                ranked[q["id"]] = [[ids[j], round(float(S[i, j]), 5)] for j in top]
            print(f, len(ids), "pages", len(mine), "questions", timing, flush=True)
    return ranked, timing


def _model_sha(cfg: dict) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(cfg["model"], revision=cfg["revision"]).sha
    except Exception:  # noqa: BLE001 (offline: the revision in cfg stands)
        return None


def _write_ranked(d: Path, ranked: dict, timing: dict):
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "ranked.json.gz", "wt", encoding="utf-8") as f:
        json.dump(ranked, f)
    (d / "timing.json").write_text(json.dumps(timing))


def run(cfg_path: str, data: str, out: str, smoke: bool = False) -> None:
    import torch
    import transformers
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    T0 = time.time()
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = [json.loads(x) for x in (data / "rows.jsonl").open(encoding="utf-8")]
    negs = [json.loads(x) for x in (data / "negs.jsonl").open(encoding="utf-8")]
    items = train_items(rows, negs)
    held = [r for r in rows if r["held_out"]]
    gold = {r["id"]: set(r["positives"]) for r in rows}
    qtext = {r["id"]: r["question"] for r in rows}
    steps = schedule(items, cfg["batch"], cfg["epochs"], cfg["hard_top"], seed)
    if cfg.get("max_steps"):  # a fixed step budget on a larger set (D89 data curve)
        steps = steps[: cfg["max_steps"]]
    if cfg.get("score_adapter"):  # no training: a trained adapter ranks this run's held-out rows
        steps = []
    import pymupdf

    n_pages = {f: len(pymupdf.open(data / "pdfs" / f"{f}.pdf"))
               for f in sorted({q["filing"] for q in held})}  # fmt: skip
    eval_pages = {f: list(range(1, n + 1)) for f, n in n_pages.items()}
    if smoke:  # a few steps and a small eval: checks the job end to end and times it
        steps = steps[: cfg["smoke_steps"]]
        f0 = sorted(n_pages)[0]
        held = [q for q in held if q["filing"] == f0][: cfg["smoke_questions"]]
        g = {page_num(p) for q in held for p in q["positives"]}
        eval_pages = {f0: sorted(g | set(range(1, cfg["smoke_pages"] + 1)))}
    teach = None
    if cfg.get("distill"):  # a reranker's logit for every (question, page) of the schedule
        teach = {}
        for x in (data / "teacher.jsonl").open(encoding="utf-8"):
            r = json.loads(x)
            teach[r["qid"]] = dict(r["scores"])
        miss = sum(p not in teach.get(q, {})
                   for q, ps in schedule_pairs(steps, gold).items() for p in ps)  # fmt: skip
        if miss:
            raise ValueError(f"{miss} (question, page) pairs of the schedule have no teacher score")
    need = defaultdict(set)
    for b in steps:
        for _, pos, neg in b:
            for p in (pos, neg):
                if p:
                    need[p.rsplit("_p", 1)[0]].add(page_num(p))
    for f, nums in eval_pages.items():
        need[f] |= set(nums)
    cache = Path(cfg.get("cache_dir", "/tmp/pages"))
    t = time.time()
    sizes = render({f: sorted(v) for f, v in need.items()}, data / "pdfs", cfg, cache)
    timing = {"render_s": round(time.time() - t, 1)}
    print(f"rendered {sum(map(len, need.values()))} pages in {timing['render_s']} s", flush=True)

    enc = Encoder(cfg, cache)
    print(torch.cuda.get_device_name(), "loaded", round(time.time() - T0), "s", flush=True)
    if cfg.get("eval_base", True) and not (out / "base" / "ranked.json.gz").exists():
        ranked, tm = rank(enc, held, eval_pages, cfg)
        _write_ranked(out / "base", ranked, tm)
    lc = cfg["lora"]
    model = get_peft_model(enc.model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_regex"]))  # fmt: skip
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable", n_lora, flush=True)
    if cfg.get("score_adapter"):
        from safetensors.torch import load_file

        state = load_file(Path(cfg["score_adapter"]) / "adapter_model.safetensors")
        res = set_peft_model_state_dict(model, state)
        if res.unexpected_keys or len(state) != len(get_peft_model_state_dict(model)):
            raise ValueError(f"{cfg['score_adapter']} does not fit this config's LoRA")
        print(f"loaded {len(state)} adapter tensors from {cfg['score_adapter']}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    fp16 = cfg["dtype"] == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    hist, step0 = [], 0
    ck = out / "ckpt" / "state.pt"
    if not ck.exists() and cfg.get("resume_from") and Path(cfg["resume_from"]).exists():
        ck = Path(cfg["resume_from"])
    if ck.exists():
        st = torch.load(ck, map_location="cuda", weights_only=False)
        set_peft_model_state_dict(model, st["lora"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        hist, step0 = st["hist"], st["step"]
        print(f"resumed at step {step0}", flush=True)
    deadline = T0 + cfg["stop_h"] * 3600
    total = len(steps)
    model.train()
    t_train = time.time()
    step = step0
    for step in range(step0, total):
        if time.time() > deadline:
            print("hit the time limit at step", step, flush=True)
            break
        t = time.time()
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, total, cfg["lr"], cfg["warmup"])
        b = steps[step]
        pages, mask = batch_pages(b, gold)
        with torch.autocast("cuda", dtype=enc.dtype):
            q = enc.encode(enc.inputs(questions=[qtext[qid] for qid, _, _ in b]), model)
            d = enc.encode(enc.inputs(pages=pages), model)
            loss = info_nce(q, d, mask, cfg["tau"])
            kl = None
            if teach:
                ts = torch.tensor([[teach[qid][p] for p in pages] for qid, _, _ in b],
                                  device=q.device)  # fmt: skip
                kl = distill_kl(q, d, ts, cfg["tau"], cfg["distill"]["temperature"])
                loss = loss + cfg["distill"]["weight"] * kl
        ok = bool(torch.isfinite(loss))
        opt.zero_grad(set_to_none=True)
        if ok:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
            scale0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = fp16 and scaler.get_scale() < scale0  # GradScaler skipped an inf step
        else:
            gn, skipped = float("nan"), True
        hist.append({"step": step, "loss": float(loss) if ok else None, "gn": gn,
                     "lr": opt.param_groups[0]["lr"], "skipped": bool(skipped),
                     "s": round(time.time() - t, 2), "pages": len(pages)})  # fmt: skip
        if kl is not None and ok:
            hist[-1]["kl"] = float(kl)  # the distillation part of the loss
        if step % 10 == 0 or step == total - 1:
            print(json.dumps(hist[-1]), f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                  flush=True)  # fmt: skip
        if (step + 1) % cfg["ckpt_every"] == 0 and not smoke:
            ck = out / "ckpt" / "state.pt"
            ck.parent.mkdir(exist_ok=True)
            torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "hist": hist, "step": step + 1},
                       ck.with_suffix(".tmp"))  # fmt: skip
            os.replace(ck.with_suffix(".tmp"), ck)
        ev = cfg.get("eval_every")  # score held-out along the way (learning curve)
        if ev and (step + 1) % ev == 0 and step + 1 < total and not smoke:
            model.save_pretrained(out / f"adapter_s{step + 1}")
            ranked, tm = rank(enc, held, eval_pages, cfg, model)
            _write_ranked(out / f"lora_s{step + 1}", ranked, tm)
            model.train()
            print(f"scored held-out at step {step + 1}", flush=True)
    done = len(hist) and hist[-1]["step"] == total - 1
    timing["train_s"] = round(time.time() - t_train, 1)
    model.save_pretrained(out / "adapter")
    ranked, tm = rank(enc, held, eval_pages, cfg, model)
    _write_ranked(out / "lora", ranked, tm)
    (out / "history.json").write_text(json.dumps(hist))
    n_skip = sum(h["skipped"] for h in hist)
    wall = time.time() - T0
    import peft

    meta = {"cfg": cfg, "smoke": smoke, "steps_total": total, "steps_done": len(hist),
            "finished": bool(done), "skipped_steps": n_skip, "trainable_params": n_lora,
            "train_questions": len(items), "held_questions": len(held),
            "eval_pages": {f: len(v) for f, v in eval_pages.items()}, "image_px": sizes[:3],
            "timing": timing | {"wall_s": round(wall, 1)},
            "sec_per_step": round(sum(h["s"] for h in hist[-50:]) / max(1, len(hist[-50:])), 2),
            "model_sha": _model_sha(cfg),
            "gpu": torch.cuda.get_device_name(), "gpu_hours_this_session": round(wall / 3600, 3),
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__, "pymupdf": pymupdf.__version__}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {wall:.0f} s; skipped {n_skip}/{len(hist)} steps", flush=True)


# ---------------------------------------------------------------- scoring + W&B (local)


def _root():
    from slim.eval.search_test import PROC

    return PROC / "vision_pilot"


def report(name: str) -> None:
    """Score <name>/lora (and <name>/base) with vision_search.report; the earlier off-the-shelf
    8B vision rows and, for lora, the same model untrained ride along as extra arms."""
    from slim.eval import vision_search as vs

    d = _root() / name
    meta = json.loads((d / "meta.json").read_text())
    for arm in ("base", "lora"):
        if not (d / arm / "ranked.json.gz").exists():
            continue
        extra = {}
        for other in ("nemotron-colembed-8b", "qwen3-vl-embedding-8b"):
            with gzip.open(vs.OUT / other / "ranked.json.gz", "rt", encoding="utf-8") as f:
                extra[f"vision {other} (untrained)"] = {
                    k: [p for p, _ in v] for k, v in json.load(f).items()
                }
        if arm == "lora" and (d / "base" / "ranked.json.gz").exists():
            with gzip.open(d / "base" / "ranked.json.gz", "rt", encoding="utf-8") as f:
                extra[f"vision {name} untrained"] = {
                    k: [p for p, _ in v] for k, v in json.load(f).items()
                }
        (d / arm / "meta.json").write_text(json.dumps(meta | {"arm": arm}))
        print(f"== {name}/{arm}")
        vs.report(arm, root=d, extra=extra)


def stamp(name: str, where: str = "kaggle", prev_gpu_hours: str = "0") -> None:
    """After pulling a Kaggle run: commit, dirty flag and GPU-hours (this session + earlier
    sessions of a resumed run) into meta.json (the Modal entrypoint does this itself)."""
    import subprocess

    d = _root() / name
    meta = json.loads((d / "meta.json").read_text())
    git = ["git", "-C", str(d.parents[2])]
    sha = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run([*git, "status", "--porcelain", "src", "runs", "configs"],
                           capture_output=True, text=True).stdout.strip() != ""  # fmt: skip
    gpu_h = round(float(prev_gpu_hours) + meta["gpu_hours_this_session"], 3)
    meta |= {"commit": sha.strip(), "dirty": dirty, "where": where, "gpu_hours": gpu_h}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(name, meta["commit"][:7], "dirty" if dirty else "", meta["gpu_hours"], "GPU-h")


def gate(r10: float) -> str:
    return "go" if r10 >= 0.682 else "promising" if r10 >= 0.40 else "no-go"


def wandb(name: str) -> None:
    import hashlib

    import wandb as wb
    from slim.eval.track import ENTITY, load_env

    load_env()
    d = _root() / name
    meta = json.loads((d / "meta.json").read_text())
    hist = json.loads((d / "history.json").read_text())
    res = {a: json.loads((d / a / "report.json").read_text(encoding="utf-8"))
           for a in ("base", "lora") if (d / a / "report.json").exists()}  # fmt: skip
    sha = hashlib.sha256((d / "lora" / "ranked.json.gz").read_bytes()).hexdigest()
    rid = hashlib.sha1(f"vision_pilot|{name}|{sha}".encode()).hexdigest()[:12]
    grp = meta["cfg"].get("wandb_group")  # paper 3's training runs (D89); a pilot has none
    tags = ["held-out", "vision"] if grp else ["exploratory", "held-out", "vision", "pilot"]
    run = wb.init(entity=ENTITY, project="makor-search", id=rid,
                  name=f"{grp or 'vision-pilot'}/{name}", group=grp or "vision", tags=tags,
                  resume="allow", config={**meta["cfg"], "commit": meta.get("commit"),
                  "dirty": meta.get("dirty"), "seed": meta["cfg"]["seed"], "gpu": meta["gpu"],
                  "gpu_hours": meta.get("gpu_hours"), "versions": meta["versions"],
                  "plan": meta["cfg"].get("plan", "docs/notes/vision_pilot_plan.md"),
                  "split": "held-out"})  # fmt: skip
    for h in hist:
        row = {"train/loss": h["loss"], "train/grad_norm": h["gn"], "train/lr": h["lr"],
               "train/skipped": int(h["skipped"]), "train/sec": h["s"]}  # fmt: skip
        run.log(row, step=h["step"])
    flat = {"steps_done": meta["steps_done"], "skipped_steps": meta["skipped_steps"],
            "gpu_hours": meta.get("gpu_hours"), "max_mem_gb": meta["max_mem_gb"]}  # fmt: skip
    for a, r in res.items():
        me = r["arms"][f"vision {a}"]
        flat |= {f"{a}/{m}": me[m] for m in ("r@10", "r@20", "ndcg@10")}
        flat |= {f"{a}/r@10_lo": me["r@10_ci"][0], f"{a}/r@10_hi": me["r@10_ci"][1]}
        for other, c in r["vision_minus"].items():
            x = c["r@10"]
            k = f"{a}_minus/{other}/r@10"
            flat |= {f"{k}/d": x["d"], f"{k}/lo": x["ci_clustered"][0],
                     f"{k}/hi": x["ci_clustered"][1]}  # fmt: skip
        for f, v in r["top1_concentration"].items():
            flat[f"{a}/top1_share/{f}"] = v[f"vision {a}"]["share"]
    if "lora" in res and not grp:  # the pilots' go / promising rule
        flat["gate"] = gate(res["lora"]["arms"]["vision lora"]["r@10"])
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("cfg")
        ap.add_argument("--data", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--smoke", action="store_true")
        a = ap.parse_args()
        run(a.cfg, a.data, a.out, a.smoke)
    else:
        {"report": report, "wandb": wandb, "stamp": stamp}[sys.argv[1]](*sys.argv[2:])
