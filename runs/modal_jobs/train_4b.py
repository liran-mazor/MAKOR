# LoRA on Qwen3-Reranker-4B (D52 steps 3-5): one run per data share (25/50/100% of the
# training questions), all three in parallel on H100s. Softmax cross-entropy over one positive
# and 7 of its hard negatives (one group per positive, from `rerank_train_data negs`).
# Each run scores the 3 held-out reports' questions on their hybrid+ctx top-50 at LoRA scale
# 1.0 and 0.5 (WiSE-FT blend); the 25% run also scores the untuned model through the same
# code, so the paired comparison is like for like. Adapters go to the Modal volume.
# Run: uvx modal run runs/modal_jobs/train_4b.py --data data/processed/train_search
# Seed repeats (D65): add --fracs 1.0 --seed 1 (run tag gets -s1).
import json
import random
import subprocess
import time
from pathlib import Path

import modal

REPO = "tomaarsen/Qwen3-Reranker-4B-seq-cls"  # the official 4B with its yes/no head as one logit
CFG = {
    "max_len": 2048,
    "group": 8,
    "accum": 4,
    "lr": 1e-4,
    "epochs": 1,
    "r": 16,
    "alpha": 32,
    "warmup": 30,
    "seed": 0,
    "scales": [1.0, 0.5],
}
app = modal.App("slim-train-4b")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch", "transformers", "peft", "accelerate"
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("makor-rerank-runs", create_if_missing=True)

PRE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = (
    "Given a question about a Hebrew financial report, retrieve the report page that "
    "contains the figures needed to answer it"
)


@app.function(
    image=image,
    gpu="H100",
    timeout=6 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
)
def train(
    frac: float, groups: list[dict], pages: dict, held: list[dict], tag: str, seed: int = 0
) -> dict:
    import peft
    import torch
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model
    from peft.helpers import rescale_adapter_scale
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    c, t0 = CFG | {"seed": seed}, time.time()
    rng = random.Random(c["seed"])
    torch.manual_seed(c["seed"])
    tok = AutoTokenizer.from_pretrained(REPO, padding_side="left")
    cut_cache: dict[str, str] = {}

    def text(q: str, pid: str) -> str:  # cut the page, never the closing prompt (as on dev)
        if pid not in cut_cache:
            ids = tok(pages[pid], add_special_tokens=False)["input_ids"]
            keep = c["max_len"] - 256
            cut_cache[pid] = pages[pid] if len(ids) <= keep else tok.decode(ids[:keep])
        return f"{PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {cut_cache[pid]}{SUF}"

    def batch(texts):
        return tok(
            texts, padding=True, truncation=True, max_length=c["max_len"], return_tensors="pt"
        ).to("cuda")

    m = AutoModelForSequenceClassification.from_pretrained(REPO, torch_dtype=torch.bfloat16)
    m.config.pad_token_id = tok.pad_token_id
    m = m.cuda()

    @torch.no_grad()
    def rank(model) -> dict:
        model.eval()
        out = {}
        for q in held:
            s = []
            for i in range(0, len(q["cands"]), 16):
                ids = q["cands"][i : i + 16]
                x = batch([text(q["question"], p) for p in ids])
                s += model(**x).logits.float().view(-1).tolist()
            out[q["qid"]] = [
                p for _, p in sorted(zip(s, q["cands"], strict=True), key=lambda x: -x[0])
            ]
        return out

    # questions, not groups, are sampled, so both positives of a question stay together
    qids = sorted({g["id"] for g in groups})
    rng.shuffle(qids)
    chosen = set(qids[: round(frac * len(qids))])
    rows = [g for g in groups if g["id"] in chosen and g["negs"]]
    m = get_peft_model(
        m,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=c["r"],
            lora_alpha=c["alpha"],
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=c["lr"])
    steps = c["epochs"] * len(rows) // c["accum"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / c["warmup"]) * max(0.0, 1 - s / steps)
    )
    log, tot = [], 0.0
    m.train()
    n = 0
    for _ in range(c["epochs"]):
        rng.shuffle(rows)
        for r in rows:
            negs = rng.sample([p for p, _ in r["negs"]], min(c["group"] - 1, len(r["negs"])))
            x = batch([text(r["question"], p) for p in [r["pos"][0], *negs]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m(**x).logits.float().view(1, -1)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(1, dtype=torch.long, device="cuda")
            )
            (loss / c["accum"]).backward()
            tot += loss.item()
            n += 1
            if n % c["accum"] == 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if n % 200 == 0:
                log.append({"group": n, "loss": round(tot / 200, 4), "s": round(time.time() - t0)})
                print(f"[{frac}] group {n}/{len(rows)} loss {tot / 200:.3f}", flush=True)
                tot = 0.0
    train_s = time.time() - t0
    out_dir = Path(f"/runs/{tag}/frac{frac}")
    m.save_pretrained(out_dir / "adapter")
    ranked = {}
    for sc in c["scales"]:
        with rescale_adapter_scale(m, sc):
            ranked[f"scale{sc}"] = rank(m)
    if frac == 0.25 or c.get("rank_base"):
        with m.disable_adapter():
            ranked["base"] = rank(m)
    meta = {
        "frac": frac,
        "groups": len(rows),
        "questions": len(chosen),
        "train_s": round(train_s),
        "total_s": round(time.time() - t0),
        "cfg": c,
        "versions": {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "peft": str(peft.__version__),
        },
        "log": log,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    runs_vol.commit()
    print(f"[{frac}] done: train {train_s / 60:.0f} min, total {meta['total_s'] / 60:.0f} min")
    return {"meta": meta, "ranked": ranked}


@app.local_entrypoint()
def main(data: str, fracs: str = "0.25,0.5,1.0", smoke: int = 0, seed: int = 0):
    d = Path(data)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    tag = f"{time.strftime('%Y%m%d-%H%M')}-{sha.stdout.strip()}" + ("-smoke" if smoke else "")
    tag += f"-s{seed}" if seed else ""
    negs = (d.parent / "rerank_train_negs.jsonl").open(encoding="utf-8")
    groups = [json.loads(line) for line in negs]
    pages = json.loads((d / "modal" / "pages.json").read_text(encoding="utf-8"))
    ranked = json.loads((d / "hybrid+ctx.json").read_text(encoding="utf-8"))
    qs = [json.loads(line) for line in (d.parent / "rerank_train_v2.jsonl").open(encoding="utf-8")]
    held = [
        {"qid": q["id"], "question": q["question"], "cands": ranked[q["id"]][:50]}
        for q in qs
        if q["held_out"]
    ]
    if smoke:  # a few groups and held-out questions, to catch errors before paying for hours
        groups, held = groups[: smoke * 8], held[:smoke]
    fr = [float(f) for f in fracs.split(",")]
    out_dir = d / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    args = [(f, groups, pages, held, tag, seed) for f in fr]
    for f, res in zip(fr, train.starmap(args), strict=True):
        for name, r in res["ranked"].items():
            (out_dir / f"frac{f}-{name}.json").write_text(json.dumps(r), encoding="utf-8")
        (out_dir / f"frac{f}-meta.json").write_text(json.dumps(res["meta"], indent=1))
    print(f"wrote {out_dir}")
