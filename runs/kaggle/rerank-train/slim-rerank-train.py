# Reranker fine-tune (D50): LoRA on Qwen3-Reranker-0.6B, trained on questions written from
# pages of the slice filings (src/slim/data/rerank_questions.py), never on dev questions.
# 3-fold by filing: each fold's model is scored only on dev questions from filings it never
# trained on, so the three together give an honest dev score for all 45 questions. A last
# model trains on all filings and is saved as the adapter the search tool uses.
# Loss: softmax over 1 positive + 7 hard negatives (BM25, same filing, answer not printed).
# Inputs: rerank_train.jsonl, pages.json {page_id: text}, cands.jsonl, folds.json.
# Outputs: base.json, ft-fold{k}.json, ft-all.json (qid -> [[page_id, score]]), adapter/.
import glob
import json
import os
import random
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "peft"], check=True)
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
MAX_LEN, GROUP, EPOCHS, LR, SEED = 1024, 8, 2, 1e-4, 0
W = "/kaggle/working"
src = os.path.dirname(glob.glob("/kaggle/input/**/rerank_train.jsonl", recursive=True)[0])
train = [json.loads(l) for l in open(f"{src}/rerank_train.jsonl", encoding="utf-8")]
pages = json.load(open(f"{src}/pages.json", encoding="utf-8"))
cands = [json.loads(l) for l in open(f"{src}/cands.jsonl", encoding="utf-8")]
folds = json.load(open(f"{src}/folds.json"))  # dev qid -> fold
print(len(train), "train questions,", len(cands), "dev questions", flush=True)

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
tok = AutoTokenizer.from_pretrained(REPO, padding_side="left")


def cut(d):
    ids = tok(d, add_special_tokens=False)["input_ids"]
    return d if len(ids) <= MAX_LEN - 200 else tok.decode(ids[: MAX_LEN - 200])


CUT = {}


def text(q, pid):
    if pid not in CUT:
        CUT[pid] = cut(pages[pid])
    return f"{PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {CUT[pid]}{SUF}"


def load():
    m = AutoModelForSequenceClassification.from_pretrained(REPO, torch_dtype=torch.float32)
    m.config.pad_token_id = tok.pad_token_id
    return m.cuda()


@torch.no_grad()
def rank(m, qs, bs=8):
    m.eval()
    out, t0 = {}, time.time()
    for q in qs:
        ids = [p for p, _ in q["cands"]]
        s = []
        for i in range(0, len(ids), bs):
            x = tok(
                [text(q["question"], p) for p in ids[i : i + bs]],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                s += m(**x).logits.float().view(-1).tolist()
        out[q["qid"]] = sorted(([p, v] for p, v in zip(ids, s)), key=lambda z: -z[1])
    return out, (time.time() - t0) / max(1, len(qs))


def fit(rows):
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    m = get_peft_model(
        load(),
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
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
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR)
    steps = EPOCHS * len(rows)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 30) * max(0.0, 1 - s / steps)
    )
    scaler = torch.amp.GradScaler()
    m.train()
    n, tot = 0, 0.0
    for ep in range(EPOCHS):
        rng.shuffle(rows)
        for r in rows:
            negs = rng.sample(r["negatives"], min(GROUP - 1, len(r["negatives"])))
            x = tok(
                [text(r["question"], p) for p in [r["page"]] + negs],
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = m(**x).logits.float().view(1, -1)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(1, dtype=torch.long, device="cuda")
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            n, tot = n + 1, tot + loss.item()
            if n % 100 == 0:
                print(f"  step {n}/{steps} loss {tot / 100:.3f}", flush=True)
                tot = 0.0
    return m


t0 = time.time()
base = load()
res, spq = rank(base, cands)
json.dump(res, open(f"{W}/base.json", "w"))
print(f"base done, {spq:.1f} s/question", flush=True)
del base
torch.cuda.empty_cache()

for k in range(3):
    rows = [r for r in train if r["fold"] != k]
    held = [q for q in cands if folds[q["qid"]] == k]
    m = fit(list(rows))
    res, spq = rank(m, held)
    json.dump(res, open(f"{W}/ft-fold{k}.json", "w"))
    print(
        f"fold {k}: trained on {len(rows)}, scored {len(held)} dev, {spq:.1f} s/q, "
        f"{round(time.time() - t0)} s total",
        flush=True,
    )
    del m
    torch.cuda.empty_cache()

m = fit(list(train))
res, spq = rank(m, cands)
json.dump(res, open(f"{W}/ft-all.json", "w"))
m.save_pretrained(f"{W}/adapter")
print(f"all done, {spq:.1f} s/q, {round(time.time() - t0)} s total", flush=True)
