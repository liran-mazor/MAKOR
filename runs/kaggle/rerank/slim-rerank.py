# Reranker test for the search tool (Q10): bge-reranker-v2-m3 vs Qwen3-Reranker-4B, each
# rescoring the same hybrid top-N candidates per dev question. fp16 on a Kaggle T4.
# Input cands.jsonl: {qid, question, cands: [[page_id, text], ...]} in first-stage order.
# Output <name>.json: qid -> [[page_id, score], ...] sorted by score.
# v1 ran both; Qwen hit a sentence-transformers chat-template error in CrossEncoder, so Qwen
# now runs through plain transformers (the model card's "Updated Transformers Usage").
import glob
import json
import subprocess
import sys
import time

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers"], check=True
)
import torch
from sentence_transformers import CrossEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RUN = ["hebrew-qa-reranker"]  # bge v1, qwen v2; ElyKok/hebrew-qa-reranker (bge-m3 tuned on HeQ) v3
MAX_LEN = 2048  # tokens per (question, page) pair
src = glob.glob("/kaggle/input/**/cands.jsonl", recursive=True)[0]
qs = [json.loads(l) for l in open(src, encoding="utf-8")]
print(len(qs), "questions", sum(len(q["cands"]) for q in qs), "pairs", flush=True)

QWEN_PRE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
QWEN_SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = (
    "Given a question about a Hebrew financial report, retrieve the report page that "
    "contains the figures needed to answer it"
)


def cutter(tok):  # cut the page itself, so Qwen's closing prompt is never truncated away
    def cut(d):
        ids = tok(d, add_special_tokens=False)["input_ids"]
        return d if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])

    return cut


def bge(repo="BAAI/bge-reranker-v2-m3"):
    m = CrossEncoder(
        repo, device="cuda", max_length=MAX_LEN, model_kwargs={"torch_dtype": torch.float16}
    )
    cut = cutter(m.tokenizer)
    return lambda q, docs: m.predict(
        [[q, cut(d)] for d in docs], batch_size=8, show_progress_bar=False
    ).tolist()


def qwen():
    repo = "tomaarsen/Qwen3-Reranker-4B-seq-cls"
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
    m = (
        AutoModelForSequenceClassification.from_pretrained(repo, torch_dtype=torch.float16)
        .cuda()
        .eval()
    )
    cut = cutter(tok)

    @torch.no_grad()
    def score(q, docs, bs=2):
        out = []
        texts = [
            f"{QWEN_PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {cut(d)}{QWEN_SUF}"
            for d in docs
        ]
        for i in range(0, len(texts), bs):
            x = tok(texts[i : i + bs], padding=True, return_tensors="pt").to("cuda")
            out += m(**x).logits.float().view(-1).tolist()
        return out

    return score


for name in RUN:
    t0 = time.time()
    score = {
        "bge-reranker-v2-m3": bge,
        "qwen3-reranker-4b": qwen,
        "hebrew-qa-reranker": lambda: bge("ElyKok/hebrew-qa-reranker"),
    }[name]()
    out = {}
    for q in qs:
        s = score(q["question"], [t for _, t in q["cands"]])
        out[q["qid"]] = sorted(
            ([pid, sc] for (pid, _), sc in zip(q["cands"], s)), key=lambda x: -x[1]
        )
    nan = any(x != x for v in out.values() for _, x in v)
    json.dump(out, open(f"/kaggle/working/{name}.json", "w"))
    print(name, "done", round(time.time() - t0), "s", "NAN" if nan else "", flush=True)
    torch.cuda.empty_cache()
