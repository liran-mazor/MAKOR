# Teacher scores for fine-tuning BGE-M3 (D65 step 3): the LoRA 4B reranker (D52, run
# 20261120-1412-2568b7b/frac1.0) scores every training question's gold pages and negative pool.
# Same prompt, instruction and 2,048-token cut as src/slim/eval/search_report.py; the score is
# the raw logit (as Search.rerank returns). fp16, since the T4 has no bf16.
# Input (dataset slim-embed-teacher, from `slim.data.embed_train_data pool`): cands.jsonl
# {qid, question, positives, cands}, pages.json {page_id: text}, adapter/ (the LoRA).
# Output: /kaggle/working/scores_<gpu>.jsonl, one line per question {qid, scores: [[pid, s]]},
# written as it goes; each GPU (two T4s) runs its share of the questions. Stops itself at 11.3 h.
# SHARD = (this kernel, kernels): the questions split over several kernels run at the same time.
# Batches hold at most TOKENS padded tokens (batch 8 of long pages ran out of T4 memory).
import glob
import json
import os
import subprocess
import sys
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

T0 = time.time()
BASE = "tomaarsen/Qwen3-Reranker-4B-seq-cls"
MAX_LEN, TOKENS, STOP = 2048, 6144, 11.3 * 3600
SHARD = (0, 2)
TASK = (
    "Given a question about a Hebrew financial report, retrieve the report page that "
    "contains the figures needed to answer it"
)
PRE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MERGED = "/kaggle/temp/merged"
IN = os.path.dirname(glob.glob("/kaggle/input/**/cands.jsonl", recursive=True)[0])


def merge():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    m = AutoModelForSequenceClassification.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, f"{IN}/adapter").merge_and_unload()
    m.to(torch.float16).save_pretrained(MERGED)
    tok.save_pretrained(MERGED)
    print("merged", round(time.time() - T0), "s", flush=True)


def work(gpu: int, n: int):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MERGED, padding_side="left")
    m = AutoModelForSequenceClassification.from_pretrained(MERGED, torch_dtype=torch.float16)
    m = m.to(f"cuda:{gpu}").eval()
    w, nw = SHARD[0] * n + gpu, SHARD[1] * n
    qs = [json.loads(line) for line in open(f"{IN}/cands.jsonl", encoding="utf-8")][w::nw]
    pages = json.load(open(f"{IN}/pages.json", encoding="utf-8"))
    cut = {}
    out = open(f"/kaggle/working/scores_{w}.jsonl", "a", encoding="utf-8")
    done, pairs, t1 = 0, 0, time.time()
    for q in qs:
        if time.time() - T0 > STOP:
            print(f"gpu{gpu}: stopped at the time limit", flush=True)
            break
        for p in q["cands"]:
            if p not in cut:  # cut the page, never the closing prompt
                ids = tok(pages[p], add_special_tokens=False)["input_ids"]
                cut[p] = pages[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])
        head = f"{PRE}<Instruct>: {TASK}\n<Query>: {q['question']}\n<Document>: "
        pids = sorted(q["cands"], key=lambda p: len(cut[p]))
        enc = tok([f"{head}{cut[p]}{SUF}" for p in pids], truncation=True, max_length=MAX_LEN)
        scores, i = [], 0
        with torch.no_grad():
            while i < len(pids):  # pids are sorted by length, so batches are near-uniform
                j = i + 1
                while (
                    j < len(pids)
                    and (j + 1 - i) * max(map(len, enc["input_ids"][i : j + 1])) <= TOKENS
                ):
                    j += 1
                x = tok.pad({k: v[i:j] for k, v in enc.items()}, return_tensors="pt")
                scores += m(**x.to(f"cuda:{gpu}")).logits.float().view(-1).tolist()
                i = j
        assert all(s == s and abs(s) < 1e4 for s in scores), f"{q['qid']}: bad fp16 scores"
        row = sorted(zip(pids, (round(s, 4) for s in scores), strict=True), key=lambda z: -z[1])
        out.write(json.dumps({"qid": q["qid"], "scores": row}) + "\n")
        out.flush()
        done, pairs = done + 1, pairs + len(pids)
        if done % 50 == 0:
            rate = pairs / (time.time() - t1)
            print(f"gpu{gpu}: {done}/{len(qs)} questions, {rate:.1f} pairs/s", flush=True)
    print(f"gpu{gpu}: finished {done}/{len(qs)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        work(int(sys.argv[1]), int(sys.argv[2]))
        sys.exit()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "peft", "transformers"],
                   check=True)  # fmt: skip
    merge()
    import torch

    n = torch.cuda.device_count()
    print(n, "GPUs", flush=True)
    procs = [subprocess.Popen([sys.executable, __file__, str(g), str(n)]) for g in range(n)]
    codes = [p.wait() for p in procs]
    print("exit codes", codes, "total", round(time.time() - T0), "s", flush=True)
