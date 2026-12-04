# CPT proof-of-concept generations: base vs trained, three conditions per item (closed, original
# passage, edited passage). Plain completion with a fixed 3-shot prefix, greedy, cut at the first
# newline. fp16 on Kaggle T4s, one model at a time. Config: configs/cpt_poc/run.yaml (in the dataset).
# Scored offline by src/slim/eval/cpt_poc_score.py.
import gc
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

PAIR = "activereading"
SMOKE = 0  # >0: only the first N items

import torch
import transformers
import yaml
from huggingface_hub.constants import HF_HUB_CACHE
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPE_KW = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"

t_start = time.time()
cfg_path = glob.glob("/kaggle/input/**/run.yaml", recursive=True)[0]
cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
pc, gen, pr = cfg["pairs"][PAIR], cfg["generation"], cfg["prompt"]
items_path = glob.glob(f"/kaggle/input/**/{pc['items']}", recursive=True)[0]
items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
if SMOKE:
    items = items[:SMOKE]
prompt_sha = hashlib.sha256(json.dumps(pr, sort_keys=True).encode()).hexdigest()[:12]
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(PAIR, len(items), "items", len(gpus), "gpus", gpus, "prompt", prompt_sha, flush=True)
print(
    subprocess.run(
        ["df", "-h", HF_HUB_CACHE.split("/huggingface")[0], "/kaggle/working"],
        capture_output=True,
        text=True,
    ).stdout
)


def shots_closed():
    return "\n\n".join(f"Question: {s['q']}\nAnswer: {s['a']}" for s in pr["closed_shots"])


def shots_passage():
    return "\n\n".join(
        f"Passage: {s['p']}\nQuestion: {s['q']}\nAnswer: {s['a']}" for s in pr["passage_shots"]
    )


def build(item, cond):
    if cond == "closed":
        return f"{pr['closed_header']}\n\n{shots_closed()}\n\nQuestion: {item['question']}\nAnswer:"
    p = item["passage_original" if cond == "original" else "passage_edited"]
    return f"{pr['passage_header']}\n\n{shots_passage()}\n\nPassage: {p}\nQuestion: {item['question']}\nAnswer:"


jobs = [(it["id"], c, build(it, c)) for it in items for c in ("closed", "original", "edited")]
out_path = "/kaggle/working/generations.jsonl"
out = open(out_path, "w", encoding="utf-8")
meta = {
    "pair": PAIR,
    "items": len(items),
    "smoke": SMOKE,
    "gpus": gpus,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "prompt_sha": prompt_sha,
    "config": cfg,
    "example_prompts": {c: build(items[0], c) for c in ("closed", "original", "edited")},
    "models": {},
}

for role in ("base", "trained"):
    name = pc[role]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, **{DTYPE_KW: getattr(torch, gen["dtype"])}, device_map="auto"
    )
    model.eval()
    t_load = time.time() - t0
    print(
        role,
        name,
        "loaded",
        round(t_load),
        "s",
        getattr(model, "hf_device_map", None) and len(set(model.hf_device_map.values())),
        "devices",
        flush=True,
    )
    order = sorted(range(len(jobs)), key=lambda i: -len(jobs[i][2]))  # longest first
    bs = gen["batch_size"]
    t1 = time.time()
    n_tok_in = 0
    for b in range(0, len(order), bs):
        idx = order[b : b + bs]
        enc = tok([jobs[i][2] for i in idx], return_tensors="pt", padding=True).to(model.device)
        n_tok_in += int(enc["attention_mask"].sum())
        with torch.no_grad():
            o = model.generate(
                **enc,
                max_new_tokens=gen["max_new_tokens"],
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(o[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for i, raw in zip(idx, texts):
            iid, cond, prompt = jobs[i]
            rec = {
                "id": iid,
                "role": role,
                "model": name,
                "condition": cond,
                "raw": raw,
                "answer": raw.strip().split("\n")[0].strip(),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        if b // bs % 20 == 0:
            print(role, b + len(idx), "/", len(jobs), round(time.time() - t1), "s", flush=True)
    meta["models"][role] = {
        "name": name,
        "load_s": round(t_load, 1),
        "gen_s": round(time.time() - t1, 1),
        "prompt_tokens": n_tok_in,
        "eos_token": tok.eos_token,
    }
    print(role, "done", meta["models"][role], flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(
        os.path.join(HF_HUB_CACHE, f"models--{name.replace('/', '--')}"),
        ignore_errors=True,
    )

out.close()
meta["wall_s"] = round(time.time() - t_start, 1)
meta["gpu_hours"] = round(meta["wall_s"] / 3600 * len(gpus), 3)
json.dump(meta, open("/kaggle/working/meta.json", "w"), indent=1)
print("all done", meta["wall_s"], "s", flush=True)
