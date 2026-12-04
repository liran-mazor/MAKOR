"""Paper 3 (D89) LoRAs on the one Qwen/Qwen3.5-4B base: text search and yes/no rerank.

Both train a LoRA on the language model only, like the page-image pilot (vision_lora), so all
adapters share one base and load in one vLLM engine (slim.serve).

- `embed`: question and page text each encoded as the last token's final hidden state (the
  vision pilot's chat format, L2), InfoNCE over the batch: every query against every page in
  the batch (its positive, its sampled hard negatives and the other queries' pages), a page that
  is gold for the query other than its own positive masked. Data: paper 2's embedder groups
  (`slim.data.embed_train_data`: groups.jsonl + pages.json, the 15 training reports).
- `rerank`: Qwen3-Reranker's prompt, score = logit(yes) - logit(no) at the last position (one
  token, as served: allowed_token_ids [yes, no], logprobs), softmax cross-entropy over one
  positive and its hard negatives (D52 step 4). Data: D52's groups (rerank_train_negs.jsonl) and
  page text (train_search/modal/pages.json).

    python -m slim.train.text_lora CFG --data DIR --out DIR [--max-steps N]   # GPU job
OUT gets adapter/ (PEFT; vLLM copy via slim.serve.adapters.vllm_adapter), history.json, meta.json.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import yaml

from slim.train.vision_lora import GEN, info_nce, lr_at

PRE = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
       'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
       "<|im_end|>\n<|im_start|>user\n")  # fmt: skip
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = ("Given a question about a Hebrew financial report, retrieve the report page that "
        "contains the figures needed to answer it")  # fmt: skip


# ---------------------------------------------------------------- data (pure)


def load_groups(cfg: dict, data: Path) -> list[dict]:
    """One row per gold page: {qid, query, pos, negs (hardest first), others (other gold)}."""
    rows = [json.loads(x) for x in (data / cfg["groups_file"]).open(encoding="utf-8")]
    if cfg["kind"] == "rerank":  # D52 format: id, question, pos [pid, s], negs [[pid, s]]
        gold = {}
        for r in rows:
            gold.setdefault(r["id"], set()).add(r["pos"][0])
        rows = [{"qid": r["id"], "query": r["question"], "pos": r["pos"][0],
                 "negs": [p for p, _ in r["negs"]], "others": sorted(gold[r["id"]] - {r["pos"][0]})}
                for r in rows]  # fmt: skip
    return [r for r in rows if r["negs"]]


def steps_for(groups: list[dict], per_step: int, epochs: int, seed: int) -> list[list[int]]:
    """Group indices per step, fixed by the seed; a step never holds two groups of one question
    (its other gold page would be an in-batch negative)."""
    rng = random.Random(seed)
    out = []
    for _ in range(epochs):
        order = list(range(len(groups)))
        rng.shuffle(order)
        step, seen = [], set()
        for i in order:
            if groups[i]["qid"] in seen:
                continue
            step.append(i)
            seen.add(groups[i]["qid"])
            if len(step) == per_step:
                out.append(step)
                step, seen = [], set()
    return out


def sample_negs(g: dict, n: int, pool: int, rng: random.Random) -> list[str]:
    cand = g["negs"][:pool]
    return rng.sample(cand, min(n, len(cand)))


def embed_mask(batch: list[dict], pages: list[str]) -> np.ndarray:
    """queries x pages: True where page j is gold for query i but is not its own positive
    (column i). Positives are columns 0..B-1."""
    m = np.zeros((len(batch), len(pages)), dtype=bool)
    for i, g in enumerate(batch):
        gold = {g["pos"], *g["others"]}
        for j, p in enumerate(pages):
            if j != i and p in gold:
                m[i, j] = True
    return m


def rerank_text(query: str, page: str) -> str:
    return f"{PRE}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {page}{SUF}"


# ---------------------------------------------------------------- training (GPU)


def run(cfg_path: str, data: str, out: str, max_steps: int | None = None) -> None:
    import peft
    import torch
    import torch.nn.functional as F
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    T0 = time.time()
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    groups = load_groups(cfg, data)
    pages = json.loads((data / cfg["pages_file"]).read_text(encoding="utf-8"))
    steps = steps_for(groups, cfg["per_step"], cfg["epochs"], seed)
    total = len(steps)
    if max_steps:
        steps = steps[:max_steps]
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    tok.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"]),
        attn_implementation=cfg["attn"]).to("cuda")  # fmt: skip
    model.config.use_cache = False
    lm_w = model.get_output_embeddings().weight
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    lc = cfg["lora"]
    lora = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=lc["target_regex"])  # fmt: skip
    model = get_peft_model(model, lora)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    base = model.base_model.model  # the ForConditionalGeneration with LoRA layers inside

    def cut(text: str, n: int) -> str:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= n else tok.decode(ids[:n])

    def chat(instr: str, text: str) -> str:
        conv = [{"role": "system", "content": [{"type": "text", "text": instr}]},
                {"role": "user", "content": [{"type": "text", "text": text}]}]  # fmt: skip
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False) + GEN

    def last_hidden(texts: list[str]):
        x = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        h = base.model(
            input_ids=x["input_ids"], attention_mask=x["attention_mask"]
        ).last_hidden_state
        return h[torch.arange(len(h), device=h.device), x["attention_mask"].sum(1) - 1]

    hist = []
    model.train()
    for step, idx in enumerate(steps):
        t = time.time()
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, total, cfg["lr"], cfg["warmup"])
        batch = [groups[i] for i in idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cfg["kind"] == "embed":
                negs = [n for g in batch for n in sample_negs(g, cfg["negs"], cfg["neg_pool"], rng)]
                plist = [g["pos"] for g in batch] + negs
                q = F.normalize(last_hidden([chat(cfg["query_instruction"],
                                                  cut(g["query"], cfg["max_query_tokens"]))
                                             for g in batch]).float(), dim=-1)  # fmt: skip
                d = F.normalize(last_hidden([chat(cfg["page_instruction"],
                                                  cut(pages[p], cfg["max_page_tokens"]))
                                             for p in plist]).float(), dim=-1)  # fmt: skip
                loss = info_nce(q, d, embed_mask(batch, plist), cfg["tau"])
                n_items = len(plist)
                loss.backward()
            else:  # rerank: one group (positive first) per forward, gradients accumulated
                tot = 0.0
                for g in batch:
                    ids = [g["pos"], *sample_negs(g, cfg["negs"], cfg["neg_pool"], rng)]
                    h = last_hidden([rerank_text(g["query"], cut(pages[p], cfg["max_page_tokens"]))
                                     for p in ids]).float()  # fmt: skip
                    s = h @ (lm_w[yes] - lm_w[no]).float()
                    lg = F.cross_entropy(s.view(1, -1), torch.zeros(1, dtype=torch.long,
                                                                    device=s.device))  # fmt: skip
                    (lg / len(batch)).backward()
                    tot += float(lg) / len(batch)
                loss, n_items = torch.tensor(tot), sum(1 + cfg["negs"] for _ in batch)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        opt.step()
        hist.append({"step": step, "loss": float(loss), "gn": gn, "lr": opt.param_groups[0]["lr"],
                     "s": round(time.time() - t, 2), "items": n_items})  # fmt: skip
        print(json.dumps(hist[-1]), f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
              flush=True)  # fmt: skip
    model.save_pretrained(out / "adapter")
    (out / "history.json").write_text(json.dumps(hist))
    wall = time.time() - T0
    meta = {"cfg": cfg, "steps_total": total, "steps_done": len(hist), "smoke": bool(max_steps),
            "groups": len(groups), "trainable_params": n_lora,
            "finite": all(np.isfinite(h["loss"]) for h in hist),
            "gpu": torch.cuda.get_device_name(), "gpu_hours_this_session": round(wall / 3600, 3),
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done {len(hist)}/{total} steps in {wall:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args()
    run(a.cfg, a.data, a.out, a.max_steps)
