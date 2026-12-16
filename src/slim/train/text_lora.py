"""Paper 3 (D89) LoRAs on the one Qwen/Qwen3.5-4B base: text search and yes/no rerank.

Both train a LoRA on the language model only, like the page-image pilot (vision_lora), so all
adapters share one base and load in one vLLM engine (slim.serve). `specialist: true` trains
the pair's same-size baseline through the same loop (same groups, steps, batches and seed), in
its own format: Qwen3-Embedding (the card's instructed query and plain page, last token) and
Qwen3-Reranker as a one-logit seq-cls model with its head trained (D52).

- `embed`: question and page text each encoded as the last token's final hidden state (the
  vision pilot's chat format, L2), InfoNCE over the batch: every query against every page in
  the batch (its positive, its sampled hard negatives and the other queries' pages), a page that
  is gold for the query other than its own positive masked. Data: paper 2's embedder groups
  (`slim.data.embed_train_data`: groups.jsonl + pages.json, the 15 training reports).
- `rerank`: Qwen3-Reranker's prompt, score = logit(yes) - logit(no) at the last position (one
  token, as served: allowed_token_ids [yes, no], logprobs), softmax cross-entropy over one
  positive and its hard negatives (D52 step 4). Data: D52's groups (rerank_train_negs.jsonl) and
  page text (train_search/modal/pages.json). `page_first: true` puts the page before the query.

    python -m slim.train.text_lora CFG --data DIR --out DIR [--max-steps N]   # GPU job
OUT gets adapter/ (PEFT; vLLM copy via slim.serve.adapters.vllm_adapter), history.json, meta.json;
`save_every: N` in the config also keeps adapter_s<step>/ every N steps (a held-out curve).
Early exit (one base only; D89 early-exit rerank): `exit_layer: N` cuts the language model to
its first N layers before the LoRA is attached, so the final norm and LM head read layer N's
output. `exit_layers: [N, M]` trains one LoRA for several exits: the model is cut at the
largest, each exit's score is read through the same frozen norm and head, and the rerank loss is
the mean over the exits. A trained exit is scored with `exit_layer` set to it.
Streams to W&B (makor-search, group p3-train): config, commit (GIT_SHA), seed, loss per step.
`Arm` holds each arm's input format and scoring; held-out scoring (slim.eval.p3_heldout) encodes
through it too, so a trained adapter is scored exactly as it was trained.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import yaml

from slim.train.cpt import ENTITY, git_sha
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


def rerank_prefix(page: str) -> str:
    """Page-first prompt up to the query: the same text, and the same tokens, for every query
    on this page (it ends on `<Query>:`, which Qwen's tokenizer never merges with what follows),
    so a server can compute a page's state once and reuse it (D89 page-first test)."""
    return f"{PRE}<Instruct>: {TASK}\n<Document>: {page}\n<Query>:"


def rerank_text(query: str, page: str, page_first: bool = False) -> str:
    if page_first:  # config `page_first: true`: the page before the query
        return f"{rerank_prefix(page)} {query}{SUF}"
    return f"{PRE}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {page}{SUF}"


def instruct_query(task: str, query: str) -> str:
    """Qwen3-Embedding's query format (model card); its pages go in as plain text."""
    return f"Instruct: {task}\nQuery:{query}"


def exit_at(model, n: int):
    """Early exit: keep the language model's first n layers. Its forward runs the layer list and
    then the final norm, so `last_hidden_state` becomes norm(layer n's output)."""
    lm = model.model.language_model
    if not 0 < n <= len(lm.layers):
        raise ValueError(f"exit_layer {n} not in 1..{len(lm.layers)}")
    lm.layers = lm.layers[:n]
    return model


def depth(cfg: dict) -> int | None:
    """Layers the config's model keeps: its exit, or the largest of its exits (None: all)."""
    return max(cfg.get("exit_layers") or [cfg.get("exit_layer") or 0]) or None


def last_states(enc, x, exits: list[int] | None = None):
    """Each text's last-token state after the final norm. With `exits` (layer counts), a list
    with one such tensor per exit, norm(that layer's output), all from one forward."""
    import torch

    rows = torch.arange(len(x["input_ids"]), device=x["input_ids"].device)
    last = x["attention_mask"].sum(1) - 1
    if not exits:
        return enc(**x).last_hidden_state[rows, last]
    out, lm = enc(**x, output_hidden_states=True), enc.language_model
    # hidden_states[n] is layer n's output before the norm, except the last entry: transformers
    # ties it to last_hidden_state, which is already normed
    return [out.last_hidden_state[rows, last] if n == len(lm.layers)
            else lm.norm(out.hidden_states[n][rows, last]) for n in exits]  # fmt: skip


def load_base(cfg: dict):
    """The arm's tokenizer (right padding) and model on the GPU, before any LoRA."""
    import torch
    from transformers import (
        AutoModel,
        AutoModelForImageTextToText,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    spec, rerank = cfg.get("specialist", False), cfg["kind"] == "rerank"
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    tok.padding_side = "right"
    auto = (AutoModelForImageTextToText if not spec
            else AutoModelForSequenceClassification if rerank else AutoModel)  # fmt: skip
    model = auto.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"]),
        attn_implementation=cfg["attn"]).to("cuda")  # fmt: skip
    model.config.use_cache = False
    if depth(cfg):
        exit_at(model, depth(cfg))
    return tok, model


class Arm:
    """One arm's input format and scores. `model` is `load_base`'s model, PEFT-wrapped or not."""

    def __init__(self, cfg: dict, tok, model):
        from peft import PeftModel

        self.cfg, self.tok = cfg, tok
        self.spec = cfg.get("specialist", False)
        # the transformers model, with the LoRA layers inside when PEFT wraps it
        self.base = model.base_model.model if isinstance(model, PeftModel) else model
        self.enc = self.base if self.spec else self.base.model  # under the generation head
        if not self.spec:
            self.lm_w = self.base.get_output_embeddings().weight
            self.yes, self.no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")

    def cut(self, text: str, n: int) -> str:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= n else self.tok.decode(ids[:n])

    def chat(self, instr: str, text: str) -> str:
        conv = [{"role": "system", "content": [{"type": "text", "text": instr}]},
                {"role": "user", "content": [{"type": "text", "text": text}]}]  # fmt: skip
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False) + GEN

    def queries(self, qs: list[str]) -> list[str]:
        qs = [self.cut(q, self.cfg["max_query_tokens"]) for q in qs]
        if self.spec:
            return [instruct_query(self.cfg["query_instruction"], x) for x in qs]
        return [self.chat(self.cfg["query_instruction"], x) for x in qs]

    def pages(self, ps: list[str]) -> list[str]:
        ps = [self.cut(p, self.cfg["max_page_tokens"]) for p in ps]
        return ps if self.spec else [self.chat(self.cfg["page_instruction"], x) for x in ps]

    def pair(self, query: str, page: str) -> str:
        return rerank_text(query, self.cut(page, self.cfg["max_page_tokens"]),
                           self.cfg.get("page_first", False))  # fmt: skip

    def toks(self, texts: list[str]):  # a specialist's tokenizer adds its own end token
        return self.tok(texts, padding=True, return_tensors="pt",
                        add_special_tokens=self.spec).to("cuda")  # fmt: skip

    def last_hidden(self, texts: list[str], exits: list[int] | None = None):
        return last_states(self.enc, self.toks(texts), exits)

    def yes_no(self, texts: list[str], exits: list[int] | None = None):
        """logit(yes) - logit(no) per text; with `exits`, one such tensor per exit layer."""
        if self.spec:  # the seq-cls head is that one logit
            return self.base(**self.toks(texts)).logits.float().view(-1)
        w = (self.lm_w[self.yes] - self.lm_w[self.no]).float()
        h = self.last_hidden(texts, exits)
        return [x.float() @ w for x in h] if exits else h.float() @ w


# ---------------------------------------------------------------- training (GPU)


def run(cfg_path: str, data: str, out: str, max_steps: int | None = None) -> None:
    import peft
    import torch
    import torch.nn.functional as F
    import transformers
    from peft import LoraConfig, get_peft_model

    import wandb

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
    spec, rerank = cfg.get("specialist", False), cfg["kind"] == "rerank"
    tok, model = load_base(cfg)
    lc = cfg["lora"]
    lora = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                      target_modules=lc["target_regex"],
                      task_type="SEQ_CLS" if spec and rerank else None)  # fmt: skip
    model = get_peft_model(model, lora)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    arm = Arm(cfg, tok, model)
    sha = git_sha()
    name = cfg["name"] + ("-smoke" if max_steps else "")
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "peft": peft.__version__}  # fmt: skip
    wb = wandb.init(
        entity=ENTITY, project="makor-search", group="p3-train", name=f"p3-train/{name}",
        id=hashlib.sha1(f"p3-train|{name}|{sha}".encode()).hexdigest()[:12], resume="allow",
        config=cfg | {"commit": sha, "smoke": bool(max_steps), "steps_total": total,
                      "groups": len(groups), "trainable_params": n_lora,
                      "gpu": torch.cuda.get_device_name(), "versions": versions})  # fmt: skip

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
                qs = arm.queries([g["query"] for g in batch])
                ps = arm.pages([pages[p] for p in plist])
                q = F.normalize(arm.last_hidden(qs).float(), dim=-1)
                d = F.normalize(arm.last_hidden(ps).float(), dim=-1)
                loss = info_nce(q, d, embed_mask(batch, plist), cfg["tau"])
                n_items = len(plist)
                loss.backward()
            else:  # rerank: one group (positive first) per forward, gradients accumulated
                tot, exits = 0.0, cfg.get("exit_layers")
                per_exit = [0.0] * len(exits or [])
                for g in batch:
                    pids = [g["pos"], *sample_negs(g, cfg["negs"], cfg["neg_pool"], rng)]
                    s = arm.yes_no([arm.pair(g["query"], pages[p]) for p in pids], exits)
                    ce = [F.cross_entropy(x.view(1, -1), torch.zeros(1, dtype=torch.long,
                                                                     device=x.device))
                          for x in (s if exits else [s])]  # fmt: skip
                    lg = sum(ce) / len(ce)  # several exits: the mean of their losses
                    (lg / len(batch)).backward()
                    tot += float(lg) / len(batch)
                    per_exit = [
                        a + float(b) / len(batch) for a, b in zip(per_exit, ce, strict=False)
                    ]
                loss, n_items = torch.tensor(tot), sum(1 + cfg["negs"] for _ in batch)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        opt.step()
        hist.append({"step": step, "loss": float(loss), "gn": gn, "lr": opt.param_groups[0]["lr"],
                     "s": round(time.time() - t, 2), "items": n_items})  # fmt: skip
        if rerank and cfg.get("exit_layers"):
            hist[-1]["loss_exit"] = dict(zip(map(str, cfg["exit_layers"]), per_exit, strict=True))
        print(json.dumps(hist[-1]), f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
              flush=True)  # fmt: skip
        wb.log({"train/loss": hist[-1]["loss"], "train/grad_norm": gn,
                "train/lr": hist[-1]["lr"], "train/sec": hist[-1]["s"]}
               | {f"train/loss_exit{k}": v for k, v in hist[-1].get("loss_exit", {}).items()},
               step=step)  # fmt: skip
        every = cfg.get("save_every")  # adapters along the run, for a held-out curve
        if every and (step + 1) % every == 0 and step + 1 < total and not max_steps:
            model.save_pretrained(out / f"adapter_s{step + 1}")
    model.save_pretrained(out / "adapter")
    (out / "history.json").write_text(json.dumps(hist))
    wall = time.time() - T0
    meta = {"cfg": cfg, "commit": sha, "wandb": wb.url, "steps_total": total,
            "steps_done": len(hist), "smoke": bool(max_steps),
            "groups": len(groups), "trainable_params": n_lora,
            "finite": all(np.isfinite(h["loss"]) for h in hist),
            "gpu": torch.cuda.get_device_name(), "gpu_hours_this_session": round(wall / 3600, 3),
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "versions": versions}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    wb.summary.update({k: meta[k] for k in ("steps_done", "finite", "gpu_hours_this_session",
                                            "max_mem_gb")})  # fmt: skip
    wb.finish()
    print(f"done {len(hist)}/{total} steps in {wall:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args()
    run(a.cfg, a.data, a.out, a.max_steps)
