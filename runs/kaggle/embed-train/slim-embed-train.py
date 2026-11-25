# Fine-tune BGE-M3 (D65 runs a, b, c) on the two Kaggle T4s, then encode dev and held-out pages
# with each trained model in the format of runs/kaggle/embed (scored by slim.eval.embed_compare).
# Inputs: slim-embed-groups (groups.jsonl and pages.json from `slim.data.embed_train_data`,
# configs/bge-m3/ft_*.yaml), makor-search-corpus and slim-train-corpus (as runs/kaggle/embed).
# a: contrastive only. b: plus KL to the LoRA 4B reranker's softened scores. c: as b, from the
# base again, with each group's negatives re-ranked by run b's model (ANCE-style). a and b run in
# parallel (GPU 0 and 1) in one kernel, which keeps b's model in its output; c runs in a second
# kernel (RUNS = "c") that reads b's model from the first kernel's output (both fit 12 h).
# Loss per micro-batch: cross-entropy of each query over every page in the micro-batch (its gold
# page vs its hard negatives and the other queries' pages; its question's other gold page is
# masked), plus kd_weight x KL(teacher || student) over its own group.
# Out: /kaggle/working/ft-<run>/{dev,held}/{ids.json,qids.json,q.npy,pages_ctx.npy},
# stats.json and train_log.jsonl; only b's model is kept (ft-b/model, for run c).
RUNS = "ab"
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

T0 = float(os.environ.setdefault("KERNEL_T0", str(time.time())))  # kernel start, all procs
STOP = 10.3 * 3600  # leave time to encode and save before the 12 h limit
SMOKE = os.environ.get("SMOKE_IN")  # local CPU check: dir with groups.jsonl, pages.json, ft_*.yaml
# EMB_IN, EMB_OUT, EMB_CORPUS: paths off Kaggle (runs/modal_jobs/embed_train.py).
CORPUS = os.environ.get("EMB_CORPUS", "/kaggle/input")
IN = (
    SMOKE
    or os.environ.get("EMB_IN")
    or os.path.dirname(glob.glob(f"{CORPUS}/**/groups.jsonl", recursive=True)[0])
)
HELD = ("ayalon_2024_FY", "jerusalem_2024_FY", "meitav_2024_FY")
W = os.environ.get("SMOKE_OUT") or os.environ.get("EMB_OUT", "/kaggle/working")
TEMP = os.environ.get("SMOKE_OUT") or os.environ.get("EMB_OUT", "/kaggle/temp")


def cfg(run):
    """run "b" uses ft_b.yaml as is; "b.14" is the same run with seed 14 (out dir ft-b.14)."""
    import yaml

    base, _, seed = run.partition(".")
    c = yaml.safe_load(open(f"{IN}/ft_{base}.yaml"))
    return c | {"seed": int(seed)} if seed else c


def log(run, **kw):
    print(run, json.dumps(kw), flush=True)
    with open(f"{W}/ft-{run}/train_log.jsonl", "a") as f:
        f.write(json.dumps(kw | {"t": round(time.time() - T0)}) + "\n")


def remine(groups, pages, model_dir, dev, k):
    """Run c: re-rank each group's teacher-filtered negatives by run b's model."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_dir, device=dev)
    m.max_seq_length = 2048
    ids = sorted({p for g in groups for p in g["negs"]})
    P = m.encode([pages[p] for p in ids], batch_size=8, normalize_embeddings=True)
    row = {p: i for i, p in enumerate(ids)}
    qs = sorted({g["query"] for g in groups})
    Q = dict(zip(qs, m.encode(qs, batch_size=32, normalize_embeddings=True), strict=True))
    out = []
    for g in groups:
        sim = P[[row[p] for p in g["negs"]]] @ Q[g["query"]]
        order = list(np.argsort(-sim)[:k])
        out.append(g | {"negs": [g["negs"][i] for i in order],
                        "teacher": [g["teacher"][0]] + [g["teacher"][1 + i] for i in order]})  # fmt: skip
    del m
    return out


def train(run, gpu):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    c, dev = cfg(run), f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    if SMOKE:  # CPU check of the loop: 4 groups, short texts, no encode
        c |= {"epochs": 1, "max_page_tokens": 64, "max_query_tokens": 32}
    os.makedirs(f"{W}/ft-{run}", exist_ok=True)
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    groups = [json.loads(line) for line in open(f"{IN}/groups.jsonl", encoding="utf-8")]
    groups = groups[:4] if SMOKE else groups
    if (frac := float(os.environ.get("EMB_FRAC", 1))) < 1:  # D65 step 10: nested per seed
        qids = sorted({g["qid"] for g in groups})
        random.Random(c["seed"]).shuffle(qids)
        keep = set(qids[: round(frac * len(qids))])
        groups = [g for g in groups if g["qid"] in keep]
        log(run, frac=frac, questions=len(keep), groups=len(groups))
    pages = json.load(open(f"{IN}/pages.json", encoding="utf-8"))
    k = c["negs_pool"]
    if c["negatives"] == "student_b":
        b = glob.glob("/kaggle/input/**/ft-b/model/config.json", recursive=True)
        b = os.path.dirname(b[0]) if b and run == "c" else f"{W}/ft-b{run[1:]}/model"
        groups = remine(groups, pages, b, dev, k)
    else:
        groups = [g | {"negs": g["negs"][:k], "teacher": g["teacher"][: k + 1]} for g in groups]
    m = SentenceTransformer(c["base"], device=dev)
    tr = m[0].auto_model
    tr.gradient_checkpointing_enable()
    if c["freeze_word_embeddings"]:
        tr.embeddings.word_embeddings.weight.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["weight_decay"])
    mb, per = c["micro_batch"], c["queries_per_step"]
    steps = c["epochs"] * math.ceil(len(groups) / per)
    warm = int(c["warmup"] * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(warm, 1), max(0.0, (steps - s) / max(steps - warm, 1)))
    )
    scaler = torch.amp.GradScaler()

    def enc(texts, n):
        m.max_seq_length = n
        x = m.tokenize(texts)
        x |= {key: v.to(dev) for key, v in x.items() if torch.is_tensor(v)}
        return m(x)["sentence_embedding"]

    m.max_seq_length = c["max_page_tokens"]
    m.train()
    step, t1 = 0, time.time()
    for ep in range(c["epochs"]):
        order = random.sample(groups, len(groups))
        for s0 in range(0, len(order), per):
            if time.time() - T0 > STOP:
                log(run, stopped="time limit", step=step, of=steps)
                break
            opt.zero_grad(set_to_none=True)
            logs = []
            for b0 in range(s0, min(s0 + per, len(order)), mb):
                batch = order[b0 : b0 + mb]
                ids, tsc = [], []
                for g in batch:
                    n_neg = min(c["negs_per_group"], len(g["negs"]))
                    pick = sorted(random.sample(range(len(g["negs"])), n_neg))
                    ids.append([g["pos"]] + [g["negs"][i] for i in pick])
                    tsc.append([g["teacher"][0]] + [g["teacher"][1 + i] for i in pick])
                flat = [p for row in ids for p in row]
                with torch.autocast("cuda", dtype=torch.float16):
                    q = enc([g["query"] for g in batch], c["max_query_tokens"])
                    d = enc([pages[p] for p in flat], c["max_page_tokens"])
                sim = (q.float() @ d.float().T) / c["temperature"]
                mask = torch.zeros_like(sim, dtype=torch.bool)
                start, pos_idx = 0, []
                for i, g in enumerate(batch):
                    pos_idx.append(start)
                    for j, p in enumerate(flat):
                        if p in g["others"] and j != start:
                            mask[i, j] = True
                    start += len(ids[i])
                sim = sim.masked_fill(mask, -1e4)
                loss = F.cross_entropy(sim, torch.tensor(pos_idx, device=dev))
                kd = torch.zeros((), device=dev)
                if c["kd_weight"] > 0:
                    start = 0
                    for i in range(len(batch)):
                        n = len(ids[i])
                        s_log = F.log_softmax(sim[i, start : start + n], dim=-1)
                        t = torch.tensor(tsc[i], device=dev) / c["kd_teacher_temp"]
                        kd = kd + F.kl_div(s_log, F.log_softmax(t, -1), log_target=True,
                                           reduction="sum")  # fmt: skip
                        start += n
                    kd = kd / len(batch)
                total = (loss + c["kd_weight"] * kd) * len(batch) / per
                scaler.scale(total).backward()
                logs.append((loss.item(), kd.item()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 or step == steps:
                ce, kl = (sum(x) / len(logs) for x in zip(*logs, strict=True))
                eta = (time.time() - t1) / step * (steps - step) / 60
                log(run, epoch=ep, step=step, of=steps, ce=round(ce, 4), kd=round(kl, 4),
                    lr=sched.get_last_lr()[0], eta_min=round(eta))  # fmt: skip
    m.eval()
    m.save(f"{TEMP}/ft-{run}")
    if run[0] == "b":
        m.save(f"{W}/ft-{run}/model")
    log(run, done="train", minutes=round((time.time() - t1) / 60))
    if SMOKE:
        return
    m = opt = None  # free the GPU before encoding
    torch.cuda.empty_cache()
    encode(run, gpu)


def load(name):
    src = [p for p in glob.glob(f"{CORPUS}/**/corpus.jsonl", recursive=True) if name in p][0]
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    qs = [
        json.loads(line)
        for line in open(os.path.join(os.path.dirname(src), "questions.jsonl"), encoding="utf-8")
    ]
    return rows, qs


def encode(run, gpu):
    """Same settings as the BGE-M3 baseline kernels: fp16, 8,192 tokens, no prefixes."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(f"{TEMP}/ft-{run}", device=f"cuda:{gpu}",
                            model_kwargs={"torch_dtype": torch.float16})  # fmt: skip
    m.max_seq_length = 8192
    dev_rows, dev_qs = load("search")
    tr_rows, tr_qs = load("train")
    held_rows = [r for r in tr_rows if r["page_id"].rsplit("_p", 1)[0] in HELD]
    held_qs = [q for q in tr_qs if q["id"].split("-")[0] in HELD]

    def enc(texts, bs):
        order = np.argsort([-len(t) for t in texts])
        v = m.encode([texts[i] for i in order], batch_size=bs, normalize_embeddings=True,
                     convert_to_numpy=True)  # fmt: skip
        out = np.empty_like(v)
        out[order] = v
        assert np.isfinite(out).all(), f"{run}: non-finite vectors"
        return out.astype(np.float16)

    stats = {"repo": f"BAAI/bge-m3 fine-tuned, D65 run {run}", "max_seq_length": 8192}
    for split, rows, qs in (("dev", dev_rows, dev_qs), ("held", held_rows, held_qs)):
        d = f"{W}/ft-{run}/{split}"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/q.npy", enc([q["question"] for q in qs], 32))
        json.dump([q.get("id") for q in qs], open(f"{d}/qids.json", "w"))
        t = time.time()
        np.save(f"{d}/pages_ctx.npy", enc([r["ctx"] + "\n" + r["text"] for r in rows], 4))
        json.dump([r["page_id"] for r in rows], open(f"{d}/ids.json", "w"))
        stats[f"{split}_pages"] = len(rows)
        stats[f"{split}_sec_per_page"] = round((time.time() - t) / len(rows), 4)
    json.dump(stats, open(f"{W}/ft-{run}/stats.json", "w"), indent=1)
    log(run, done="encode")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        train(sys.argv[1], int(sys.argv[2]))
        sys.exit()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers"],
                   check=True)  # fmt: skip
    me = os.path.abspath(__file__)
    procs = [subprocess.Popen([sys.executable, me, r, str(g)]) for g, r in enumerate(RUNS)]
    print("exit codes", RUNS, [p.wait() for p in procs], "total", round(time.time() - T0), "s")
    print("all done", flush=True)
