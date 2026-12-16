"""SFT teacher data (D27, phase 5 step 4): the teacher solves the SFT practice pool through the
frozen harness, the correct episodes are kept, and every kept turn is re-scored by the teacher in
the STUDENT's chat template, with the teacher's top-k log-probabilities per target token.

Steps, one GPU box (runs/runpod/sft_teacher.sh), one config (configs/sft/teacher.yaml):
    stage     (CPU) the pool reports' pages as a load_pages root; held-out reports never copied
    check     (CPU) everything up to the GPU: pool -> harness questions, pages, grep, rendering
    generate  (GPU) vLLM serves the teacher; harness b512 + paper 1's frozen search (D67, D70;
              the D27 contest used grep, kept as `search: grep`) on every pool question;
              episodes in shards, each pushed to the private HF dataset when it closes; a
              rerun pulls the shards back and skips their ids
    filter    (CPU) keep = the harness grade (code gold within TOL, abstain on unanswerable)
    score     (GPU) offline vLLM, top-k prompt logprobs on the target rows only
    report    (CPU) keep rates, score stats, storage -> stdout and W&B

What the teacher's episode becomes (the choices a reviewer will ask about):
- The harness never sends past thinking back (openai_chat keeps content + tool calls only), so
  the student, at inference, sees every earlier turn without its thinking. Each assistant turn
  is therefore its own training example: prompt = the messages before it exactly as the harness
  sent them, rendered by the student's chat template (Qwen3.5-4B, add_generation_prompt), and
  target = that turn's thinking + content + tool calls + <|im_end|>, the rest of the same render.
  The teacher's own template differs (tool-argument stringification: `true` vs `True`; the
  preserve_thinking switch), so its generation tokens are not reused; the tokenizers are
  identical (D27, checked again at score time).
- Tool-call arguments are parsed from JSON before rendering, as vLLM does for these templates.
- Target turns (targets: clean): turns with at least one tool call and no error or rejected
  answer in their tool results. Other turns stay in the history of later turns.
- Scoring: one vLLM request per target turn, prompt_logprob_start = len(prompt) - 1, so only
  target rows are scored and returned (vLLM 0.34 SamplingParams); prefix caching lets the turns
  of one episode share their history (self-checked against a no-cache pass on the first group).
- Storage per shard: ids int32 [T, k], lp float16 [T, k] (rank order), the target token, its
  teacher logprob and rank; plus an index (episode id, turn, offset, rows, prompt length and a
  hash of the prompt ids, so training re-renders and verifies instead of storing prompts).

    uv run python -m slim.train.sft_teacher {stage|check|filter|report} CONFIG [--wandb]
    python -m slim.train.sft_teacher {generate|score} CONFIG --out DIR      (on the pod)
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from slim.eval.search_test import PROC, ROOT

STAGE = PROC / "sft_teacher" / "stage"
LOCAL = PROC / "sft_teacher"  # local pulls: LOCAL / <config name> / ...

# --- config, pool, gold units --------------------------------------------------------------


def load_cfg(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def pool(cfg: dict) -> list[dict]:
    path = ROOT / cfg["pool"]
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]


# The pool's writers name units freely ("percent", "אחוזים", "million NIS"). The harness scorer
# (same_value, scale) knows "%" and the Hebrew money words; map the rest onto those, nothing else.
PCT = {"%", "percent", "percentage", "percentage points", "אחוז", "אחוזים", "נקודות אחוז",
       "נקודת אחוז"}  # fmt: skip
EN = {"million nis": 'מיליוני ש"ח', "thousand nis": 'אלפי ש"ח', "billion nis": 'מיליארדי ש"ח',
      "nis": 'ש"ח', "ratio": "יחס"}  # fmt: skip


def gold_unit(u) -> str:
    s = str(u or "").strip()
    if s.lower() in PCT:
        return "%"
    if s.lower() in EN:
        return EN[s.lower()]
    return s.replace("״", '"').replace("''", '"')


def as_harness(q: dict) -> dict:
    """A pool question in the harness's question form (grade, tags, run_question)."""
    stem, page = q["page"].rsplit("_p", 1)
    assert stem == q["report"], q["id"]
    return {"id": q["id"], "question": q["question"], "type": q["type"], "filing": q["report"],
            "answer": "" if q["gold"] is None else repr(float(q["gold"])),
            "unit": gold_unit(q["unit"]), "gold_pages": {int(page)},
            "values": [c["value"] for c in q["cells"]]}  # fmt: skip


# --- pages ---------------------------------------------------------------------------------


def stage(cfg: dict, dst: Path = STAGE, src: Path = PROC) -> int:
    """train_* files of the pool's reports -> dst laid out as a load_pages root."""
    from slim.data.rerank_train_data import HELD_OUT

    reports = {q["report"] for q in pool(cfg)}
    assert not {r.split("_")[0] for r in reports} & set(HELD_OUT), "held-out report in the pool"
    with (src / "train_page_labels.csv").open(encoding="utf-8") as f:
        rd = csv.DictReader(f)
        head, rows = rd.fieldnames, [r for r in rd if r["file"].removesuffix(".pdf") in reports]
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "pages").mkdir(parents=True)
    (dst / "vision" / "md").mkdir(parents=True)
    with (dst / "page_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, head)
        w.writeheader()
        w.writerows(rows)
    ids = {r["page_id"] for r in rows}
    for pid in ids:
        shutil.copy(src / "train_pages" / f"{pid}.md", dst / "pages")
        v = src / "train_vision" / "md" / f"{pid}.md"
        if v.exists():
            shutil.copy(v, dst / "vision" / "md")
    with (dst / "context_lines.jsonl").open("w", encoding="utf-8") as f:
        for line in (src / "train_context_lines.jsonl").open(encoding="utf-8"):
            if json.loads(line)["page_id"] in ids:
                f.write(line)
    return len(rows)


def pages(root: Path) -> tuple[dict, dict, dict]:
    """-> page text (read_page), snippets (search results), grep index; as harness_job's grep."""
    from slim.eval import harness as h
    from slim.eval.search_test import load_pages

    text = {pid: t for v in load_pages(False, root).values() for pid, t in v}
    snip = {pid: t[: h.SNIPPET].replace("\n", " ")
            for v in load_pages(True, root).values() for pid, t in v}  # fmt: skip
    gpages = {f: sorted(((pid, h.grep_norm(t)) for pid, t in v), key=lambda x: h.page_no(x[0]))
              for f, v in load_pages(False, root).items()}  # fmt: skip
    return text, snip, gpages


def grep(gpages: dict):
    from slim.eval import harness as h

    def search(f, q, k):  # the grep arm: rank GREP_K pages, show the top k
        return h.grep_search(gpages[f], q, h.GREP_K)[:k]

    return search


def frozen_search(cfg: dict, root: Path):
    """Paper 1's frozen search (D67, D70): trained BGE-M3 + BM25 fused, the 0.6B reranker
    (LoRA merged, served by vLLM) reads the top 20. The stage's pages are encoded first, into
    the stage's own vector folder. Same query twice -> cached result, as harness_job."""
    from slim.eval import embed_pages
    from slim.eval import harness_job as j
    from slim.eval.search_report import Search

    g = cfg["generate"]
    adir = PROC / "rerank_adapter" / g["reranker_adapter"]
    base = json.loads((adir / "adapter" / "adapter_config.json").read_text())[
        "base_model_name_or_path"]  # fmt: skip
    merged = adir / "merged"
    if not (merged / "config.json").exists():
        j.merge_reranker(base, str(adir / "adapter"), merged)
    j.serve([str(merged), "--served-model-name", "reranker", "--runner", "pooling",
             "--max-model-len", "2048", "--gpu-memory-utilization", str(g["rr_mem"])],
            j.RR_PORT)  # fmt: skip
    vecs = root / "vectors" / "ft-b"
    embed_pages.main("ft-b", root=root, out=vecs)
    import torch

    torch.cuda.empty_cache()  # the encoder's cache, before the teacher's vLLM asks for its share
    emb, first_k = j.SEARCHES["r3"]
    search = Search(base, rerank_url=f"http://localhost:{j.RR_PORT}", embed=emb,
                    first_k=first_k, root=root, vec_dir=vecs)  # fmt: skip
    for pid in search.text:  # cut every page once, before threads share
        search.cut(pid)
    lock, cache = threading.Lock(), {}

    def safe_search(f, q, k):
        if (f, q, k) not in cache:
            with lock:  # shared query embedder and BM25 indexes
                cands = search.first_stage(f, q)
            cache[f, q, k] = search.rerank(q, cands)[:k]  # vLLM batches concurrent calls
        return cache[f, q, k]

    return safe_search


# --- the episode ---------------------------------------------------------------------------


def teacher_chat(base_url: str, model: str, **extra):
    """harness.openai_chat, with the thinking kept in usage["reasoning"] (the harness drops it)."""

    def chat(msgs: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        body = {"model": model, "messages": msgs, "tools": tools, **extra}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.loads(r.read())
        m = res["choices"][0]["message"]
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        think = m.get("reasoning_content") or m.get("reasoning") or ""
        usage = (res.get("usage") or {}) | {"thinking_chars": len(think), "reasoning": think}
        usage["forced_close"] = int("limited time by the user" in think)
        return msg, usage

    return chat


def episode(q: dict, post, search, text: dict, snip: dict) -> dict:
    """One pool question through harness.run_question; each assistant message gets its turn's
    thinking as reasoning_content once the episode is over (never sent back to the model)."""
    from slim.eval import harness as h

    thinks: list[str] = []

    def chat(msgs, tools):
        msg, usage = post(msgs, tools)
        thinks.append(usage.pop("reasoning", ""))
        return msg, usage

    rec = h.run_question(as_harness(q), chat, search, text, snip)
    asst = [m for m in rec["messages"] if m["role"] == "assistant"]
    assert len(asst) == len(thinks), (q["id"], len(asst), len(thinks))
    for m, t in zip(asst, thinks, strict=True):
        m["reasoning_content"] = t
    return rec | {k: q[k] for k in ("writer", "type", "report", "direction_checked")}


# --- shards and the hub --------------------------------------------------------------------


def read_jsonl(paths) -> list[dict]:
    out = []
    for p in paths:
        for line in Path(p).open(encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a dead pod
                pass
    return out


class Hub:
    """The private HF dataset holding this run: out/<sub>/<file> <-> repo <name>/<sub>/<file>.
    No HF_DATASET in the environment: local only (dry runs, tests)."""

    def __init__(self, cfg: dict, out: Path):
        self.repo, self.name, self.out = os.environ.get("HF_DATASET"), cfg["name"], out
        self.pool = ThreadPoolExecutor(1)
        if self.repo:
            from huggingface_hub import HfApi

            self.api = HfApi()
            self.api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)

    def pull(self, sub: str) -> None:
        if self.repo:
            from huggingface_hub import snapshot_download

            snapshot_download(self.repo, repo_type="dataset", local_dir=self.out.parent,
                              allow_patterns=[f"{self.name}/{sub}/*"])  # fmt: skip

    def push(self, path: Path) -> None:
        if not self.repo:
            return
        rel = path.relative_to(self.out).as_posix()

        def up():
            for t in range(3):
                try:
                    self.api.upload_file(path_or_fileobj=str(path), repo_id=self.repo,
                                         repo_type="dataset", path_in_repo=f"{self.name}/{rel}",
                                         commit_message=f"{self.name}: {rel}")  # fmt: skip
                    print("pushed", rel, flush=True)
                    return
                except Exception as e:  # noqa: BLE001 - retried, then reported
                    print("push failed", rel, t, repr(e)[:200], flush=True)
                    time.sleep(30)

        self.pool.submit(up)

    def wait(self) -> None:
        self.pool.shutdown(wait=True)


class Shards:
    """Append-only part-NNNN.jsonl files of `size` records; a closed shard is pushed."""

    def __init__(self, d: Path, size: int, hub: Hub):
        d.mkdir(parents=True, exist_ok=True)
        self.d, self.size, self.hub, self.lock = d, size, hub, threading.Lock()
        parts = sorted(d.glob("part-*.jsonl"))
        self.done = {r["id"] for r in read_jsonl(parts)}
        self.i = int(parts[-1].stem.split("-")[1]) + 1 if parts else 0
        self.f, self.n = None, 0

    def write(self, rec: dict) -> None:
        with self.lock:
            if self.f is None:
                path = self.d / f"part-{self.i:04d}.jsonl"
                self.f, self.n = path.open("w", encoding="utf-8"), 0
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
            self.n += 1
            if self.n >= self.size:
                self._close()

    def _close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.hub.push(self.d / f"part-{self.i:04d}.jsonl")
            self.f, self.i = None, self.i + 1

    def close(self) -> None:
        with self.lock:
            self._close()


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name()
    except Exception:  # noqa: BLE001 - CPU box
        return "none"


# --- generate (GPU) ------------------------------------------------------------------------


def serve_args(cfg: dict) -> list[str]:
    from slim.eval import harness_job as j

    g = cfg["generate"]
    return [cfg["teacher"], "--revision", cfg["teacher_revision"], "--language-model-only",
            "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
            "--reasoning-config", j.REASONING, "--enable-prefix-caching",
            "--served-model-name", "policy", "--max-model-len", str(g["max_len"]),
            "--gpu-memory-utilization", str(g["gpu_mem"]), "--max-num-seqs", str(g["workers"]),
            "--enable-auto-tool-choice", "--seed", str(cfg["seed"])]  # fmt: skip


def generate(cfg: dict, out: Path, limit: int = 0) -> None:
    from slim.eval import harness as h
    from slim.eval import harness_job as j

    g = cfg["generate"]
    if g["search"] == "grep":  # the D27 contest's harness; the run uses r3 (2026-12-10)
        h.use_grep_tool()
    hub = Hub(cfg, out)
    hub.pull("episodes")
    shards = Shards(out / "episodes", g["shard"], hub)
    qs = pool(cfg)[:limit] if limit else pool(cfg)
    todo = [q for q in qs if q["id"] not in shards.done]
    print(f"{len(qs) - len(todo)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    root = Path(cfg.get("stage", STAGE))
    text, snip, gp = pages(root)
    search = grep(gp) if g["search"] == "grep" else frozen_search(cfg, root)  # reranker first
    pol, plock, restarts = [j.serve(serve_args(cfg), j.POLICY_PORT)], threading.Lock(), [0]
    dog = j._Watchdog()

    def healthy() -> bool:
        try:
            urllib.request.urlopen(f"http://localhost:{j.POLICY_PORT}/health", timeout=10)
            return True
        except Exception:  # noqa: BLE001 - refused, 500 (engine dead) or timeout
            return False

    def restart() -> bool:
        """The teacher's vLLM died mid-run (CUBLAS fault, H100 NVL, 2026-12-12) and every later
        episode failed as lost: bring it back, up to g["max_restarts"] times."""
        with plock:
            if healthy():  # another worker already restarted it
                return True
            if restarts[0] >= g["max_restarts"]:
                return False
            restarts[0] += 1
            old = pol[0]
            if old.poll() is None:
                old.terminate()
                try:
                    old.wait(60)
                except subprocess.TimeoutExpired:
                    old.kill()
            print(f"policy vLLM down (exit {old.returncode}): restart {restarts[0]}", flush=True)
            pol[0] = j.serve(serve_args(cfg), j.POLICY_PORT)
            dog.kick()
            return True

    post = teacher_chat(f"http://localhost:{j.POLICY_PORT}/v1", "policy",
                        max_tokens=g["max_tokens"], **cfg["sampling"],
                        **j.BUDGET[g["budget"]])  # fmt: skip
    t0, n, tok, stop, down = time.time(), [0], Counter(), threading.Event(), threading.Event()

    def one(q, tries=2):
        if stop.is_set() or down.is_set():
            return
        try:
            rec = episode(q, post, search, text, snip)
        except Exception as e:  # noqa: BLE001 - a lost episode is recorded, not retried
            if not healthy():  # the server failed, not the episode: never recorded, retried
                if tries and restart():
                    return one(q, tries - 1)
                down.set()  # out of restarts: stop, the unrecorded ids are left for a rerun
                return
            rec = {"id": q["id"], "failed": repr(e)[:300]} | {
                k: q[k] for k in ("writer", "type", "report", "direction_checked")
            }
        shards.write(rec)
        dog.kick()
        with shards.lock:
            n[0] += 1
            tok.update(tokens_in=rec.get("tokens_in", 0), tokens_out=rec.get("tokens_out", 0))
            k = n[0]
        if k % 50 == 0:
            hrs = (time.time() - t0) / 3600
            proj = hrs * len(todo) / k
            print(f"{k}/{len(todo)} in {hrs:.2f} h, projected {proj:.1f} h, {dict(tok)}",
                  flush=True)  # fmt: skip
            if k == g["gate_after"] and proj > g["max_hours"]:  # budget gate: stop, keep shards
                print(f"STOP: projected {proj:.1f} h > max_hours {g['max_hours']}", flush=True)
                stop.set()

    try:
        with ThreadPoolExecutor(g["workers"]) as ex:
            list(ex.map(one, todo))
    finally:
        shards.close()
        dog.stop()
        j._stop_servers()
        meta = {
            "episodes": n[0],
            "seconds": round(time.time() - t0),
            **tok,
            "stopped_by_gate": stop.is_set(),
            "policy_restarts": restarts[0],
            "stopped_server_down": down.is_set(),
            "serve": serve_args(cfg),
            "sha": os.environ.get("GIT_SHA"),
            "gpu": os.environ.get("RUNPOD_GPU_NAME") or gpu_name(),
        }
        path = out / "episodes" / f"meta-{int(t0)}.json"
        path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        hub.push(path)
        hub.wait()
    if down.is_set():
        sys.exit(f"policy vLLM down after {restarts[0]} restarts: rerun to finish the rest")
    if stop.is_set():
        sys.exit(2)


# --- filter (CPU) --------------------------------------------------------------------------


def renderable(rec: dict) -> bool:
    """Every tool call's arguments are a JSON object (the template iterates them)."""
    for m in rec.get("messages", []):
        for c in m.get("tool_calls") or []:
            try:
                if not isinstance(json.loads(c["function"].get("arguments") or "{}"), dict):
                    return False
            except json.JSONDecodeError:
                return False
    return True


def keep(rec: dict, require_cited_ok: bool = False, drop_rejected_refusals: bool = False) -> bool:
    """The harness grade: within TOL of the code gold (scale-aware), or an abstention on an
    unanswerable question. Optionally also a supported citation (cited_ok). Optionally drop an
    abstention after a rejected answer: the harness takes one number only, so a rating, list or
    breakdown the teacher found is rejected and it then refuses (hand check 2026-12-16)."""
    if rec.get("failed") or not rec["grade"]["correct"]:
        return False
    if drop_rejected_refusals and rec["type"] == "unanswerable" and rec.get("rejected_answers"):
        return False
    if rec["type"] != "unanswerable" and require_cited_ok and not rec["grade"]["cited_ok"]:
        return False
    return renderable(rec)


def keep_report(
    recs: list[dict], qs: list[dict], require_cited_ok: bool = False, drop_rej: bool = False
) -> tuple[dict, list[str], list[str]]:
    """Keep rates over the asked questions (a lost or missing episode counts as not kept).
    Returns the report, the training ids, and the number-correct ids (all scored, so a
    number-only SFT can be trained later from the same run)."""
    by_id = {r["id"]: r for r in recs}
    kept = {i for i, r in by_id.items() if keep(r, require_cited_ok, drop_rej)}
    cited = {i for i, r in by_id.items() if keep(r, True, drop_rej)}
    number = {i for i, r in by_id.items() if keep(r, False, drop_rej)}

    def rate(sel) -> dict:
        ids = [q["id"] for q in qs if sel(q)]
        k = sum(i in kept for i in ids)
        return {"asked": len(ids), "kept": k, "rate": round(k / max(len(ids), 1), 4)}

    lost = Counter("missing" if q["id"] not in by_id else "failed" for q in qs
                   if q["id"] not in by_id or by_id[q["id"]].get("failed"))  # fmt: skip
    return (
        {
            "all": rate(lambda q: True),
            "by_type": {
                t: rate(lambda q, t=t: q["type"] == t) for t in sorted({q["type"] for q in qs})
            },  # fmt: skip
            "by_writer": {
                w: rate(lambda q, w=w: q["writer"] == w) for w in sorted({q["writer"] for q in qs})
            },  # fmt: skip
            "direction_unchecked": rate(lambda q: not q["direction_checked"]),
            "kept_if_cited_ok_required": len(cited),
            "kept_number_only": len(number),
            # right number, unsupported citation: a paper 1 finding on the teacher itself
            "right_number_bad_cite": len(number - cited),
            "unrenderable": sum(
                1
                for r in by_id.values()
                if not r.get("failed") and r["grade"]["correct"] and not renderable(r)
            ),  # fmt: skip
            "lost": dict(lost),
            "require_cited_ok": require_cited_ok,
            "dropped_rejected_refusals": sum(
                1 for r in by_id.values() if keep(r) and not keep(r, False, True)
            )
            if drop_rej
            else 0,  # fmt: skip
        },
        sorted(kept),
        sorted(number),
    )


def filter_run(cfg: dict, out: Path) -> dict:
    """train_ids.txt: the SFT set. kept_ids.txt: every number-correct episode, all scored."""
    recs = read_jsonl(sorted((out / "episodes").glob("part-*.jsonl")))
    rep, train, number = keep_report(
        recs,
        pool(cfg),
        cfg["keep"]["require_cited_ok"],
        cfg["keep"].get("drop_rejected_refusals", False),
    )
    (out / "train_ids.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "kept_ids.txt").write_text("\n".join(number) + "\n", encoding="utf-8")
    (out / "keep_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return rep


# --- rendering in the student's template (CPU) ---------------------------------------------


def _for_template(m: dict) -> dict:
    """A harness message as vLLM hands it to the chat template: tool arguments parsed."""
    m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")}
    if m.get("tool_calls"):
        m["tool_calls"] = [c | {"function": c["function"] | {
            "arguments": json.loads(c["function"].get("arguments") or "{}")}}
            for c in m["tool_calls"]]  # fmt: skip
    return m


def target_turn(msgs: list[dict], i: int, mode: str = "clean") -> bool:
    """mode clean: the turn calls a tool and none of its results is an error or a rejection."""
    if not msgs[i].get("tool_calls"):
        return False
    if mode == "all":
        return True
    j, bad = i + 1, False
    while j < len(msgs) and msgs[j]["role"] == "tool":
        bad |= msgs[j]["content"].startswith(("error:", "answer not accepted"))
        j += 1
    return not bad


def turns(rec: dict, tok, tools: list[dict], mode: str = "clean") -> list[dict]:
    """-> [{turn, prompt, target}] text pairs, one per target assistant turn (module doc)."""
    msgs, out = rec["messages"], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant" or not target_turn(msgs, i, mode):
            continue
        hist = [_for_template(x) for x in msgs[:i]]  # as sent: no reasoning_content
        prompt = tok.apply_chat_template(hist, tools=tools, add_generation_prompt=True,
                                         tokenize=False)  # fmt: skip
        cur = _for_template(m) | {"reasoning_content": m.get("reasoning_content") or ""}
        full = tok.apply_chat_template(hist + [cur], tools=tools, tokenize=False)
        if not full.startswith(prompt):
            raise ValueError(f"{rec['id']} turn {i}: the render is not prompt + target")
        target = full[len(prompt) :].removesuffix("\n")
        assert target.endswith("<|im_end|>"), (rec["id"], i)
        out.append({"turn": i, "prompt": prompt, "target": target})
    return out


def encode(tok, ex: dict) -> tuple[list[int], list[int]]:
    """Prompt as vLLM tokenizes the rendered prompt; target as its canonical encoding."""
    p = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
    t = tok(ex["target"], add_special_tokens=False)["input_ids"]
    return p, t


def prompt_hash(ids: list[int]) -> str:
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:16]


# --- storage -------------------------------------------------------------------------------


def pack(flat, target: list[int], start: int, k: int):
    """FlatLogprobs-like prompt logprobs (start_indices, end_indices, token_ids, logprobs, ranks;
    rows after `start` scored) -> ids [n, k] int32 and lp [n, k] float16 in rank order, plus the
    target token's logprob and rank (rank > k when it is outside the top k)."""
    import numpy as np

    n = len(target)
    ids = np.full((n, k), -1, np.int32)
    lp = np.full((n, k), -np.inf, np.float16)
    tlp, trank = np.zeros(n, np.float32), np.zeros(n, np.int32)
    for r in range(n):
        pos, found = start + 1 + r, False
        for e in range(flat.start_indices[pos], flat.end_indices[pos]):
            t, v, rank = flat.token_ids[e], flat.logprobs[e], flat.ranks[e]
            if t == target[r]:
                tlp[r], trank[r], found = v, rank, True
            if rank is not None and rank <= k:
                ids[r, rank - 1], lp[r, rank - 1] = t, v
        if not found:
            raise ValueError(f"row {r}: target token {target[r]} not in the returned logprobs")
    return ids, lp, tlp, trank


def save_shard(path: Path, rows: list[dict], arrays: list[tuple]) -> None:
    """rows: index entries (id, turn, prompt_len, prompt_sha); arrays: pack() results + target."""
    import numpy as np

    off, index = 0, []
    for r, a in zip(rows, arrays, strict=True):
        index.append(r | {"offset": off, "rows": len(a[0])})
        off += len(a[0])
    cat = lambda i, dt: np.concatenate([a[i] for a in arrays]).astype(dt)  # noqa: E731
    np.savez(path, ids=cat(0, np.int32), lp=cat(1, np.float16), tgt_lp=cat(2, np.float16),
             tgt_rank=cat(3, np.int32), tgt=cat(4, np.int32))  # fmt: skip
    path.with_suffix(".index.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in index), encoding="utf-8"
    )


def bytes_per_row(k: int) -> int:
    return k * (4 + 2) + 2 + 4 + 4  # ids, lp; tgt_lp, tgt_rank, tgt


# --- score (GPU) ---------------------------------------------------------------------------


def student_tok(cfg: dict):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["student"], revision=cfg["student_revision"])


def tools_for_render() -> list[dict]:
    from slim.eval import harness as h

    h.use_grep_tool()
    return h.TOOLS


def score(cfg: dict, out: Path, limit: int = 0) -> None:
    import numpy as np
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    s, k = cfg["score"], cfg["score"]["top_k"]
    tok, tools = student_tok(cfg), tools_for_render()
    teach = AutoTokenizer.from_pretrained(cfg["teacher"], revision=cfg["teacher_revision"])
    assert teach.get_vocab() == tok.get_vocab(), "teacher and student vocabularies differ (D27)"
    kept = set((out / "kept_ids.txt").read_text(encoding="utf-8").split())
    recs = [r for r in read_jsonl(sorted((out / "episodes").glob("part-*.jsonl")))
            if r["id"] in kept]  # fmt: skip
    recs = sorted({r["id"]: r for r in recs}.values(), key=lambda r: r["id"])
    recs = recs[:limit] if limit else recs
    hub = Hub(cfg, out)
    hub.pull("scores")
    d = out / "scores"
    d.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=cfg["teacher"], revision=cfg["teacher_revision"], dtype="bfloat16",
              max_model_len=s["max_len"], gpu_memory_utilization=s["gpu_mem"],
              max_logprobs=k, enable_prefix_caching=True, language_model_only=True,
              max_num_seqs=s["max_seqs"], seed=cfg["seed"])  # fmt: skip
    reuse = s["prefix_cache"]

    def run(batch: list[tuple], no_cache: bool) -> list:
        prompts = [TokensPrompt(prompt_token_ids=p + t) for p, t in batch]
        params = [SamplingParams(max_tokens=1, prompt_logprobs=k, prompt_logprob_start=len(p) - 1,
                                 flat_logprobs=True, detokenize=False,
                                 skip_reading_prefix_cache=no_cache) for p, _ in batch]  # fmt: skip
        res = llm.generate(prompts, params, use_tqdm=False)
        pairs = zip(res, batch, strict=True)
        return [pack(o.prompt_logprobs, t, len(p) - 1, k) for o, (p, t) in pairs]

    size, t0, rows_done = s["shard"], time.time(), 0
    for si in range(0, len(recs), size):
        path = d / f"part-{si // size:04d}.npz"
        if path.exists():
            continue
        idx, arrs = [], []
        for gi in range(si, min(si + size, len(recs)), s["group"]):
            group = [(r["id"], [(ex, *encode(tok, ex))
                                for ex in turns(r, tok, tools, s["targets"])])
                     for r in recs[gi : gi + s["group"]]]  # fmt: skip
            for t in range(max(len(x) for _, x in group)):  # turn rounds: history stays cached
                todo = [(rid, x[t]) for rid, x in group if t < len(x)]
                batch = [(p, tt) for _, (_, p, tt) in todo]
                got = run(batch, not reuse)
                if reuse and si == 0 and gi == 0 and t == 1:  # self-check: cache vs no cache
                    ref = run(batch, True)
                    ab = list(zip(got, ref, strict=True))
                    same = np.mean([np.mean(a[0][:, 0] == b[0][:, 0]) for a, b in ab])
                    diff = max(float(np.max(np.abs(a[2] - b[2]))) for a, b in ab)
                    print(f"prefix-cache check: top-1 agree {same:.4f}, max |dlp| {diff:.4f}")
                    if same < s["check_top1"]:
                        reuse, got = False, ref
                        print("prefix cache off for the rest of the run", flush=True)
                for (rid, (ex, p, tt)), a in zip(todo, got, strict=True):
                    idx.append({"id": rid, "turn": ex["turn"], "prompt_len": len(p),
                                "prompt_sha": prompt_hash(p)})  # fmt: skip
                    arrs.append((*a, np.asarray(tt, np.int32)))
        save_shard(path, idx, arrs)
        rows_done += sum(len(a[0]) for a in arrs)
        hub.push(path)
        hub.push(path.with_suffix(".index.jsonl"))
        print(f"{path.name}: {len(idx)} turns, {rows_done} rows in {time.time() - t0:.0f}s",
              flush=True)  # fmt: skip
    meta = {"rows": rows_done, "seconds": round(time.time() - t0), "prefix_cache": reuse, "k": k,
            "sha": os.environ.get("GIT_SHA"), "gpu": gpu_name()}  # fmt: skip
    (d / f"meta-{int(t0)}.json").write_text(json.dumps(meta), encoding="utf-8")
    hub.push(d / f"meta-{int(t0)}.json")
    hub.wait()


# --- check and report (CPU) ----------------------------------------------------------------


def check(cfg: dict) -> dict:
    """Everything the GPU steps need, without a GPU: data, conversion, grep, rendering."""
    from slim.eval import harness as h

    qs = pool(cfg)
    root = Path(cfg.get("stage", STAGE))
    text, snip, gp = pages(root)
    hq = [as_harness(q) for q in qs]
    missing = [q["id"] for q in hq if f"{q['filing']}_p{min(q['gold_pages'])}" not in text]
    nogold = [q["id"] for q in hq if q["type"] != "unanswerable" and h.number(q["answer"]) is None]
    if cfg["generate"]["search"] != "grep":  # what frozen_search loads on the pod
        from slim.eval.search_report import EMBEDDERS

        ad = PROC / "rerank_adapter" / cfg["generate"]["reranker_adapter"] / "adapter"
        for f in (Path(EMBEDDERS["ft-b"][0]) / "model.safetensors", ad / "adapter_config.json"):
            assert f.exists(), f"missing {f}"
    search = grep(gp)  # a CPU smoke of the pages only; the run's search needs a GPU
    hits = [len(search(q["filing"], q["question"], h.TOP_K)) for q in hq[:50]]
    tok, tools = student_tok(cfg), tools_for_render()
    demo = {"id": "demo", "messages": [
        {"role": "system", "content": h.SYSTEM.format(filing=qs[0]["report"], turns=h.MAX_TURNS)},
        {"role": "user", "content": qs[0]["question"]},
        {"role": "assistant", "content": "", "reasoning_content": "search first",
         "tool_calls": [{"id": "a", "type": "function", "function": {
             "name": "search", "arguments": json.dumps({"query": "רווח"})}}]},
        {"role": "tool", "tool_call_id": "a", "content": "page 1: x\n[turns left: 11]"},
        {"role": "assistant", "content": "", "reasoning_content": "done",
         "tool_calls": [{"id": "b", "type": "function", "function": {
             "name": "answer", "arguments": json.dumps({"not_in_report": True})}}]},
        {"role": "tool", "tool_call_id": "b",
         "content": "accepted\n[turns left: 10]"}]}  # fmt: skip
    ex = turns(demo, tok, tools)
    res = {"questions": len(qs), "types": dict(Counter(q["type"] for q in qs)),
           "pages": len(text), "reports": len(gp), "gold_page_missing": len(missing),
           "gold_not_number": len(nogold), "grep_empty_of_50": hits.count(0),
           "demo_turns": len(ex), "demo_target_tokens": [len(encode(tok, e)[1]) for e in ex],
           "serve": " ".join(a if " " not in a else "'...'" for a in serve_args(cfg)),
           "bytes_per_row": bytes_per_row(cfg["score"]["top_k"])}  # fmt: skip
    print(json.dumps(res, indent=1, ensure_ascii=False))
    assert not missing and not nogold and len(ex) == 2
    return res


def report(cfg: dict, out: Path, log_wandb: bool) -> dict:
    import numpy as np

    rep = filter_run(cfg, out)
    recs = read_jsonl(sorted((out / "episodes").glob("part-*.jsonl")))
    metas = [json.loads(p.read_text()) for p in sorted((out / "episodes").glob("meta-*.json"))]
    res = {"keep": rep, "generate": {
        "episodes": len(recs), "seconds": sum(m["seconds"] for m in metas),
        "tokens_in": sum(r.get("tokens_in", 0) for r in recs),
        "tokens_out": sum(r.get("tokens_out", 0) for r in recs)}}  # fmt: skip
    shards = sorted((out / "scores").glob("part-*.npz"))
    if shards:
        k, rows, tail, intop, nbytes = cfg["score"]["top_k"], 0, [], [], 0
        for p in shards:
            z = np.load(p)
            rows += len(z["tgt"])
            nbytes += p.stat().st_size
            tail.append(1 - np.exp(z["lp"].astype(np.float32)).sum(1))
            intop.append(z["tgt_rank"] <= k)
        tail, intop = np.concatenate(tail), np.concatenate(intop)
        res["score"] = {"rows": rows, "bytes": nbytes, "top_k": k,
                        "tail_mass_mean": float(tail.mean()),
                        "tail_mass_p99": float(np.quantile(tail, 0.99)),
                        "target_in_top_k": float(intop.mean())}  # fmt: skip
    print(json.dumps(res, indent=1))
    (out / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if log_wandb:
        import wandb

        from slim.eval.cpt_lr import flatten
        from slim.eval.track import load_env, run_id

        load_env()
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout  # noqa: E731
        sha = git("rev-parse", "HEAD").strip() + ("-dirty" if git("status", "--porcelain") else "")
        w = wandb.init(entity="liranm-slim", project="makor-sft", group="teacher-data",
                       job_type="data", name=f"teacher/{cfg['name']}",
                       id=run_id("sft-teacher", cfg["name"], json.dumps(res, sort_keys=True)),
                       resume="allow", config=cfg | {"sha": sha})  # fmt: skip
        w.summary.update(flatten(res))
        w.finish()
        print("W&B run:", w.id)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("stage", "check", "generate", "filter", "score", "report"))
    p.add_argument("config")
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    cfg = load_cfg(a.config)
    if a.limit:  # a short test never mixes into the real run's shards on the hub
        cfg["name"] += f"-smoke{a.limit}"
    out = a.out or LOCAL / cfg["name"]
    if a.step == "stage":
        print(stage(cfg), "pages staged in", STAGE)
    elif a.step == "check":
        check(cfg)
    elif a.step == "generate":
        generate(cfg, out, a.limit)
    elif a.step == "filter":
        filter_run(cfg, out)
        hub = Hub(cfg, out)
        for f in ("kept_ids.txt", "train_ids.txt", "keep_report.json"):
            hub.push(out / f)
        hub.wait()
    elif a.step == "score":
        score(cfg, out, a.limit)
    else:
        report(cfg, out, a.wandb)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
