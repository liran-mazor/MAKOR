# One harness job (D54) on one GPU box: the policy model and the D52 LoRA reranker (merged once)
# are both served by vLLM, and every question runs through the frozen harness with the real
# search tool. Shared by the Modal wrapper (runs/modal_jobs/harness_r2.py) and the RunPod pod
# (runs/runpod/harness.sh). Variants: "base" (frozen harness), "abstain" (round 1's "three empty
# searches" rule), "top10" (10 search results, not 5), "split" (top10 plus a rule to search for
# each number separately), the thinking budgets (think0, b512, b2048) and "celledit" (D60).
import atexit
import faulthandler
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

QWEN3 = ["--reasoning-parser", "qwen3", "--tool-call-parser", "hermes"]
MODELS = {  # policy model -> its vLLM flags (D54)
    "qwen": ["Qwen/Qwen3.5-4B", "--language-model-only", "--reasoning-parser", "qwen3",
             "--tool-call-parser", "qwen3_coder"],
    "dicta": ["dicta-il/DictaLM-3.0-1.7B-Instruct", "--tool-call-parser", "hermes"],
    "qwen3-0.6b": ["Qwen/Qwen3-0.6B", *QWEN3],
    "qwen3-1.7b": ["Qwen/Qwen3-1.7B", *QWEN3],
    "qwen3-8b": ["Qwen/Qwen3-8B", *QWEN3],
    # Gemma 4 baseline (reviewer check, not a re-pick); vLLM 0.34.0 takes the thinking markers
    # for the budget from its gemma4 reasoning parser
    "gemma4-e4b": ["google/gemma-4-E4B-it", "--language-model-only", "--reasoning-parser",
                   "gemma4", "--tool-call-parser", "gemma4"],
    # HEBATRON baseline (reviewer check, 2026-12-05): Nemotron-3-Nano 30B MoE, ~64 GB in BF16, so
    # it needs an H200 (MAKOR_GPU=H200); its chat template uses the qwen3_coder tool format
    "hebatron": ["HebArabNlpProject/Hebatron", "--reasoning-parser", "nemotron_v3",
                 "--tool-call-parser", "qwen3_coder"],
}  # fmt: skip
# API policies (D27 teacher contest, 2026-12-07): served over OpenRouter, not vLLM, grep search
# only (no GPU). One pinned provider endpoint, no fallbacks, every sent parameter honoured.
# Sampling: the model card's thinking/general set (checked 2026-12-07); min_p 0.0 is the default,
# not sent, as the pinned endpoint does not list it. b512 maps to reasoning.max_tokens (the
# provider may not honour it; the run logs reasoning tokens). Calls whose prompt + max_tokens
# exceed max_len fail the question, as vLLM's 400 does on the GPU runs. Spend stops at API_CAP.
API = {"qwen3.6-27b": {"model": "qwen/qwen3.6-27b", "provider": "chutes/fp8",
                       "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                    "presence_penalty": 0.0}},
       # model card's thinking set (checked 2026-12-08); its card has one set, not general/coding
       "qwen3.5-397b": {"model": "qwen/qwen3.5-397b-a17b", "provider": "deepinfra/fp8",
                        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                                     "min_p": 0.0, "presence_penalty": 0.0}}}  # fmt: skip
API_URL = "https://openrouter.ai/api/v1"
API_CAP = float(os.environ.get("MAKOR_API_CAP_USD", "4"))
API_USE = {"usd": 0.0, "calls": 0, "retries": 0, "reasoning_tokens": 0, "providers": {}}
HEBATRON = {"temperature": 0.7, "top_p": 0.9}  # model-card sampling (checked 2026-12-05)
BIG_MEM = {"hebatron": (0.75, 0.15)}  # policy, reranker GPU share on a 141 GB H200
# Gemma 4's model-card sampling, one set for every use (checked 2026-11-30). Thinking is off
# unless the chat template is asked for it.
GEMMA = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
CFG = {"k": 1, "workers": 24, "max_tokens": 4096, "gpu_mem": 0.55, "rr_mem": 0.3, "max_len": 65536}
HANG_S = 1200  # no record for 20 min: print every thread's stack and exit (a hang, 2026-11-25)
RULE = (
    " The\n  report covers only its own period and the comparison periods it prints. If three"
    " searches\n  with different words find nothing relevant, answer not_in_report=true; don't"
    " keep searching."
)
# Thinking-budget sweep (Phase 3, docs/notes/phase3_research.md 2a): per-step thinking-token cap.
# vLLM forces Qwen's closing phrase at the cap. "think0" = thinking off (the chat template's
# enable_thinking=False), not budget 0. "base" is the frozen setting (no cap, max_tokens 4096).
FORCED = (
    "Considering the limited time by the user, I have to give the solution based on the thinking"
    " directly now."
)
REASONING = json.dumps(
    {"reasoning_start_str": "<think>", "reasoning_end_str": f"\n\n{FORCED}\n</think>\n\n"}
)
BUDGET = {"b512": {"thinking_token_budget": 512}, "b2048": {"thinking_token_budget": 2048},
          "think0": {"chat_template_kwargs": {"enable_thinking": False}}}  # fmt: skip
FROZEN_BUDGET = "b512"  # D66: the cap every run uses from round 3 on (celledit included)
# Qwen3.5's model-card sampling for general tasks, one set per mode (checked 2026-11-24). Runs up
# to D66's first sweep sent none, so vLLM used temperature 1.0, top_p 1.0 and no top_k.
SAMPLING = {
    "think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
              "presence_penalty": 1.5},
    "nothink": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5},
}  # fmt: skip
SEARCHES = {"r2": ("bgem3", 50), "r3": ("ft-b", 20), "base": ("bgem3", 20), "api": ("gemini", 20),
            "grep": (None, 20)}  # fmt: skip
# "grep": exploratory arm (docs/notes/grep_arm_plan.md), plain text search, no embedder or reranker
# "base": D72 end-to-end, untrained BGE-M3 with the reranker reading 20, as MAKOR-Embed does
POLICY_PORT, RR_PORT = 18000, 18001  # RunPod images proxy 8000/8001 through nginx
VLLM = "vllm==0.34.0"  # pinned: the version of the D66 sweep; every harness run uses the same
SPLIT_AT = "never from memory."
SPLIT = (
    "\n- Many questions need numbers from two different pages. Search for each number separately."
)


def ctx_labels(proc: Path, out: Path) -> None:
    """page_labels.csv cut to pages with a context line: the frozen page set (5,116), without
    filings whose lines are still pending (phoenixfin_2026_Q2). One row per line in that file."""
    ctx = {json.loads(x)["page_id"] for x in (proc / "context_lines.jsonl").open(encoding="utf-8")}
    rows = (proc / "page_labels.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    keep = [r for r in rows[1:] if r.split(",", 1)[0] in ctx]
    out.write_text(rows[0] + "".join(keep), encoding="utf-8")


def merge_reranker(base: str, adapter: str, out: Path) -> None:
    """Fold the LoRA into the reranker once, on CPU, so vLLM can serve it as a plain model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    m = AutoModelForSequenceClassification.from_pretrained(base, torch_dtype=torch.bfloat16)
    m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out)
    tok.save_pretrained(out)


_SERVERS: list[subprocess.Popen] = []  # every vLLM this process started; killed on any exit


def _stop_servers() -> None:
    for srv in _SERVERS:
        if srv.poll() is None:
            srv.terminate()
    for srv in _SERVERS:
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    _SERVERS.clear()


atexit.register(_stop_servers)  # an exception out of job() still stops the servers


class _Watchdog:
    """No record for HANG_S: dump every thread's stack, stop our vLLM servers, exit.
    Replaces faulthandler's exit=True, which skipped cleanup and left both servers up, so the
    next job scored against the old model (inject pod, 2026-12-05 12:01Z)."""

    def __init__(self) -> None:
        self.t, self.on = time.time(), True
        threading.Thread(target=self._run, daemon=True).start()

    def kick(self) -> None:
        self.t = time.time()

    def stop(self) -> None:
        self.on = False

    def _run(self) -> None:
        while self.on:
            time.sleep(30)
            if self.on and time.time() - self.t > HANG_S:
                print(f"hang: no record for {HANG_S}s", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                _stop_servers()
                sys.stdout.flush()
                os._exit(1)


def serve(args: list[str], port: int) -> subprocess.Popen:
    import urllib.request

    url = f"http://localhost:{port}/v1/models"
    try:  # a leftover server on this port would answer for ours (inject pod, 2026-12-05)
        urllib.request.urlopen(url, timeout=5)
        raise RuntimeError(f"port {port} already serving; stop the old vLLM first")
    except OSError:
        pass
    srv = subprocess.Popen(["vllm", "serve", *args, "--port", str(port)])
    _SERVERS.append(srv)
    for _ in range(180):
        try:
            served = json.load(urllib.request.urlopen(url, timeout=5))["data"]
        except Exception:
            if srv.poll() is not None:
                raise RuntimeError(f"vLLM on {port} exited") from None
            time.sleep(10)
            continue
        roots = {m.get("root") for m in served}
        if srv.poll() is not None or args[0] not in roots:
            raise RuntimeError(f"port {port} serves {roots}, expected {args[0]}")
        return srv
    raise RuntimeError(f"vLLM on {port} never came up")


def api_chat(model: str, max_tokens: int, max_len: int, cap: dict):
    """The OpenRouter policy for an API model: pinned provider, retries on 429/5xx, spend cap."""
    import urllib.error

    from slim.eval import harness as h
    from slim.eval.track import load_env

    load_env()
    a, lock = API[model], threading.Lock()
    budget = cap.get("thinking_token_budget")
    reasoning = {"max_tokens": budget} if budget else {}
    inner = h.openai_chat(API_URL, a["model"], api_key=os.environ["OPENROUTER_API_KEY"],
                          max_tokens=max_tokens, **a["sampling"],
                          provider={"order": [a["provider"]], "allow_fallbacks": False,
                                    "require_parameters": True},
                          **({"reasoning": reasoning} if reasoning else {}))  # fmt: skip

    def chat(msgs: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        for i in range(4):
            if API_USE["usd"] >= API_CAP:
                raise RuntimeError(f"API spend cap ${API_CAP} reached")
            try:
                msg, usage = inner(msgs, tools)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                code = getattr(e, "code", None)
                if i == 3 or (code is not None and code != 429 and code < 500):
                    raise
                with lock:
                    API_USE["retries"] += 1
                time.sleep(10 * (i + 1))
        with lock:
            API_USE["usd"] += float(usage.get("cost") or 0)
            API_USE["calls"] += 1
            det = usage.get("completion_tokens_details") or {}
            API_USE["reasoning_tokens"] += det.get("reasoning_tokens") or 0
            p = usage.get("provider", "?")
            API_USE["providers"][p] = API_USE["providers"].get(p, 0) + 1
        if usage.get("prompt_tokens", 0) + max_tokens > max_len:  # vLLM would have sent a 400
            raise RuntimeError(f"context over max_len {max_len}")
        return msg, usage

    return chat


def job(
    adapter_dir: Path,
    out_dir: Path,
    variants: list[str],
    smoke=0,
    model="qwen",
    k=1,
    segment="single",
    commit=lambda: None,
    sampling=True,  # D66: model-card sampling is frozen
    search_setup="r3",  # D67; "r2" = round 2's search (BGE-M3, reranker reads 50)
    split="dev",  # "sealed": the D75/D77 sealed run (D71's 220 + D77's 491)
) -> list[dict]:
    """adapter_dir holds adapter/ (and merged/ once built); per-variant JSONL goes to out_dir."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from slim.eval import harness as h
    from slim.eval.search_report import COHERE, RERANK_06B, RERANK_4B, Search
    from slim.eval.search_test import PROC, load_pages

    c = CFG | {"k": k}
    if model in BIG_MEM:
        c["gpu_mem"], c["rr_mem"] = BIG_MEM[model]
    api = search_setup == "api"  # D73: Gemini + Cohere over their APIs, no local reranker
    grep = search_setup == "grep"  # exploratory: plain text search in the harness, no models
    if grep:
        assert not any(v in ("celledit", "inject") for v in variants), "grep: base variants only"
        h.use_grep_tool()
    acfg = adapter_dir / "adapter" / "adapter_config.json"
    if acfg.exists():
        base = json.loads(acfg.read_text()).get("base_model_name_or_path") or RERANK_4B
        merged = adapter_dir / "merged"  # the 4B (D52) or the 0.6B (D70), LoRA merged
    else:  # no adapter: the untrained reranker as published (D72 end-to-end)
        base = merged = RERANK_06B
    if api:
        base = merged = COHERE
    if not (api or grep) and acfg.exists() and not (merged / "config.json").exists():
        merge_reranker(base, str(adapter_dir / "adapter"), merged)
        commit()
    mem = "--gpu-memory-utilization"
    if not (api or grep):
        serve([str(merged), "--served-model-name", "reranker",
               "--runner", "pooling", "--max-model-len", "2048", mem,
               str(c["rr_mem"])], RR_PORT)  # fmt: skip
    remote = model in API
    assert not remote or grep, "API policies run with grep search only"
    if not remote:
        serve([*MODELS[model], "--served-model-name", "policy",
               "--max-model-len", str(c["max_len"]), mem, str(c["gpu_mem"]),
               "--enable-auto-tool-choice",
               *(["--reasoning-config", REASONING] if model == "qwen" else [])],
              POLICY_PORT)  # fmt: skip
    dog = _Watchdog()
    emb, first_k = SEARCHES[search_setup]
    root = PROC / "test" if split == "sealed" else PROC
    if grep:  # the agent reads the same pages and snippets; no Search object, no models
        search = None
        gtext = {pid: t for v in load_pages(True, root).values() for pid, t in v}  # snippets
        gpages = {f: sorted(((pid, h.grep_norm(t)) for pid, t in v), key=lambda x: h.page_no(x[0]))
                  for f, v in load_pages(False, root).items()}  # fmt: skip
    else:
        search = Search(base, rerank_url=f"http://localhost:{RR_PORT}", embed=emb,
                        first_k=first_k, sealed=split == "sealed")  # fmt: skip
        gtext = search.text
    for pid in [] if api or grep else search.text:  # cut every page once, before threads share
        search.cut(pid)
    lock, cache, spent, searchlog = threading.Lock(), {}, [], []

    def safe_search(f, q, k):  # same query twice -> cached result
        if grep and (f, q, k) not in cache:
            t = time.time()
            ranked = h.grep_search(gpages[f], q, first_k)
            cache[f, q, k] = ranked[:k]
            spent.append(time.time() - t)
            searchlog.append({"filing": f, "query": q, "k": k, "grep": h.grep_keywords(q),
                              "rerank": [[p, s] for p, s in ranked],
                              "ms": {"grep": round(1000 * (time.time() - t), 1)}})  # fmt: skip
        if (f, q, k) not in cache:
            t = time.time()
            qvec = search.embed(q) if api else None  # an API call: outside the lock
            with lock:  # shared query embedder and BM25 indexes
                t1 = time.time()
                cands = search.first_stage(f, q, qvec)
            t2 = time.time()
            ranked = search.rerank(q, cands)  # vLLM batches concurrent calls
            cache[f, q, k] = ranked[:k]
            spent.append(time.time() - t)
            # D77: the full first-stage list, every reranker score and per-stage times
            searchlog.append({"filing": f, "query": q, "k": k, "first": cands,
                              "rerank": [[p, float(s)] for p, s in ranked],
                              "ms": {"embed": round(1000 * (t1 - t), 1),
                                     "first": round(1000 * (t2 - t1), 1),
                                     "rerank": round(1000 * (time.time() - t2), 1)}})  # fmt: skip
        return cache[f, q, k]

    def rerank_docs(q, pids, docs):  # celledit: edited pages by keyword, not as the batch size
        return search.rerank(q, pids, docs=docs)

    def first_stage(f, q):  # celledit: the reranker sees edited pages, so cache stage 1 only
        if (f, q) not in cache:
            with lock:
                cache[f, q] = search.first_stage(f, q)
        return cache[f, q]

    text = {pid: t for v in load_pages(False, root).values() for pid, t in v}
    snip = {pid: t[: h.SNIPPET].replace("\n", " ") for pid, t in gtext.items()}
    sealed = split == "sealed"
    one = h.sealed_set() if sealed else h.dev_set()
    cross = h.sealed_cross() if sealed else h.cross_set()
    mism = h.sealed_mismatched() if sealed else []  # D81, sealed only
    qs = {"single": one, "cross": cross, "all": one + cross, "mismatched": mism}  # never pooled
    qs = qs[segment][:smoke] if smoke else qs[segment]  # D64: cross = several reports each
    ids = {q["id"] for q in qs}
    out_dir.mkdir(parents=True, exist_ok=True)
    base_system, base_k, recs = h.SYSTEM, h.TOP_K, []
    anchor = "answer not_in_report=true."
    for s in range(c["k"]):  # sample-major: a stopped run still has paired variants
        for var in variants:
            h.TOP_K = 10 if var in ("top10", "split") else base_k
            h.SYSTEM = base_system
            if var == "abstain":
                h.SYSTEM = base_system.replace(anchor, anchor + RULE, 1)
            if var == "split":
                h.SYSTEM = base_system.replace(SPLIT_AT, SPLIT_AT + SPLIT, 1)
            mode = "nothink" if var == "think0" else "think"
            samp = SAMPLING[mode] if sampling and model == "qwen" else {}
            url = f"http://localhost:{POLICY_PORT}/v1"
            cap = BUDGET.get(FROZEN_BUDGET if var in ("celledit", "inject") else var, {})
            if model.startswith("gemma4"):
                samp = GEMMA if sampling else {}
                cap = cap | {"chat_template_kwargs": {"enable_thinking": mode == "think"}}
            if model == "hebatron":
                samp = HEBATRON if sampling else {}
            if remote:
                samp = API[model]["sampling"] if sampling else {}
                chat = api_chat(model, c["max_tokens"], c["max_len"], cap)
            else:
                chat = h.openai_chat(url, "policy", max_tokens=c["max_tokens"], **samp, **cap)
            path, wl = out_dir / f"{var}-s{s}.jsonl", threading.Lock()
            f = path.open("w", encoding="utf-8")
            items = qs
            if var == "celledit":  # D60: base, closed book and every edit, frozen harness
                from slim.eval import cell_edit_run as ce

                items = [j for j in ce.jobs(h.dev_set()) if not smoke or j["id"] in ids]
            if var == "inject":  # planted-correction pilot (slim.eval.inject), dev only
                from slim.eval import cell_edit_run as ce
                from slim.eval import inject

                items = [j for j in inject.jobs(h.dev_set()) if not smoke or j["id"] in ids]

            def one(q, var=var, s=s, f=f, wl=wl, chat=chat, samp=samp):
                try:
                    if var in ("celledit", "inject"):
                        r = ce.run_job(q, chat, first_stage, rerank_docs, text, search.text,
                                       snip)  # fmt: skip
                        q = q["q"]
                    else:
                        r = h.run_question(q, chat, safe_search, text, snip)
                except Exception as e:
                    why = type(e).__name__ if split == "sealed" else repr(e)[:200]  # no text
                    print(var, s, q["id"], "failed", why, flush=True)
                    return None
                r |= {"gold_pages": sorted(q["gold_pages"]), "variant": var, "sample": s,
                      "sampling": samp, "search_setup": search_setup}  # fmt: skip
                with wl:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    dog.kick()  # re-armed per record
                return r

            t0 = time.time()
            dog.kick()
            with ThreadPoolExecutor(c["workers"]) as ex:
                got = [r for r in ex.map(one, items) if r]
            f.close()
            with (out_dir / f"{var}-s{s}-searches.jsonl").open("w", encoding="utf-8") as g:
                for row in searchlog:  # searches first made in this variant and sample
                    g.write(json.dumps(row, ensure_ascii=False) + "\n")
            searchlog.clear()
            commit()
            recs += got
            ok = sum(r["grade"]["correct"] for r in got)
            avg = sum(spent) / max(len(spent), 1)
            print(f"{var} s{s}: {ok}/{len(got)} correct, {time.time() - t0:.0f}s, "
                  f"search {avg:.1f}s avg", flush=True)  # fmt: skip
            if remote:
                use = API_USE | {"model": API[model], "cap_usd": API_CAP}
                (out_dir / f"{var}-s{s}-api.json").write_text(json.dumps(use, indent=1))
                print("api:", json.dumps(use), flush=True)
    dog.stop()
    _stop_servers()
    return recs


def main() -> None:
    """Pod entrypoint: python -m slim.eval.harness_job ADAPTER_DIR OUT_JSONL VARIANTS [opts]."""
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("adapter_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("variants")
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--model", default="qwen")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--segment", default="single")
    p.add_argument("--sampling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--search", default="r3", choices=SEARCHES)
    p.add_argument("--split", default="dev", choices=("dev", "sealed"))
    a = p.parse_args()
    recs = job(a.adapter_dir, a.out.with_suffix(""), a.variants.split(","), a.smoke, a.model,
               a.k, a.segment, sampling=a.sampling, search_setup=a.search,
               split=a.split)  # fmt: skip
    with a.out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records to {a.out}; config {json.dumps(CFG | {'k': a.k})}")


if __name__ == "__main__":
    main()
