"""Frozen request trace for paper 3's serving-cost benchmark (D89 claim 2, oneengine_design.md s3).

Source: one Qwen3.5-4B dev harness run (reranker stack r3), dev questions only. Per trajectory
the ordered chain of model calls:
- `turn`: one agent generation. Prompt = token ids of messages[:i] rendered with the Qwen3.5-4B
  chat template + `slim.eval.harness.TOOLS` (stored as the shared prefix with the previous turn
  plus the new suffix). Output length = the turn's visible assistant tokens + an even share of
  the record's thinking tokens (tokens_out - all visible tokens): thinking text is not stored per
  turn, so this split is an approximation, written into the trace's meta.
- `search`: 1 text query embed + 1 page-image query embed (both of the query text) + a rerank
  of K=20 candidate pages. Candidates are not logged in the source run: the 5 pages the record
  saw for that search, then seeded pages of the same report up to K. A repeated identical query
  in one trajectory was served from the harness cache and costs no model call (dropped).
`read_page`, `python` and `answer` cost no model call.

Dev questions split into disjoint tuning (T) and measurement (M) halves by a fixed rule:
sorted by sha256("makor-serving|" + id), the first ceil(n/2) are T. All samples of a question
stay in one half. Writes gzipped JSON + its sha256.

    uv run --extra search python -m slim.serve.trace build [OUT]
"""

import copy
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
SOURCE = PROC / "harness" / "r2-20261126-0905-9adb8db-qwen-all-samp-b512-r3-06b-s0.jsonl"
OUT = PROC / "serving" / "trace_r3_dev.json.gz"
MODEL, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
K = 20  # pages the r3 stack's reranker reads (harness_job SEARCHES["r3"])
TOP_K = 5  # pages shown to the model per search (harness.TOP_K)
SEED = 0
SPLIT_SALT = "makor-serving|"
APPROX = (
    "per-turn output length = visible assistant tokens of the turn (rendered) + an even "
    "share of the record's thinking tokens (tokens_out - sum of visible); thinking text is "
    "not stored per turn"
)


# ---------------------------------------------------------------- pure helpers (CPU-tested)


def split_halves(qids: list[str], salt: str = SPLIT_SALT) -> tuple[list[str], list[str]]:
    """(T, M): question ids sorted by sha256(salt + id), the first ceil(n/2) are T."""
    order = sorted(set(qids), key=lambda q: hashlib.sha256((salt + q).encode()).hexdigest())
    n = math.ceil(len(order) / 2)
    return order[:n], order[n:]


def parse_args(msgs: list[dict]) -> list[dict]:
    """Copy of the messages with tool-call arguments as dicts (the chat template needs a
    mapping; vLLM's chat path parses them the same way)."""
    out = copy.deepcopy(msgs)
    for m in out:
        for c in m.get("tool_calls") or []:
            a = c["function"].get("arguments")
            if isinstance(a, str):
                try:
                    c["function"]["arguments"] = json.loads(a or "{}")
                except json.JSONDecodeError:
                    c["function"]["arguments"] = {}
    return out


def assistant_idx(msgs: list[dict]) -> list[int]:
    return [i for i, m in enumerate(msgs) if m["role"] == "assistant"]


def search_calls(tool_calls: list[dict], empty: bool = False) -> list[dict]:
    """The record's searches that reached the search backend, in order: {turn, query}.
    Calls with bad JSON never searched; an empty query is refused since D75 (`empty=False`),
    but older runs searched it (`empty=True`)."""
    out = []
    for c in tool_calls:
        if c["name"] != "search" or c["args"] is None:
            continue
        q = str(c["args"].get("query", ""))
        if q.strip() or empty:
            out.append({"turn": c["turn"], "query": q})
    return out


def backend_searches(rec: dict, per: int = TOP_K) -> list[dict]:
    """search_calls under the rule that matches the record's seen_pages count (5 per search):
    without empty queries first, then with them; raises if neither matches."""
    for empty in (False, True):
        s = search_calls(rec["tool_calls"], empty)
        if len(rec["seen_pages"]) == per * len(s):
            return s
    raise ValueError(f"record {rec['id']}: {len(rec['seen_pages'])} seen pages fit no search count")


def seen_per_search(seen: list[int], n: int, per: int = TOP_K) -> list[list[int]]:
    """The flat seen_pages list cut into n consecutive slices of `per` pages (one per search,
    cached repeats included). Raises if the lengths disagree."""
    if len(seen) != n * per:
        raise ValueError(f"seen_pages has {len(seen)} pages, expected {n} x {per}")
    return [seen[i * per : (i + 1) * per] for i in range(n)]


def fill_candidates(
    seen: list[str], report_pages: list[str], k: int, key: str, seed: int = SEED
) -> list[str]:
    """The search's seen pages (order kept, duplicates dropped), then pages of the same report
    drawn by a fixed seed (random.Random(f"{seed}|{key}")) up to k."""
    cands = list(dict.fromkeys(seen))
    rest = sorted(set(report_pages) - set(cands))
    random.Random(f"{seed}|{key}").shuffle(rest)
    return (cands + rest)[: max(k, len(cands))]


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def share_thinking(visible: list[int], tokens_out: int) -> tuple[list[int], int]:
    """Per-turn output lengths: visible + an even share of (tokens_out - sum(visible)), the
    remainder spread over the first turns. Returns (lengths, thinking total; < 0 = the visible
    count already exceeds tokens_out, then no thinking is added and each turn is >= 1)."""
    think = tokens_out - sum(visible)
    if think <= 0 or not visible:
        return [max(1, v) for v in visible], think
    base, rem = divmod(think, len(visible))
    return [v + base + (1 if i < rem else 0) for i, v in enumerate(visible)], think


def turn_tokens(msgs: list[dict], render) -> list[dict]:
    """Per assistant message i: prompt ids (render(msgs[:i], gen=True)) and the visible output
    count (render(msgs[:i+1], gen=False) minus the prompt). `render(msgs, gen) -> list[int]`."""
    out = []
    for i in assistant_idx(msgs):
        p = render(msgs[:i], True)
        full = render(msgs[: i + 1], False)
        out.append({"prompt": p, "visible": max(0, len(full) - len(p))})
    return out


def build_trajectory(
    rec: dict, turns: list[dict], report_pages: list[str], k: int = K, seed: int = SEED
) -> tuple[list[dict], dict]:
    """Steps of one record (turn, then that turn's searches, then the next turn) and stats.
    `turns` = turn_tokens(...) output for the record's messages."""
    rid = f"{rec['id']}-s{rec.get('sample', 0)}"
    filing = report_pages[0].rsplit("_p", 1)[0] if report_pages else ""
    searches = backend_searches(rec)
    seen = seen_per_search(rec["seen_pages"], len(searches))
    n_out, think = share_thinking([t["visible"] for t in turns], rec["tokens_out"])
    steps, prev, done, dup, n_prompt = [], [], set(), 0, 0
    for ti, t in enumerate(turns, start=1):
        pre = common_prefix(prev, t["prompt"])
        steps.append(
            {
                "k": "turn",
                "prefix": pre,
                "ids": t["prompt"][pre:],
                "n_prompt": len(t["prompt"]),
                "n_out": n_out[ti - 1],
            }
        )
        n_prompt += len(t["prompt"])
        prev = t["prompt"]
        for j, s in enumerate(searches):
            if s["turn"] != ti:
                continue
            if s["query"] in done:  # harness cache: no model call
                dup += 1
                continue
            done.add(s["query"])
            pids = [f"{filing}_p{n}" for n in seen[j]]
            steps.append(
                {
                    "k": "search",
                    "query": s["query"],
                    "cands": fill_candidates(pids, report_pages, k, f"{rid}|{j}", seed),
                }
            )
    stats = {
        "turns": len(turns),
        "searches": sum(s["k"] == "search" for s in steps),
        "dup_searches": dup,
        "prompt_tokens": n_prompt,
        "tokens_in": rec["tokens_in"],
        "out_tokens": sum(n_out),
        "tokens_out": rec["tokens_out"],
        "visible_tokens": sum(t["visible"] for t in turns),
        "thinking_tokens": think,
    }
    return steps, stats


def turn_prompts(steps: list[dict]) -> list[list[int]]:
    """Rebuild each turn's full prompt ids from the prefix/suffix encoding."""
    out, prev = [], []
    for s in steps:
        if s["k"] == "turn":
            prev = prev[: s["prefix"]] + s["ids"]
            out.append(prev)
    return out


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- build (CPU, local)


def build(out: Path = OUT) -> dict:
    from transformers import AutoTokenizer

    from slim.eval.harness import TOOLS
    from slim.eval.search_test import dev_questions, load_pages

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def render(msgs, gen):
        s = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=gen)
        return tok(s, add_special_tokens=False)["input_ids"]

    dev = {q["id"]: q for q in dev_questions()}
    recs = [json.loads(x) for x in SOURCE.open(encoding="utf-8")]
    recs = [r for r in recs if r["id"] in dev]
    pages = load_pages(True)  # the page text the r3 stack's reranker read (Search.text)
    T, M = split_halves(list({r["id"] for r in recs}))
    half = {q: "T" for q in T} | {q: "M" for q in M}
    trajs, texts = [], {}
    for r in recs:
        f = dev[r["id"]]["filing"]
        report = sorted((p for p, _ in pages[f]), key=lambda p: int(p.rsplit("_p", 1)[1]))
        steps, st = build_trajectory(r, turn_tokens(parse_args(r["messages"]), render), report)
        for s in steps:
            if s["k"] == "search":
                for p in s["cands"]:
                    texts[p] = None
        trajs.append(
            {
                "rid": f"{r['id']}-s{r['sample']}",
                "qid": r["id"],
                "sample": r["sample"],
                "filing": f,
                "half": half[r["id"]],
                "steps": steps,
                "stats": st,
            }
        )
    alltext = {p: t for v in pages.values() for p, t in v}
    texts = {p: alltext[p] for p in sorted(texts)}
    for h in ("T", "M"):  # fixed replay order per half
        sub = [t for t in trajs if t["half"] == h]
        random.Random(f"{SEED}|order|{h}").shuffle(sub)
        for i, t in enumerate(sub):
            t["order"] = i
    trajs.sort(key=lambda t: (t["half"], t["order"]))
    tot = summarize(trajs)
    meta = {
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": sha256_file(SOURCE),
        "model": MODEL,
        "revision": REVISION,
        "tools": "slim.eval.harness.TOOLS",
        "k": K,
        "top_k": TOP_K,
        "seed": SEED,
        "split_rule": f"sorted by sha256('{SPLIT_SALT}' + id), first ceil(n/2) = T",
        "T": sorted(T),
        "M": sorted(M),
        "approximation": APPROX,
        "candidates": "the record's 5 seen pages per search + seeded pages of the same "
        "report up to K (candidates not logged in the source run)",
        "page_text": "slim.eval.search_test.load_pages(True) (context line + page text, as "
        "the r3 reranker read it); each setup cuts to its own max_page_tokens",
        "dup_searches": "a repeated identical query in one trajectory is dropped (harness "
        "cache, no model call)",
        "totals": tot,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump({"meta": meta, "pages": texts, "trajectories": trajs}, f, ensure_ascii=False)
    sha = sha256_file(out)
    out.with_suffix(".sha256").write_text(sha + "\n")
    return {"path": str(out), "sha256": sha, **tot}


def summarize(trajs: list[dict]) -> dict:
    res = {}
    for h in ("T", "M", "all"):
        sub = [t for t in trajs if h == "all" or t["half"] == h]
        st = [t["stats"] for t in sub]

        def s(k, st=st):
            return sum(x[k] for x in st)

        res[h] = {
            "questions": len({t["qid"] for t in sub}),
            "trajectories": len(sub),
            "turns": s("turns"),
            "searches": s("searches"),
            "dup_searches": s("dup_searches"),
            "rerank_pairs": sum(
                len(x["cands"]) for t in sub for x in t["steps"] if x["k"] == "search"
            ),
            "query_embeds": 2 * s("searches"),
            "prompt_tokens": s("prompt_tokens"),
            "tokens_in": s("tokens_in"),
            "prompt_gap_pct": round(
                100 * (s("prompt_tokens") - s("tokens_in")) / max(1, s("tokens_in")), 3
            ),
            "out_tokens": s("out_tokens"),
            "tokens_out": s("tokens_out"),
            "visible_tokens": s("visible_tokens"),
            "records_visible_over_tokens_out": sum(x["thinking_tokens"] < 0 for x in st),
        }
    return res


if __name__ == "__main__":
    if sys.argv[1] == "build":
        r = build(Path(sys.argv[2]) if len(sys.argv) > 2 else OUT)
        print(json.dumps(r, indent=1))
