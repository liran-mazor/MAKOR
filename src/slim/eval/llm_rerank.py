"""LLM reranker arm for the search test (Q10): Claude Haiku 5.5 reads a question and the top-N
pages of a first-stage run together and orders them, best first (listwise reranking).

Same page text as the search index (context line, heading, parse, vision). Dev only. Output
has the shape of the Kaggle reranker runs, so `search_test rerank` scores it too.

    uv run python -m slim.eval.llm_rerank api hybrid+ctx 20          # through the API
    uv run python -m slim.eval.llm_rerank export hybrid+ctx 20 DIR   # one prompt file a question
    uv run python -m slim.eval.llm_rerank collect hybrid+ctx 20 DIR  # read q<id>.json back

export/collect run the same prompt through Claude Code Haiku subagents (subscription) instead
of the API; the subagent adds its own harness prompt, so the API path is the repeatable one.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from slim.data.context_lines import load_env
from slim.eval.search_test import PROC, dev_questions, load_pages

MODEL = "claude-haiku-5-5"
SYSTEM = (
    "You rank pages of a Hebrew financial report (a TASE filing) for a question about it. "
    "Each page is numbered [1], [2], .... Order the pages by how likely each one is to print "
    "the figures needed to answer the question, best first. A page that only mentions the "
    "topic without the figures ranks below one that prints them. Output only a JSON list of "
    "all the page numbers, e.g. [3, 1, 2]."
)


def user_prompt(q: dict, cands: list[tuple[str, str]]) -> str:
    pages = "\n\n".join(f"[{i}]\n{text}" for i, (_, text) in enumerate(cands, 1))
    return f"שאלה: {q['question']}\n\n{pages}"


def parse(text: str, cands: list) -> tuple[list, int]:
    """Last JSON list in the answer -> [[page_id, -rank]]; unranked pages keep first-stage order."""
    found = re.findall(r"\[[\d,\s]*\]", text)
    order = [int(x) for x in json.loads(found[-1])] if found else []
    seen = list(dict.fromkeys(i for i in order if 1 <= i <= len(cands)))
    seen += [i for i in range(1, len(cands) + 1) if i not in seen]
    return [[cands[i - 1][0], -r] for r, i in enumerate(seen)], len(order)


def jobs(first: str, n: str) -> list[tuple[dict, list]]:
    first_run = json.loads((PROC / "search_test" / f"{first}.json").read_text("utf-8"))
    text = {pid: t for v in load_pages(first.endswith("+ctx")).values() for pid, t in v}
    return [(q, [(p, text[p]) for p in first_run[q["id"]][: int(n)]]) for q in dev_questions()]


def rank_one(client: anthropic.Anthropic, q: dict, cands: list[tuple[str, str]]) -> tuple:
    m = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": user_prompt(q, cands)}],
    )
    text = next((c.text for c in m.content if c.type == "text"), "")
    ranked, n_ranked = parse(text, cands)
    return q["id"], ranked, m.usage.input_tokens, m.usage.output_tokens, n_ranked


def api(first: str, n: str = "20") -> None:
    load_env()
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda j: rank_one(client, *j), jobs(first, n)))
    out = PROC / "search_test" / "rerank" / f"haiku-listwise-top{n}.json"
    out.write_text(json.dumps({r[0]: r[1] for r in res}), encoding="utf-8")
    tin, tout = sum(r[2] for r in res), sum(r[3] for r in res)
    short = sum(r[4] < int(n) for r in res)
    print(f"{out.name}: tokens in {tin:,} out {tout:,}, {short} answers ranked fewer than {n}")


def export(first: str, n: str, out_dir: str) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    for q, cands in jobs(first, n):
        (d / f"q{q['id']}.md").write_text(SYSTEM + "\n\n" + user_prompt(q, cands), "utf-8")
    print(f"{d}: {len(dev_questions())} prompt files")


def collect(first: str, n: str, out_dir: str) -> None:
    d, out, short = Path(out_dir), {}, 0
    for q, cands in jobs(first, n):
        ranked, n_ranked = parse((d / f"q{q['id']}.json").read_text("utf-8"), cands)
        out[q["id"]] = ranked
        short += n_ranked < int(n)
    f = PROC / "search_test" / "rerank" / f"haiku-sub-listwise-top{n}.json"
    f.write_text(json.dumps(out), encoding="utf-8")
    print(f"{f.name}: {short} answers ranked fewer than {n}")


if __name__ == "__main__":
    {"api": api, "export": export, "collect": collect}[sys.argv[1]](*sys.argv[2:])
