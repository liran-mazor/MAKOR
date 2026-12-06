"""Paper 3 secondary result (D89): who writes the search training data.

Each local writer gets exactly Haiku's inputs: the same 286 twelve-page batches and writer prompt
(`rerank_train_data`, rounds 1 and 2), the same code checks, a round trip by the same writer
with the same checker prompt, and the same per-page context-line prompt (`context_lines`, the
2024 training reports). Generation runs on a GPU pod (`runs/runpod/writer_gen.sh`).

    uv run python -m slim.data.writer_study prepare   # -> GEN/inputs (prompt files)
    uv run python -m slim.data.writer_study collect WRITER  # -> GEN/WRITER/*.jsonl
    uv run python -m slim.data.writer_study topup WRITER    # -> GEN/inputs/WRITER_topup/r3, r4

Top-up (D89 training-set size, the 27B only): rounds 3 and 4 use only the training reports' table
pages that no kept question of WRITER cites yet, 9 per batch next to 3 rotating anchor pages;
round 4 is the same pages in a new shuffle, used only if round 3 falls short of the target.
"""

import csv
import json
import re
import sys

from slim.data import context_lines as cl
from slim.data import rerank_train_data as rt

GEN = rt.PROC / "writer_study"


def prepare() -> None:
    d = GEN / "inputs"
    rt.write(str(d / "r1"), "1")
    rt.write(str(d / "r2"), "2")
    cl.use_train()
    n = g = 0
    with (d / "ctx.jsonl").open("w", encoding="utf-8") as f:
        for r in csv.DictReader(cl.LABELS.open(encoding="utf-8")):
            row = {"page_id": r["page_id"]}
            if cl.garbled(r):  # unreadable text layer: label line, no model (as for Haiku)
                row["context"], g = cl.label_line(r), g + 1
            else:
                row["system"], row["user"], n = cl.SYSTEM, cl.page_prompt(r), n + 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"ctx prompts: {n} pages, {g} garbled pages get label lines")


_ABBR_QUOTE = re.compile(r'(?<=[֐-׿])"(?=[֐-׿])')


def repair(writer: str) -> None:
    """Post-hoc fix (D89): a writer line that is bad JSON only because a Hebrew abbreviation
    (סה"כ, ש"ח) carries a bare quote gets the quote escaped. The fixed objects move to
    rNfix/w-BATCH.fix.jsonl, a directory of their own, because `rt._written` numbers ids
    across a whole directory and the kept questions' ids must not shift; `rt.check` then
    writes rNfix/c-BATCH.fix.md for the writer's own round trip (`writer_gen.py --fix`).
    Originals stay in *.jsonl.orig."""
    dec, n_fix, n_bad = json.JSONDecoder(), 0, 0
    for f in sorted((GEN / writer).glob("r[12]/w-*.jsonl")):
        keep, fixed = [], []
        for line in f.read_text("utf-8").splitlines():
            try:
                json.loads(line)
                keep.append(line)
                continue
            except json.JSONDecodeError:
                n_bad += line.strip() != ""
            s, i, got = _ABBR_QUOTE.sub(r'\\"', line), 0, []
            while (i := s.find("{", i)) >= 0:  # a raw line can hold several objects
                try:
                    obj, i = dec.raw_decode(s, i)
                    got.append(json.dumps(obj, ensure_ascii=False))
                except json.JSONDecodeError:
                    got = []
                    break
            fixed += got
            if not got:
                keep.append(line)
        if fixed:
            f.with_suffix(".jsonl.orig").write_text(f.read_text("utf-8"), "utf-8")
            f.write_text("\n".join(keep), "utf-8")
            fx = f.parent.with_name(f.parent.name + "fix")
            fx.mkdir(exist_ok=True)
            (fx / f"{f.stem}.fix.jsonl").write_text("\n".join(fixed), "utf-8")
            n_fix += len(fixed)
    print(f"{n_bad} bad JSON lines; {n_fix} questions recovered into rNfix/")
    for r in ("r1", "r2", "r1fix", "r2fix"):
        rt.check(str(GEN / writer / r))


def topup(writer: str) -> None:
    import random

    cited = {p for x in (GEN / writer / "questions.jsonl").open(encoding="utf-8")
             for p in json.loads(x)["positives"]}  # fmt: skip
    anchors: dict[str, list[str]] = {}
    free: dict[str, list[str]] = {}
    for r in csv.DictReader(rt.LABELS.open(encoding="utf-8")):
        f = r["file"].removesuffix(".pdf")
        if r["kind"] != "table" or f.split("_")[0] in rt.HELD_OUT:
            continue
        if rt.ANCHOR.search(r["heading"]):
            anchors.setdefault(f, []).append(r["page_id"])
        elif r["page_id"] not in cited:
            free.setdefault(f, []).append(r["page_id"])
    key, text = {p for a in anchors.values() for p in a}, rt.page_text()
    n_other = rt.PER_BATCH - rt.ANCHORS_PER_BATCH
    for rnd, seed in (("r3", 3), ("r4", 4)):
        d = GEN / "inputs" / f"{writer}_topup" / rnd
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(free):
            pool = random.Random(f"{f}-{seed}").sample(free[f], len(free[f]))
            anc = random.Random(f"{f}-a{seed}").sample(anchors.get(f, []), len(anchors.get(f, [])))
            for k, i in enumerate(range(0, len(pool), n_other)):
                a = [anc[(k * rt.ANCHORS_PER_BATCH + j) % len(anc)]
                     for j in range(rt.ANCHORS_PER_BATCH)] if anc else []  # fmt: skip
                ids = sorted(set(a + pool[i : i + n_other]))
                body = rt.WRITER + "\n\n" + rt._pages_block(ids, text, key)
                (d / f"w-{f}-{rnd}-{k}.md").write_text(body, "utf-8")
                n += 1
        print(f"{rnd}: {n} batches over {sum(map(len, free.values()))} uncited table pages")


def collect(writer: str) -> None:
    d = GEN / writer
    rt.OUT = d / "questions.jsonl"
    rounds = ("r1", "r2", "r1fix", "r2fix", "r3", "r4")
    rt.collect(*(str(d / r) for r in rounds if (d / r).exists()))
    ctx = [json.loads(x) for x in (d / "ctx_out.jsonl").open(encoding="utf-8")]
    miss = [r["page_id"] for r in ctx if not r["context"].strip()]
    with (d / "context_lines.jsonl").open("w", encoding="utf-8") as f:
        for r in ctx:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"context lines: {len(ctx)} pages, {len(miss)} empty")


def sets(seed: int = 0) -> None:
    """D92 training sets, same size as Haiku's: each file holds N training-report questions plus
    all of that writer's held-out rows (left as they are; they are never trained on).
    A = Haiku (`rerank_train_v2`), B = 27B, C = 27B with GEPA v1 instructions. B is taken in
    round order (rounds 1-2 shuffled, then round 3, then round 4) so its curve sizes are nested
    prefixes: 560 < 1,100 < 2,000 < 2,234 < 4,000."""
    import random

    out = GEN / "sets"
    out.mkdir(parents=True, exist_ok=True)
    load = lambda f: [json.loads(x) for x in f.open(encoding="utf-8")]  # noqa: E731
    a = load(rt.PROC / "rerank_train_v2.jsonl")
    n = sum(not r["held_out"] for r in a)
    b_parts = [load(GEN / "qwen35_27b" / f"questions_{k}.jsonl") for k in ("r12", "r3", "r4")]
    b_held = [r for r in b_parts[0] if r["held_out"]]
    b = []
    for part in b_parts:
        part = [r for r in part if not r["held_out"]]
        random.Random(seed).shuffle(part)
        b += part
    c_all = load(GEN / "qwen35_27b_gepa" / "questions.jsonl")
    c = [r for r in c_all if not r["held_out"]]
    random.Random(seed).shuffle(c)
    files = {"A": [r for r in a if not r["held_out"]], "B": b[:n], "C": c[:n]}
    held = {"A": [r for r in a if r["held_out"]], "B": b_held,
            "C": [r for r in c_all if r["held_out"]]}  # fmt: skip
    for k in (560, 1100, 2000, 4000):
        files[f"B_{k}"] = b[:k]
    for name, rows in files.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows + held[name[0]]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        two = sum(r["two_page"] for r in rows)
        print(f"{name}: {len(rows)} train ({two} two-page, {len({r['filing'] for r in rows})} "
              f"filings), {len(held[name[0]])} held-out rows")  # fmt: skip


if __name__ == "__main__":
    cmds = {"prepare": prepare, "repair": repair, "collect": collect, "topup": topup}
    cmds["sets"] = sets
    cmds[sys.argv[1]](*sys.argv[2:])
