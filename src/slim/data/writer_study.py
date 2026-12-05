"""Paper 3 secondary result (D89): who writes the search training data.

Each local writer gets exactly Haiku's inputs: the same 286 twelve-page batches and writer prompt
(`rerank_train_data`, rounds 1 and 2), the same code checks, a round trip by the same writer
with the same checker prompt, and the same per-page context-line prompt (`context_lines`, the
2024 training reports). Generation runs on a GPU pod (`runs/runpod/writer_gen.sh`).

    uv run python -m slim.data.writer_study prepare   # -> GEN/inputs (prompt files)
    uv run python -m slim.data.writer_study collect WRITER  # -> GEN/WRITER/*.jsonl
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


def collect(writer: str) -> None:
    d = GEN / writer
    rt.OUT = d / "questions.jsonl"
    rt.collect(*(str(d / r) for r in ("r1", "r2", "r1fix", "r2fix") if (d / r).exists()))
    ctx = [json.loads(x) for x in (d / "ctx_out.jsonl").open(encoding="utf-8")]
    miss = [r["page_id"] for r in ctx if not r["context"].strip()]
    with (d / "context_lines.jsonl").open("w", encoding="utf-8") as f:
        for r in ctx:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"context lines: {len(ctx)} pages, {len(miss)} empty")


if __name__ == "__main__":
    {"prepare": prepare, "repair": repair, "collect": collect}[sys.argv[1]](*sys.argv[2:])
