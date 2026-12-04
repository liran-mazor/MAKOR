"""MAKOR-Search loader and scorer. Standalone: standard library only, no `slim` imports, so it
ships inside the released dataset folder as is.

    python makor_search.py score SPLIT_DIR RUN_FILE [--extended]

SPLIT_DIR is one split folder of the release (train, held-out, dev, sealed). RUN_FILE is a TREC
run (`qid Q0 page_id rank score tag`); pages are ordered by score (high first), ties by rank.

Metric rules (fixed before the sealed look, D77):
- A question has one gold slot per cited page; a slot with alternatives ("7|29") is met by
  either page. r@k = met slots in the top k over all slots of the split (micro average).
- all@10: share of questions with every slot met in the top 10.
- nDCG@10: binary gain 1 at the first page that meets a not-yet-met slot; ideal = all slots on
  top. MRR@10: 1 / rank of the first page meeting any slot, 0 if none in the top 10. Both are
  means over questions.
- value@10 (needs corpus.jsonl): a needed value counts as found if a top-10 page prints that
  number (commas, spaces, brackets, %, the shekel sign and a leading minus ignored); share of
  all values of the split.
--extended (held-out and dev only) also counts the judged-valid other pages of each slot.
"""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

KS = (10, 20)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]


def load_questions(split_dir: str | Path) -> list[dict]:
    return _jl(Path(split_dir) / "questions.jsonl")


def load_corpus(split_dir: str | Path) -> dict[str, dict]:
    return {r["page_id"]: r for r in _jl(Path(split_dir) / "corpus.jsonl")}


def corpus_dir(split_dir: str | Path, qs: list[dict]) -> Path:
    """The folder holding a split's corpus.jsonl: the split itself, or for a question set that
    searches another split's pages (analyst questions), the sibling named by `corpus_split`."""
    d = Path(split_dir)
    if (d / "corpus.jsonl").exists() or not qs or "corpus_split" not in qs[0]:
        return d
    return d.parent.parent / qs[0]["corpus_split"]


def load_split(root: str | Path, split: str) -> dict:
    """{"questions", "corpus" (page_id -> row), "qrels", "qrels_extended" (or None)} of one split
    folder of a downloaded release, e.g. load_split(root, "dev")."""
    d = Path(root) / split
    qs = load_questions(d)
    ext = d / "qrels_extended.txt"
    return {
        "questions": qs,
        "corpus": load_corpus(corpus_dir(d, qs)),
        "qrels": load_qrels(d / "qrels.txt"),
        "qrels_extended": load_qrels(ext) if ext.exists() else None,
    }


def download(repo_id: str, revision: str | None = None, local_dir: str | None = None,
             allow_patterns: list[str] | None = None) -> str:  # fmt: skip
    """Download the release from the Hugging Face Hub (needs `huggingface_hub`); returns the
    local folder. Pass allow_patterns, e.g. ["dev/*.jsonl", "dev/*.txt"], to skip the PDFs."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision,
                             local_dir=local_dir, allow_patterns=allow_patterns)  # fmt: skip


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for line in Path(path).read_text("utf-8").splitlines():
        if line.strip():
            qid, _, pid, rel = line.split()
            out[qid][pid] = int(rel)
    return dict(out)


def read_run(path: str | Path) -> dict[str, list[str]]:
    """TREC run -> {qid: [page_id, ...]} ordered by score (high first), ties by rank."""
    rows = defaultdict(list)
    for line in Path(path).read_text("utf-8").splitlines():
        if line.strip():
            qid, _, pid, rank, score = line.split()[:5]
            rows[qid].append((-float(score), int(rank), pid))
    return {q: [p for *_, p in sorted(v)] for q, v in rows.items()}


def write_run(path: str | Path, ranked: dict[str, list[str]], tag: str = "run") -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for qid, pages in ranked.items():
            for i, p in enumerate(pages):
                f.write(f"{qid} Q0 {p} {i + 1} {len(pages) - i} {tag}\n")


def norm(v) -> str:
    v = re.sub(r"[\s,()%₪]", "", str(v)).lstrip("-−")
    return v.rstrip("0").rstrip(".") if "." in v else v


def page_numbers(text: str) -> set[str]:
    return {norm(m) for m in _NUM.findall(text)}


def per_question(ranked: list[str], slots: list[list[str]], values=(), nums=None) -> dict:
    """Numerators for one question: r@k (met slots), all@10, ndcg@10, mrr@10, value@10."""
    slots = [set(s) for s in slots]
    met = [next((i for i, p in enumerate(ranked) if p in s), None) for s in slots]
    m = {f"r@{k}": sum(r is not None and r < k for r in met) for k in KS}
    m["n_slots"] = len(slots)
    m["all@10"] = float(all(r is not None and r < 10 for r in met))
    dcg, hit = 0.0, set()
    for i, p in enumerate(ranked[:10]):
        new = [j for j, s in enumerate(slots) if p in s and j not in hit]
        if new:
            hit.add(new[0])
            dcg += 1 / math.log2(i + 2)
    m["ndcg@10"] = dcg / sum(1 / math.log2(i + 2) for i in range(len(slots)))
    first = min((r for r in met if r is not None), default=None)
    m["mrr@10"] = 1 / (first + 1) if first is not None and first < 10 else 0.0
    if nums is not None:
        top = set().union(*(nums.get(p, set()) for p in ranked[:10])) if ranked else set()
        vals = [norm(v) for v in values if norm(v)]
        m["value@10"], m["n_values"] = sum(v in top for v in vals), len(vals)
    return m


def score(qs: list[dict], run: dict[str, list[str]], corpus: dict | None = None,
          extended: bool = False) -> dict[str, float]:  # fmt: skip
    """Split-level metrics; a question missing from the run counts as an empty ranking."""
    nums = {p: page_numbers(r["text"]) for p, r in corpus.items()} if corpus else None
    key = "gold_extended" if extended else "gold"
    rows = [per_question(run.get(q["id"], []), q[key], q.get("values", ()), nums) for q in qs]
    tot = {k: sum(r[k] for r in rows) for k in rows[0]}
    out = {f"r@{k}": tot[f"r@{k}"] / tot["n_slots"] for k in KS}
    out |= {k: tot[k] / len(rows) for k in ("all@10", "ndcg@10", "mrr@10")}
    if nums is not None and tot["n_values"]:  # question sets without values have no value@10
        out["value@10"] = tot["value@10"] / tot["n_values"]
    out["questions"] = len(rows)
    return out


def main(argv: list[str]) -> None:
    if len(argv) < 3 or argv[0] != "score":
        sys.exit(__doc__)
    d = Path(argv[1])
    qs = load_questions(d)
    res = score(qs, read_run(argv[2]), load_corpus(corpus_dir(d, qs)), "--extended" in argv)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
