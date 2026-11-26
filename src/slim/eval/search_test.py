"""Search test for `search_report` (Q10, D39): did the gold page come back?

Per-filing search (EVAL_PROTOCOL): each answerable dev question is searched, as written, only
over the pages of its own filing. A page's searchable text is its Docling parse (images
stripped) plus its vision text (D47), its section heading and, in the "+ctx" variant, its
context line (D39). Dev only; the test set is never searched here.

Reported per method and variant, over every gold page of every answerable question:
hit@1, hit@5, hit@10 (gold page in the top k), and the share of questions whose gold pages
all come back in the top 10.

    uv run python -m slim.eval.search_test                      # first-stage methods
    uv run python -m slim.eval.search_test cands hybrid+ctx DIR # top-50 for the reranker run
    uv run python -m slim.eval.search_test chunks hybrid+ctx DIR  # same, split into chunks
    uv run python -m slim.eval.search_test rerank hybrid+ctx    # score runs/kaggle/rerank output
"""

import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import bm25s
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
DEV = ROOT / "data" / "dev_questions.csv"
KS = (1, 5, 10)

_IMG = re.compile(r"!\[Image\]\(data:image/[a-z]+;base64,[A-Za-z0-9+/=]+\)")
_NIQQUD = re.compile("[֑-ׇ]")
_TOK = re.compile(r"\w+")


_PREFIX = set("והבלמשכ")  # one-letter Hebrew prefixes (and, the, in, to, from, that, as)
_HEB = re.compile("[א-ת]")


def tokens(text: str) -> list[str]:
    """Word tokens, plus each Hebrew word with up to two prefix letters stripped.

    Light prefix stripping, no dictionary: on dev it lifts BM25 hit@10 from 0.44 to 0.59.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _NIQQUD.sub("", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,234 -> 1234
    out = []
    for w in _TOK.findall(text):
        out.append(w)
        if len(w) >= 4 and w[0] in _PREFIX and _HEB.match(w):
            out.append(w[1:])
            if len(w) >= 5 and w[1] in _PREFIX:
                out.append(w[2:])
    return out


def load_pages(with_context: bool, root: Path = PROC) -> dict[str, list[tuple[str, str]]]:
    """filing stem -> [(page_id, searchable text)]; root = PROC / "test" for the sealed reports"""
    ctx = {}
    if with_context:
        for line in (root / "context_lines.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            ctx[r["page_id"]] = r["context"]
    out = defaultdict(list)
    for r in csv.DictReader((root / "page_labels.csv").open(encoding="utf-8")):
        pid = r["page_id"]
        parts = [r["heading"], _IMG.sub(" ", (root / "pages" / f"{pid}.md").read_text("utf-8"))]
        vision = root / "vision" / "md" / f"{pid}.md"
        if vision.exists():
            parts.append(vision.read_text(encoding="utf-8"))
        if with_context:
            parts.insert(0, ctx[pid])  # KeyError = context line missing: fail loudly
        out[r["file"].removesuffix(".pdf")].append((pid, "\n".join(parts)))
    return out


def dev_questions() -> list[dict]:
    rows = list(csv.DictReader(DEV.open(encoding="utf-8-sig")))
    qs = []
    for r in rows:
        if r["type"] == "unanswerable":
            continue
        stem = r["file"].removesuffix(".pdf")
        gold = {f"{stem}_p{int(r[c])}" for c in ("page_1", "page_2") if r[c].strip()}
        qs.append({"id": r["id"], "filing": stem, "question": r["question"], "gold": gold})
    return qs


def bm25_rank(pages: dict, qs: list[dict], k: int) -> dict[str, list[str]]:
    ranked = {}
    for stem in {q["filing"] for q in qs}:
        ids = [pid for pid, _ in pages[stem]]
        retr = bm25s.BM25()
        retr.index([tokens(t) for _, t in pages[stem]], show_progress=False)
        for q in (q for q in qs if q["filing"] == stem):
            res, _ = retr.retrieve([tokens(q["question"])], k=min(k, len(ids)), show_progress=False)
            ranked[q["id"]] = [ids[i] for i in np.asarray(res)[0]]
    return ranked


def dense_rank(variant: str, qs: list[dict], k: int) -> dict[str, list[str]] | None:
    """BGE-M3 dense vectors from the Kaggle run (runs/kaggle/bgem3), cosine per filing."""
    d = PROC / "search_test" / "bgem3"
    if not (d / "ids.json").exists():
        return None
    ids = json.loads((d / "ids.json").read_text())
    P = np.load(d / f"{variant}.npy").astype(np.float32)
    Q = np.load(d / "q.npy").astype(np.float32)
    row = {pid: i for i, pid in enumerate(ids)}
    ranked = {}
    for qi, q in enumerate(qs):
        cand = [i for pid, i in row.items() if pid.rsplit("_p", 1)[0] == q["filing"]]
        sims = P[cand] @ Q[qi]
        ranked[q["id"]] = [ids[cand[j]] for j in np.argsort(-sims)[:k]]
    return ranked


def rrf(*rankings: dict[str, list[str]], k: int, c: int = 60) -> dict[str, list[str]]:
    """Reciprocal rank fusion: score(page) = sum over lists of 1 / (c + rank)."""
    out = {}
    for qid in rankings[0]:
        s = defaultdict(float)
        for r in rankings:
            for rank, pid in enumerate(r[qid]):
                s[pid] += 1 / (c + rank + 1)
        out[qid] = sorted(s, key=s.get, reverse=True)[:k]
    return out


def score(ranked: dict[str, list[str]], qs: list[dict]) -> dict:
    hits = {k: 0 for k in KS}
    n_gold = all10 = 0
    for q in qs:
        top = ranked[q["id"]]
        for g in q["gold"]:
            n_gold += 1
            for k in KS:
                hits[k] += g in top[:k]
        all10 += q["gold"] <= set(top[:10])
    out = {f"hit@{k}": round(hits[k] / n_gold, 3) for k in KS}
    out |= {"all_gold@10": round(all10 / len(qs), 3), "gold_pages": n_gold, "questions": len(qs)}
    return out


def bootstrap(a: dict, b: dict, qs: list[dict], k: int, n: int = 10000) -> tuple:
    """Paired bootstrap over questions: hit@k(b) - hit@k(a), with a 95% interval."""
    rng = np.random.default_rng(0)
    ha = np.array([sum(g in a[q["id"]][:k] for g in q["gold"]) for q in qs])
    hb = np.array([sum(g in b[q["id"]][:k] for g in q["gold"]) for q in qs])
    ng = np.array([len(q["gold"]) for q in qs])
    idx = rng.integers(0, len(qs), (n, len(qs)))
    d = (hb[idx].sum(1) - ha[idx].sum(1)) / ng[idx].sum(1)
    ci = tuple(np.round(np.percentile(d, [2.5, 97.5]), 3))
    return round((hb.sum() - ha.sum()) / ng.sum(), 3), ci


def export_cands(first: str, out_dir: str, n: int = 50) -> None:
    """Top-n pages of a first-stage run, with their text, for the reranker kernel."""
    ranked = json.loads((PROC / "search_test" / f"{first}.json").read_text("utf-8"))
    text = {pid: t for v in load_pages(first.endswith("+ctx")).values() for pid, t in v}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cands.jsonl").open("w", encoding="utf-8") as f:
        for q in dev_questions():
            cands = [[pid, text[pid]] for pid in ranked[q["id"]][:n]]
            row = {"qid": q["id"], "question": q["question"], "cands": cands}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out / 'cands.jsonl'}: top {n} of {first}")


def chunks(body: str, size: int = 1800) -> list[str]:
    """Split on blank lines and pack paragraphs up to `size` chars; a paragraph (a table) is
    never split, so a long table stays one chunk."""
    out, cur = [], ""
    for para in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if not para:
            continue
        if cur and len(cur) + len(para) + 2 > size:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    return out + [cur] * bool(cur)


def export_chunks(first: str, out_dir: str, n: int = 50) -> None:
    """Like export_cands, but each top-n page becomes chunks headed by its context line and
    section heading; the reranker scores chunks and a page takes its best chunk's score."""
    ranked = json.loads((PROC / "search_test" / f"{first}.json").read_text("utf-8"))
    ctx = {}
    for line in (PROC / "context_lines.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        ctx[r["page_id"]] = r["context"]
    labels = {
        r["page_id"]: r for r in csv.DictReader((PROC / "page_labels.csv").open(encoding="utf-8"))
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_chunks = 0
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for q in dev_questions():
            cands = []
            for pid in ranked[q["id"]][:n]:
                body = _IMG.sub(" ", (PROC / "pages" / f"{pid}.md").read_text("utf-8"))
                vision = PROC / "vision" / "md" / f"{pid}.md"
                if vision.exists():
                    body += "\n\n" + vision.read_text(encoding="utf-8")
                head = f"{ctx[pid]}\n{labels[pid]['heading']}"
                cands += [[pid, f"{head}\n\n{c}"] for c in chunks(body) or [""]]
            n_chunks += len(cands)
            row = {"qid": q["id"], "question": q["question"], "cands": cands}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out / 'chunks.jsonl'}: {n_chunks} chunks from top {n} of {first}")


def score_rerank(first: str) -> None:
    qs = dev_questions()
    base = json.loads((PROC / "search_test" / f"{first}.json").read_text("utf-8"))
    print(first, score(base, qs))
    for f in sorted((PROC / "search_test" / "rerank").glob("*.json")):
        # sorted by score, so a page's first appearance is its best chunk
        ranked = {
            qid: list(dict.fromkeys(pid for pid, _ in v))
            for qid, v in json.loads(f.read_text()).items()
        }
        print(f.stem, score(ranked, qs))
        for k in KS:
            print(f"  hit@{k} vs {first}: {bootstrap(base, ranked, qs, k)}")


def main() -> None:
    qs = dev_questions()
    variants = [False] + [True] * (PROC / "context_lines.jsonl").exists()
    results = {}
    for with_ctx in variants:
        try:
            pages = load_pages(with_ctx)
        except KeyError as e:
            print(f"skip +ctx: no context line for {e} yet")
            continue
        sfx = "+ctx" if with_ctx else ""
        runs = {"bm25" + sfx: bm25_rank(pages, qs, 100)}
        dense = dense_rank("pages_ctx" if with_ctx else "pages", qs, 100)
        if dense:
            runs["bgem3" + sfx] = dense
            runs["hybrid" + sfx] = rrf(runs["bm25" + sfx], dense, k=100)
        for name, ranked in runs.items():
            results[name] = score(ranked, qs)
            out = PROC / "search_test" / f"{name}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(ranked, indent=1), encoding="utf-8")
            print(name, results[name])


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["main"]
    {"main": main, "cands": export_cands, "chunks": export_chunks, "rerank": score_rerank}[cmd[0]](
        *cmd[1:]
    )
