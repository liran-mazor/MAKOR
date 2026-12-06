"""Near-miss pages and training files for paper 3's other question sets (D89 program items 4-6,
D92): B and C, the 27B's questions.

Set A (Haiku) was mined in steps: BGE-M3 vectors (runs/kaggle/bgem3-train), hybrid top 50
(`rerank_train_data cands`), the untuned Qwen3-Reranker-4B's scores (`mine_in`,
runs/modal_jobs/mine_4b.py), hard negatives (`negs`), then the embedder's pools
(`embed_train_data pool`), a fine-tuned reranker's scores and `groups`. Every step here calls
that same function, pointed at the set's own directory, so B and C are mined by the code that
mined A. What differs is fixed in D92: the page context lines are the 27B's (an arm's lines
come from its own writer), the embedder's teacher is the arm's own rerank LoRA (A's teacher was
a reranker fine-tuned on set A), and the GPU steps run on a pod (runs/runpod/p3_mine.sh) through
the trainer's own scoring class instead of vLLM on Modal and a Kaggle kernel.

    uv run python -m slim.data.p3_sets check_a             # the steps rebuild set A's own files
    uv run python -m slim.data.p3_sets prep                # -> p3_sets/{B,C}/, p3_sets/bgem3_in/
    bash runs/runpod/p3_mine.sh embed                      # -> p3_sets/bgem3_out/ (BGE-M3 vectors)
    uv run python -m slim.data.p3_sets cands               # hybrid top 50 + the scoring input
    bash runs/runpod/p3_mine.sh score CFG data/processed/p3_sets/B/search/modal   # untuned 4B
    uv run python -m slim.data.p3_sets negs B              # hard negatives + the embedder's pools
    bash runs/runpod/p3_mine.sh score CFG data/processed/p3_sets/B/embed ADAPTER  # the teacher
    uv run python -m slim.data.p3_sets groups B            # -> p3_sets/B/embed/groups.jsonl
    uv run python -m slim.data.p3_sets train NAME...       # -> p3_sets/train/NAME/ (config `set`)
    uv run python -m slim.data.p3_sets coverage            # set B's curve: questions per table page

Distillation (D89 item 8): `distill_in CFG` packs the (question, page) pairs of an image run's
schedule for the teacher, `p3_mine.sh score CFG data/processed/p3_sets/distill ADAPTER` scores
them, `distill_out` merges the shards into the teacher.jsonl a `distill` config trains with.

A set's directory mirrors set A's layout (questions.jsonl = rerank_train_v2, search/ =
train_search, negs.jsonl = rerank_train_negs, embed/ = embed_train). The pod's scores are raw
logits, one scores_<shard>.jsonl per pod (slim.eval.p3_heldout pairs).
"""

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from slim.data import embed_train_data as et
from slim.data import rerank_train_data as rt
from slim.eval.search_test import PROC

SETS = PROC / "p3_sets"
WS = PROC / "writer_study"
CTX = WS / "qwen35_27b" / "context_lines.jsonl"  # B and C were both written by the 27B
A = {"OUT": rt.OUT, "SEARCH": rt.SEARCH, "NEGS": rt.NEGS, "DIR": et.DIR}  # set A's own paths
# Training questions, in set order, that get hard negatives / embedder groups. B: the page-image
# data curve takes A + C's pool + B up to 8,000 questions, the text curve B's first 4,000.
MINE = {"B": 2312, "C": 3454}
POOL = {"B": 4000, "C": 2234}
TRAIN = {  # training-file sets: name -> [(question set, first n training questions)]
    "B": [("B", 2234)], "C": [("C", 2234)],
    "B_560": [("B", 560)], "B_1100": [("B", 1100)], "B_2000": [("B", 2000)],
    "B_4000": [("B", 4000)],
    "ACB_4000": [("A", 2234), ("C", 1766)],
    "ACB_8000": [("A", 2234), ("C", 3454), ("B", 2312)],
}  # fmt: skip
POOL_N = "30"  # set A's pools are ranks 3-30 (embed_train/cands.jsonl; check_a proves it)


def _load(f) -> list[dict]:
    return [json.loads(x) for x in Path(f).open(encoding="utf-8")]


def _dump(f, rows: list[dict]) -> None:
    Path(f).parent.mkdir(parents=True, exist_ok=True)
    with Path(f).open("w", encoding="utf-8") as o:
        for r in rows:
            o.write(json.dumps(r, ensure_ascii=False) + "\n")


def _use(d: Path, questions: str = "questions.jsonl") -> Path:
    """Point set A's functions at directory `d` (same layout)."""
    rt.OUT = et.OUT = d / questions
    rt.SEARCH = et.SEARCH = d / "search"
    rt.NEGS = d / "negs.jsonl"
    et.DIR = d / "embed"
    return d


def questions(s: str) -> list[dict]:
    """The set's training rows in set order (`writer_study sets`), then its held-out rows."""
    if s == "B":
        return _load(WS / "sets" / "B_4000.jsonl")
    rows = _load(WS / "qwen35_27b_gepa" / "questions.jsonl")
    train = [r for r in rows if not r["held_out"]]
    random.Random(0).shuffle(train)  # as `writer_study sets`: set C is the first 2,234
    c = [r["id"] for r in _load(WS / "sets" / "C.jsonl") if not r["held_out"]]
    assert [r["id"] for r in train[: len(c)]] == c, "set C is not a prefix of the shuffled pool"
    return train + [r for r in rows if r["held_out"]]


def _first(rows: list[dict], n: int) -> list[dict]:
    """The first n training rows, and every held-out row."""
    train = [r for r in rows if not r["held_out"]]
    return train[:n] + [r for r in rows if r["held_out"]]


def prep() -> None:
    ctx = {r["page_id"]: r["context"] for r in _load(CTX)}
    a_corpus = _load(A["SEARCH"] / "kaggle" / "corpus.jsonl")
    corpus = [r | {"ctx": ctx[r["page_id"]]} for r in a_corpus]  # set A's page text, 27B's line
    both = []
    for s in ("B", "C"):
        d, rows = SETS / s, questions(s)
        _dump(d / "questions.jsonl", rows)
        _dump(d / "questions_mine.jsonl", _first(rows, MINE[s]))
        _dump(d / "search" / "kaggle" / "corpus.jsonl", corpus)
        both += [{"id": f"{s}:{r['id']}", "question": r["question"]} for r in rows]
        n = sum(not r["held_out"] for r in rows)
        print(f"{s}: {n} training questions, {len(rows) - n} held-out; negatives for the first "
              f"{MINE[s]}, embedder groups for the first {POOL[s]}")  # fmt: skip
    _dump(SETS / "bgem3_in" / "corpus.jsonl", corpus)  # the kernel's input: pages, then B + C
    _dump(SETS / "bgem3_in" / "questions.jsonl", both)
    print(f"{SETS / 'bgem3_in'}: {len(corpus)} pages, {len(both)} questions")


def cands() -> None:
    """The pod's vectors -> each set's search/bgem3, hybrid top 50, and the 4B's scoring input."""
    src = SETS / "bgem3_out"
    ids = json.loads((src / "ids.json").read_text())
    Q, P = np.load(src / "q.npy"), np.load(src / "pages_ctx.npy")
    assert len(P) == len(ids) and len(Q) == len(_load(SETS / "bgem3_in" / "questions.jsonl"))
    # the pod embeds the plain pages too, which are set A's pages.npy again: its distance from
    # the Kaggle T4 run says how far this GPU's vectors are from the ones that mined set A
    old = np.load(A["SEARCH"] / "bgem3" / "pages.npy").astype(np.float32)
    cos = (old * np.load(src / "pages.npy").astype(np.float32)).sum(1)
    print(f"plain pages vs set A's Kaggle vectors: cosine min {cos.min():.5f}, "
          f"mean {cos.mean():.5f}")  # fmt: skip
    i = 0
    for s in ("B", "C"):
        d = _use(SETS / s)
        n = len(_load(d / "questions.jsonl"))
        (d / "search" / "bgem3").mkdir(parents=True, exist_ok=True)
        np.save(d / "search" / "bgem3" / "q.npy", Q[i : i + n])
        np.save(d / "search" / "bgem3" / "pages_ctx.npy", P)
        (d / "search" / "bgem3" / "ids.json").write_text(json.dumps(ids))
        i += n
        print(f"== {s}")
        rt.cands()
        _use(d, "questions_mine.jsonl")
        rt.mine_in()


def negs(s: str) -> None:
    """The untuned 4B's logits -> P(yes) in set A's 4b-base.json format -> hard negatives; then
    the embedder's pools for the set's first POOL questions."""
    d = _use(SETS / s, "questions_mine.jsonl")
    want = {r["qid"]: set(r["cands"]) for r in _load(d / "search" / "modal" / "cands.jsonl")}
    out = {}
    for f in sorted((d / "search" / "modal").glob("scores_*.jsonl")):  # one file per pod
        for r in _load(f):
            assert {p for p, _ in r["scores"]} == want[r["qid"]], r["qid"]
            out[r["qid"]] = [[p, float(1 / (1 + np.exp(-x)))] for p, x in r["scores"]]  # best 1st
    assert set(out) == set(want), f"{len(want) - len(out)} questions unscored"
    (d / "search" / "modal" / "4b-base.json").write_text(json.dumps(out), encoding="utf-8")
    rt.negs()
    _use(d)
    et.pool(POOL_N)
    keep = {r["id"] for r in _first(_load(d / "questions.jsonl"), POOL[s]) if not r["held_out"]}
    rows = [r for r in _load(d / "embed" / "cands.jsonl") if r["qid"] in keep]
    _dump(d / "embed" / "cands.jsonl", rows)
    pages = json.loads((d / "embed" / "pages.json").read_text(encoding="utf-8"))
    used = {p for r in rows for p in r["cands"]}
    (d / "embed" / "pages.json").write_text(
        json.dumps({p: t for p, t in pages.items() if p in used}, ensure_ascii=False),
        encoding="utf-8")  # fmt: skip
    print(f"{d / 'embed'}: kept the first {len(rows)} questions' pools, "
          f"{sum(len(r['cands']) for r in rows)} pairs for the teacher")  # fmt: skip


def groups(s: str) -> None:
    d = _use(SETS / s)
    et.groups(str(d / "embed" / "teacher"))


def train(*names: str) -> None:
    """The files a training run reads (config key `set`): rows.jsonl + negs.jsonl (page image;
    rows also hold every writer's held-out questions and the analyst-derived ones, so a run
    ranks them all), negs.jsonl +
    rerank_pages.json (rerank), groups.jsonl + embed_pages.json (text search). Questions of B
    and C get a `B:` / `C:` id prefix, as in slim.eval.p3_heldout. A mixed set (A + C + B) is
    page-image only: its writers' page text differs."""
    from slim.eval.p3_heldout import held_rows

    held = held_rows(analyst=True)
    for name in names:
        d, parts = SETS / "train" / name, TRAIN[name]
        rows, ng, gr, rpages, epages = [], [], [], {}, {}
        has_negs = all(s == "A" or n <= MINE[s] for s, n in parts)
        for s, n in parts:
            pre = "" if s == "A" else f"{s}:"
            src = _load(A["OUT"]) if s == "A" else _load(SETS / s / "questions.jsonl")
            mine = [r for r in src if not r["held_out"]][:n]
            assert len(mine) == n, f"{name}: set {s} has {len(mine)} training questions"
            ids = {r["id"] for r in mine}
            rows += [r | {"id": pre + r["id"], "set": s} for r in mine]
            got = []
            if has_negs:
                got = [g for g in _load(A["NEGS"] if s == "A" else SETS / s / "negs.jsonl")
                       if g["id"] in ids]  # fmt: skip
                assert {g["id"] for g in got} == ids, f"{name}: set {s} lacks negatives"
                ng += [g | {"id": pre + g["id"]} for g in got]
            if len(parts) > 1:
                continue
            sd = SETS / s
            rtext = json.loads((sd / "search" / "modal" / "pages.json").read_text(encoding="utf-8"))
            rpages |= {p: rtext[p] for g in got for p in [g["pos"][0], *(x for x, _ in g["negs"])]}
            if n <= POOL[s] and (sd / "embed" / "groups.jsonl").exists():
                etext = json.loads((sd / "embed" / "pages.json").read_text(encoding="utf-8"))
                gr = [g for g in _load(sd / "embed" / "groups.jsonl") if g["qid"] in ids]
                epages = {p: etext[p] for g in gr for p in [g["pos"], *g["negs"]]}
        if has_negs:  # the page-image and rerank runs
            _dump(d / "rows.jsonl", rows + held)
            _dump(d / "negs.jsonl", ng)
        if rpages:
            (d / "rerank_pages.json").write_text(json.dumps(rpages, ensure_ascii=False),
                                                 encoding="utf-8")  # fmt: skip
        if gr:
            _dump(d / "groups.jsonl", gr)
            (d / "embed_pages.json").write_text(json.dumps(epages, ensure_ascii=False),
                                                encoding="utf-8")  # fmt: skip
        two = sum(r["two_page"] for r in rows)
        print(f"{d}: {len(rows)} training questions ({two} two-page), {len(held)} held-out, "
              f"{len(ng)} negative groups, {len(gr)} embedder groups")  # fmt: skip


def distill_in(cfg_path: str) -> None:
    """Every (question, page) pair an image run's schedule holds (set A), packed for the teacher
    (D89 item 8) in the scoring pod's format -> p3_sets/distill/{cands.jsonl,pages.json}. The
    page text is the text the reranker was trained on; chart and image-only pages get the
    Sonnet text (slim.data.vision_api) appended, as on dev."""
    import csv

    import yaml

    from slim.train import vision_lora as vl

    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    assert "set" not in cfg, "the distillation runs train on set A"
    rows = _load(A["OUT"])
    steps = vl.schedule(vl.train_items(rows, _load(A["NEGS"])), cfg["batch"], cfg["epochs"],
                        cfg["hard_top"], cfg["seed"])  # fmt: skip
    pairs = vl.schedule_pairs(steps[: cfg.get("max_steps")], {r["id"]: set(r["positives"])
                                                              for r in rows})  # fmt: skip
    text = rt._search_text()
    kind = {r["page_id"]: r["kind"] for r in csv.DictReader(rt.LABELS.open(encoding="utf-8"))}
    pages, read, missing = {}, 0, []
    for p in sorted({p for ps in pairs.values() for p in ps}):
        pages[p] = text[p]
        if kind[p] in ("chart", "image-only"):
            md = PROC / "train_vision" / "md" / f"{p}.md"
            if not md.exists():
                missing.append(p)
            elif md.read_text(encoding="utf-8").strip():
                pages[p] += "\n\n" + md.read_text(encoding="utf-8").strip()
                read += 1
    if missing:
        sys.exit(f"{len(missing)} chart pages of the schedule have no Sonnet text yet "
                 f"(slim.data.vision_api): {missing[:5]}")  # fmt: skip
    q = {r["id"]: r["question"] for r in rows}
    d = SETS / "distill"
    _dump(d / "cands.jsonl", [{"qid": k, "question": q[k], "cands": v} for k, v in pairs.items()])
    (d / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print(f"{d}: {len(pairs)} questions, {sum(map(len, pairs.values()))} pairs, {len(pages)} "
          f"pages, {read} with Sonnet text")  # fmt: skip


def distill_out() -> None:
    """The teacher's shards (p3_sets/distill/teacher/scores_*.jsonl) -> teacher.jsonl, every
    pair present; and how the scores compare with the ones the same reranker gave paper 2's
    embedder pools (embed_train/teacher_scores) on the pairs both hold."""
    d = SETS / "distill"
    want = {r["qid"]: set(r["cands"]) for r in _load(d / "cands.jsonl")}
    out = {}
    for f in sorted((d / "teacher").glob("scores_*.jsonl")):
        for r in _load(f):
            assert {p for p, _ in r["scores"]} == want[r["qid"]], r["qid"]
            out[r["qid"]] = r
    assert set(out) == set(want), f"{len(want) - len(out)} questions unscored"
    _dump(d / "teacher.jsonl", [out[k] for k in want])
    new, old = [], []
    for f in sorted((A["DIR"] / "teacher_scores").glob("scores_*.jsonl")):
        for r in _load(f):
            mine = dict(out[r["qid"]]["scores"]) if r["qid"] in out else {}
            for p, x in r["scores"]:
                if p in mine:
                    new.append(mine[p])
                    old.append(x)
    new, old = np.array(new), np.array(old)
    print(f"{d / 'teacher.jsonl'}: {len(out)} questions; {len(new)} pairs shared with paper 2's "
          f"teacher scores: Pearson {np.corrcoef(new, old)[0, 1]:.4f}, mean |diff| "
          f"{np.abs(new - old).mean():.3f} logits")  # fmt: skip


def coverage_rows(rows: list[dict], tables: set[str], points: list[int]) -> list[dict]:
    """Per curve point (the first n questions): questions per table page, table pages cited so
    far, and how many of the questions added since the previous point cite a page that no
    question of the earlier points cited."""
    seen, prev, out = set(), 0, []
    for n in points:
        add = rows[prev:n]
        new = sum(any(p not in seen for p in r["positives"]) for r in add)
        seen |= {p for r in add for p in r["positives"]}
        out.append({"questions": n, "per_table_page": round(n / len(tables), 3),
                    "table_pages_cited": len(seen & tables), "added": len(add),
                    "added_citing_new_page": new})  # fmt: skip
        prev = n
    return out


def coverage() -> None:
    """D92's log for set B's text curve (D89 item 6): a table page is a page that holds
    figures; the training reports have a fixed number of them, so past some size a new question
    only repeats pages."""
    import csv

    tables = {r["page_id"] for r in csv.DictReader(rt.LABELS.open(encoding="utf-8"))
              if r["kind"] == "table" and r["file"].split("_")[0] not in rt.HELD_OUT}  # fmt: skip
    rows = [r for r in _load(SETS / "B" / "questions.jsonl") if not r["held_out"]]
    out = coverage_rows(rows, tables, [560, 1100, 2000, 2234, 4000])
    (SETS / "B" / "coverage.json").write_text(json.dumps(out, indent=1))
    print(f"{len(tables)} table pages on the training reports")
    for r in out:
        print(f"{r['questions']:5d} questions: {r['per_table_page']:.2f} per table page, "
              f"{r['table_pages_cited']} table pages cited, {r['added_citing_new_page']} of the "
              f"{r['added']} added cite a new page "
              f"({r['added_citing_new_page'] / r['added']:.0%})")  # fmt: skip


def check_a() -> None:
    """Rebuild set A's files from set A's inputs through the repointed functions; every file
    must come out the same (the proof that B and C are mined the way A was)."""
    d = SETS / "A_check"
    for f in ("kaggle/corpus.jsonl", "bgem3/ids.json", "bgem3/pages_ctx.npy", "bgem3/q.npy",
              "modal/4b-base.json"):  # fmt: skip
        (d / "search" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(A["SEARCH"] / f, d / "search" / f)
    shutil.copy(A["OUT"], d / "questions.jsonl")
    _use(d)
    rt.cands()
    rt.mine_in()
    rt.negs()
    et.pool(POOL_N)
    et.groups(str(A["DIR"] / "teacher_scores"))
    pairs = [("search/hybrid+ctx.json", A["SEARCH"] / "hybrid+ctx.json"),
             ("search/modal/cands.jsonl", A["SEARCH"] / "modal" / "cands.jsonl"),
             ("search/modal/pages.json", A["SEARCH"] / "modal" / "pages.json"),
             ("negs.jsonl", A["NEGS"]), ("embed/cands.jsonl", A["DIR"] / "cands.jsonl"),
             ("embed/pages.json", A["DIR"] / "pages.json"),
             ("embed/groups.jsonl", A["DIR"] / "groups.jsonl")]  # fmt: skip

    def same(a: Path, b: Path) -> bool:  # .json as data: hybrid+ctx.json's key order is a set's
        if a.suffix == ".json":
            return json.loads(a.read_text("utf-8")) == json.loads(b.read_text("utf-8"))
        return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")

    bad = [new for new, old in pairs if not same(d / new, old)]
    for new, old in pairs:
        print(f"{'differs' if new in bad else 'same   '} {new}  <->  {old}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    cmds = {"prep": prep, "cands": cands, "negs": negs, "groups": groups, "train": train}
    cmds |= {"check_a": check_a, "distill_in": distill_in, "distill_out": distill_out}
    cmds["coverage"] = coverage
    cmds[sys.argv[1]](*sys.argv[2:])
