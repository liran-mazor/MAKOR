"""General-text part of the continued-pretraining corpus (D83): a fixed-seed, filtered draw.

Per source (Hebrew web, English web, Python, math; ids and shares in configs/cpt/corpus.yaml):
row groups of the source's parquet files are visited in an order fixed by the seed, rows
within a row group too, and every page that passes the filters is kept until the token budget
is met. Only the visited row groups are read (HTTP range reads), so a draw never needs the full
dataset on disk. Filters:
- URL: the host (or a parent domain) is on the blocked list: Maya, TASE, Phoenix, issuers of
  our reports;
- overlap: the page shares a long word n-gram (13 by default, at least half of it words with a
  letter) with any parsed report page.
A source with `text_from` (Python: the official Stack-Edu, blob ids only) gets each file's text
from Software Heritage's public S3 bucket (anonymous, as the dataset card's recipe), fetched in
parallel per row group, with retries and a local gzip cache, so a rerun reads the same bytes.

Budget per source: the largest need over the arms (raw: 9 / 4.5 / 4.5 / 4.5% of each pass;
placebo, general text only: 40 / 20 / 20 / 20%), each pass the raw arm's tokens (report tokens /
report share, from reports_stats.json), times 16 passes of unique pages, plus a 2% margin. The
run fails if any arm would have to repeat a page.

    uv run python -m slim.data.general_text configs/cpt/corpus.yaml [--sample N] [--source NAME]
    -> <out_dir>/<source>.jsonl ({id, text}: the training file), <source>_ids.csv (order, id,
       url, tokens, cum_tokens, file, row_group, row) and general_stats.json; with --sample, at
       most N pages per source are looked at and the files are prefixed general_sample_;
       with --source, only that source is redrawn and its entry in general_stats.json replaced.
"""

import csv
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from slim.eval.search_test import ROOT, load_pages

_WORD = re.compile(r"\w+")


def host(url: str | None) -> str:
    if not url:
        return ""
    h = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    return h.lower().removeprefix("www.")


def blocked(url: str | None, domains: Iterable[str]) -> bool:
    h = host(url)
    return any(h == d or h.endswith("." + d) for d in domains)


def ngrams(text: str, n: int) -> Iterator[int]:
    """Hashes of the word n-grams that are at least half words with a letter: runs of numbers
    ("0 0 0 ...", "56 57 58 ...") match code and math pages by chance, not report text."""
    w = _WORD.findall(text.lower())
    alpha = [any(c.isalpha() for c in x) for x in w]
    for i in range(len(w) - n + 1):
        if 2 * sum(alpha[i : i + n]) >= n:
            yield hash(" ".join(w[i : i + n]))  # same process builds and queries the index


class Overlap:
    """Word n-grams of every report page; hits(text) = how many of the text's n-grams are in it."""

    def __init__(self, texts: Iterable[str], n: int = 13):
        self.n = n
        self.grams: set[int] = set()
        for t in texts:
            self.grams.update(ngrams(t, n))

    def hits(self, text: str, stop: int = 1) -> int:
        k = 0
        for g in ngrams(text, self.n):
            if g in self.grams:
                k += 1
                if k >= stop:
                    break
        return k


def report_texts(roots: Iterable[Path]) -> Iterator[str]:
    for r in roots:
        if (r / "page_labels.csv").exists():
            for pages in load_pages(False, r).values():
                yield from (t for _, t in pages)


def reason(row: dict, src: dict, domains: list[str], overlap: Overlap, max_hits: int) -> str:
    """Why a page is dropped, or "" to keep it."""
    text = row.get("text")
    if not text or row.get("download_success") is False:
        return "no_text"
    if src.get("url") and blocked(row.get(src["url"]), domains):
        return "blocked_domain"
    if overlap.hits(text, max_hits) >= max_hits:
        return "report_overlap"
    return ""


def row_groups(repo: str, pattern: str, seed: int) -> list[tuple[str, int]]:
    """Every (file, row group) of the source, in the seed's order."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo}/{pattern}"))
    groups = []
    for f in files:
        with fs.open(f) as fh:
            groups += [(f, i) for i in range(pq.ParquetFile(fh).metadata.num_row_groups)]
    random.Random(seed).shuffle(groups)
    return groups


class S3Text:
    """Fills rec["text"] from s3://<bucket>/<prefix><id> (gzip), cached as <cache>/<id>.gz.
    A missing key gives text "" and download_success False (dropped as no_text)."""

    def __init__(self, bucket: str, prefix: str, cache: Path, id_col: str, workers: int = 32):
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        self.bucket, self.prefix, self.cache, self.id = bucket, prefix, cache, id_col
        self.workers = workers
        cfg = Config(signature_version=UNSIGNED, retries={"max_attempts": 10, "mode": "adaptive"},
                     max_pool_connections=workers)  # fmt: skip
        self.s3 = boto3.client("s3", region_name="us-east-1", config=cfg)
        cache.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> bytes | None:
        path = self.cache / f"{key}.gz"
        if path.exists():
            return path.read_bytes()
        try:
            body = self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)  # never a half-written cache file
        return body

    def __call__(self, recs: list[dict]) -> None:
        import gzip
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(self.workers) as ex:
            bodies = list(ex.map(self.get, (r[self.id] for r in recs)))
        for r, b in zip(recs, bodies, strict=True):
            r["download_success"] = b is not None
            r["text"] = decode(gzip.decompress(b), r.get("src_encoding")) if b else ""


def decode(raw: bytes, enc: str | None) -> str:
    try:
        return raw.decode(enc or "utf-8", errors="ignore")
    except LookupError:  # an encoding name Python does not know
        return raw.decode("utf-8", errors="ignore")


def stream(
    groups: list[tuple[str, int]],
    columns: list[str],
    seed: int,
    fill: Callable[[list[dict]], None] | None = None,
) -> Iterator[tuple]:
    """(file, row group, row, record) in the seeded order, one row group in memory at a time;
    `fill` adds the text to a row group's records when the parquet files hold none."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for f, g in groups:
        with fs.open(f) as fh:
            recs = pq.ParquetFile(fh).read_row_group(g, columns=columns).to_pylist()
        if fill:
            fill(recs)
        order = list(range(len(recs)))
        random.Random(f"{seed}:{f}:{g}").shuffle(order)
        for i in order:
            yield f, g, i, recs[i]


def draw(
    rows: Iterable[tuple],
    src: dict,
    budget: int,
    count: Callable[[str], int],
    domains: list[str],
    overlap: Overlap,
    max_hits: int = 1,
    sample: int | None = None,
    sink: Callable[[dict, str], None] | None = None,
    exclude: frozenset = frozenset(),
) -> tuple[list[dict], Counter]:
    """Kept pages in draw order; `sink(row, text)` gets each kept page's text as it is drawn,
    so the training file is written from the same single pass over the row groups. `exclude`:
    ids never kept (the held-out draw passes the training draw's ids)."""
    kept, why, total, ids = [], Counter(), 0, set()
    for seen, (f, g, i, rec) in enumerate(rows, start=1):
        r = reason(rec, src, domains, overlap, max_hits)
        if not r and rec[src["id"]] in exclude:
            r = "in_training_draw"
        if not r and rec[src["id"]] in ids:
            r = "duplicate_id"  # a page never goes in twice
        why[r or "kept"] += 1
        if not r:
            ids.add(rec[src["id"]])
            n = count(rec["text"])
            total += n
            url = rec.get(src.get("url") or "")
            row = {"order": len(kept), "id": rec[src["id"]], "url": url, "tokens": n,
                   "cum_tokens": total, "file": f, "row_group": g, "row": i}  # fmt: skip
            row |= {c: rec[c] for c in src.get("log_fields", [])}
            kept.append(row)
            if sink:
                sink(row, rec["text"])
        if total >= budget or (sample and seen >= sample):
            break
    return kept, why


def needs(cfg: dict, report_tokens: int) -> dict[str, dict[str, int]]:
    """Unique general tokens each arm uses over all passes: arm share x tokens per pass x passes.
    Every arm has the raw arm's tokens per pass (report tokens / report share; D83)."""
    per_pass = report_tokens / cfg["shares"]["reports"]
    n = cfg["draw_passes"] if cfg.get("fresh_each_pass") else 1
    arms = cfg["general"]["arms"]
    return {a: {s: round(sh * per_pass * n) for s, sh in arms[a].items()} for a in arms}


def budgets(cfg: dict, report_tokens: int) -> dict[str, int]:
    """Per source: the largest arm's need plus the margin."""
    need = needs(cfg, report_tokens)
    m = 1 + cfg["general"]["margin"]
    return {s: round(max(need[a].get(s, 0) for a in need) * m) for s in cfg["general"]["sources"]}


def check_no_repeat(need: dict[str, dict[str, int]], drawn: dict[str, int]) -> None:
    """Fail if any arm would have to repeat a page (a source ran out before its need)."""
    short = [f"{a}/{s}: needs {n:,}, drawn {drawn.get(s, 0):,}"
             for a, per in need.items() for s, n in per.items() if drawn.get(s, 0) < n]  # fmt: skip
    if short:
        raise ValueError("general text would repeat pages: " + "; ".join(short))


def main(config: str, *args: str) -> None:
    from transformers import AutoTokenizer

    opts = dict(zip(args[::2], args[1::2], strict=True))
    sample = int(opts["--sample"]) if "--sample" in opts else None
    only = opts.get("--source")
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    gen, out = cfg["general"], ROOT / cfg["out_dir"]
    stats = json.loads((out / "reports_stats.json").read_text(encoding="utf-8"))
    budget = budgets(cfg, stats["tokens"])
    overlap = Overlap(report_texts(ROOT / r for r in gen["ngram_roots"]), gen["ngram"])
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    tag = "general_sample_" if sample else ""
    stats_path = out / f"{tag}general_stats.json"
    summary = {"report_ngrams": len(overlap.grams), "budgets": budget, "sources": {}}
    if only:  # keep the other sources' entries from their own draw
        summary["sources"] = json.loads(stats_path.read_text(encoding="utf-8"))["sources"]
    drawn = {s: v["tokens"] for s, v in summary["sources"].items()}
    for name, src in gen["sources"].items():
        if only and name != only:
            continue
        fill, cols = None, [src["id"]]
        if t := src.get("text_from"):
            fill = S3Text(t["bucket"], t["prefix"], ROOT / t["cache"], src["id"])
            cols += t.get("columns", [])
        else:
            cols = ["text"] + cols
        cols += [c for c in (src.get("url"),) if c and c != src["id"]]
        cols += src.get("filter_fields", []) + src.get("log_fields", [])
        groups = row_groups(src["repo"], src["files"], gen["seed"])
        with (out / f"{tag}{name}.jsonl").open("w", encoding="utf-8") as fj:

            def sink(r: dict, t: str, fj=fj) -> None:
                fj.write(json.dumps({"id": r["id"], "text": t}, ensure_ascii=False) + chr(10))

            kept, why = draw(
                stream(groups, cols, gen["seed"], fill), src, budget[name], count,
                gen["blocked_domains"], overlap, gen["ngram_max_hits"], sample, sink,
            )  # fmt: skip
        with (out / f"{tag}{name}_ids.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kept[0]) if kept else ["order"])
            w.writeheader()
            w.writerows(kept)
        drawn[name] = kept[-1]["cum_tokens"] if kept else 0
        summary["sources"][name] = {"repo": src["repo"], "looked_at": sum(why.values()),
                                    "tokens": drawn[name], **dict(why)}  # fmt: skip
        print(name, summary["sources"][name], flush=True)
    summary["needs"] = needs(cfg, stats["tokens"])
    stats_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not sample:
        check_no_repeat(summary["needs"], drawn)


if __name__ == "__main__":
    main(*sys.argv[1:])
