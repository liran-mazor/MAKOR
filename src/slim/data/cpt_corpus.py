"""Report part of the continued-pretraining corpus (D26, D71, D78, D83).

Which reports: the seen Q3 2026 test and faithfulness reports (from the two split files),
Phoenix Financial's dev filings (D78: phoenix_2025_FY, phoenix_2026_Q1, phoenixfin_2026_Q2;
phoenix_2026_Q2 is Phoenix Gamma's and stays out) and Phoenix's 2023-2024 reports (D71).

Text form: each page exactly as the harness's read_page tool serves it, so the model trains on
the same text it later reads: `load_pages(False, root)` (heading + Docling page with base64
images stripped + vision text when it exists). The full page goes in: PAGE_CAP is the agent's
context limit, not a corpus rule; pages longer than it are counted in the stats.

    uv run python -m slim.data.cpt_corpus configs/cpt/corpus.yaml
    -> <out_dir>/reports_raw.jsonl ({doc, page, text}) and <out_dir>/reports_stats.json
    uv run python -m slim.data.cpt_corpus configs/cpt/corpus.yaml synthetic
    -> <out_dir>/reports_synthetic.jsonl and reports_synthetic_stats.json: the synthetic arm's
       report file (D79, D83), the final rewrite cut (`synthetic.rewrites`) in the same form
"""

import csv
import json
import sys
from pathlib import Path

import yaml

from slim.eval.harness import PAGE_CAP
from slim.eval.search_test import ROOT, load_pages


def seen(split: Path) -> list[str]:
    rows = csv.DictReader(split.open(encoding="utf-8-sig"))
    return [r["company"] for r in rows if r["slice"] == "seen"]


def companies(manifest: Path) -> dict[str, str]:
    """file stem -> company, from the manifest (the source of truth for Phoenix Gamma)."""
    rows = csv.DictReader(manifest.open(encoding="utf-8-sig"))
    return {Path(r["file"]).stem: r["company"] for r in rows}


def plan(cfg: dict, root: Path = ROOT) -> list[tuple[Path, str]]:
    """(page root, doc stem) for every report in the corpus, after the exclusion checks."""
    r = cfg["reports"]
    test = [(root / r["test_root"], f"{c}_2026_Q3") for c in seen(root / r["test_split"])]
    faith = [(root / r["faith_root"], f"{c}_2026_Q3") for c in seen(root / r["faith_split"])]
    dev = [(root / r["dev_root"], d) for d in r["phoenix_dev"]]
    hist = [(root / r["pretrain_root"], d) for d in r["phoenix_history"]]
    docs = test + faith + dev + hist
    check_exclusions(docs, companies(root / r["manifest"]), set(r["excluded_companies"]))
    return docs


def check_exclusions(docs: list[tuple[Path, str]], company: dict[str, str], out: set[str]):
    """Fail loudly if an excluded issuer (Phoenix Gamma, Isracard) would enter the corpus."""
    for _, d in docs:
        c = company.get(d) or d.rsplit("_", 2)[0]
        if c in out:
            raise ValueError(f"{d} is a {c} report; {c} must stay out of the corpus (D78, D84)")


def build(cfg: dict, root: Path = ROOT) -> tuple[list[dict], dict]:
    docs = plan(cfg, root)
    by_root: dict[Path, dict] = {}
    rows, missing, long = [], [], 0
    for page_root, d in docs:
        if page_root not in by_root:  # a root not parsed and labeled yet counts as missing
            labeled = (page_root / "page_labels.csv").exists()
            by_root[page_root] = load_pages(False, page_root) if labeled else {}
        pages = by_root[page_root].get(d)
        if not pages:
            missing.append(d)
            continue
        for pid, text in sorted(pages, key=lambda p: int(p[0].rsplit("_p", 1)[1])):
            assert "base64," not in text, pid
            long += len(text) > PAGE_CAP
            rows.append({"doc": d, "page": int(pid.rsplit("_p", 1)[1]), "text": text})
    unexpected = sorted(set(missing) - set(cfg["reports"].get("expected_missing", [])))
    if unexpected:
        raise FileNotFoundError(f"reports with no parsed pages: {unexpected}")
    stats = {"docs": len(docs) - len(missing), "missing": missing, "pages": len(rows)}
    stats |= {"pages_longer_than_cap": long, "chars": sum(len(r["text"]) for r in rows)}
    return rows, stats


def count_tokens(rows: list[dict], tokenizer: str) -> dict[str, int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    per_doc: dict[str, int] = {}
    for r in rows:
        n = len(tok(r["text"], add_special_tokens=False)["input_ids"])
        per_doc[r["doc"]] = per_doc.get(r["doc"], 0) + n
    return per_doc


def synthetic(cfg: dict, root: Path = ROOT) -> tuple[list[dict], dict]:
    """Rows of the synthetic arm's report file: one per rewrite, {doc, page, text} as in
    reports_raw.jsonl. Every rewrite must come from a page of the raw arm's file, so the two
    arms cover the same reports (D79) and no excluded or unseen report can slip in."""
    raw = root / cfg["out_dir"] / "reports_raw.jsonl"
    pages = {(r["doc"], r["page"]) for r in map(json.loads, raw.open(encoding="utf-8"))}
    rows = []
    for line in (root / cfg["synthetic"]["rewrites"]).open(encoding="utf-8"):
        r = json.loads(line)
        if (r["doc"], r["page"]) not in pages:
            raise ValueError(f"rewrite of {r['doc']} p{r['page']}: not a page of {raw.name}")
        rows.append({"doc": r["doc"], "page": r["page"], "text": r["text"]})
    stats = {"rewrites": len(rows), "pages": len({(r["doc"], r["page"]) for r in rows})}
    stats |= {"docs": len({r["doc"] for r in rows}), "chars": sum(len(r["text"]) for r in rows)}
    return rows, stats


def main(config: str, mode: str = "") -> None:
    """mode "": raw file with token counts; "synthetic": the synthetic arm's file with token
    counts; anything else: raw file, no token count."""
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    name = "reports_synthetic" if mode == "synthetic" else "reports_raw"
    rows, stats = synthetic(cfg) if mode == "synthetic" else build(cfg)
    no_tokens = mode not in ("", "synthetic")
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if not no_tokens:
        stats["tokens_per_doc"] = count_tokens(rows, cfg["tokenizer"])
        stats["tokens"] = sum(stats["tokens_per_doc"].values())
        stats["tokenizer"] = cfg["tokenizer"]
    stats_name = "reports_stats" if name == "reports_raw" else f"{name}_stats"
    (out / f"{stats_name}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "tokens_per_doc"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
