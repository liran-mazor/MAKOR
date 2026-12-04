"""CPU-only checks for the continued-pretraining corpus: Phoenix Gamma stays out (D78), the
report text is what read_page serves, and the general-text filters drop what they should."""

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from slim.data import cpt_corpus, general_text
from slim.data.general_text import Overlap, blocked, draw, host
from slim.eval.harness import PAGE_CAP
from slim.eval.search_test import ROOT

CFG = yaml.safe_load((ROOT / "configs" / "cpt" / "corpus.yaml").read_text(encoding="utf-8"))


# --- report part ---------------------------------------------------------------------------


def test_phoenix_gamma_out_of_the_real_plan():
    docs = [d for _, d in cpt_corpus.plan(CFG)]
    assert "phoenix_2026_Q2" not in docs
    assert "phoenixgamma_2026_Q3" not in docs
    assert {"phoenix_2025_FY", "phoenix_2026_Q1", "phoenixfin_2026_Q2"} <= set(docs)
    assert "phoenix_2026_Q3" in docs  # Phoenix is always seen (D71)


def test_manifest_says_phoenix_2026_q2_is_gamma():
    assert cpt_corpus.companies(ROOT / "data" / "manifest.csv")["phoenix_2026_Q2"] == "phoenixgamma"


def test_gamma_listed_by_mistake_fails_loudly():
    cfg = {**CFG, "reports": {**CFG["reports"]}}
    cfg["reports"]["phoenix_dev"] = [*CFG["reports"]["phoenix_dev"], "phoenix_2026_Q2"]
    with pytest.raises(ValueError, match="phoenixgamma"):
        cpt_corpus.plan(cfg)


def test_gamma_caught_from_the_stem_when_not_in_manifest():
    with pytest.raises(ValueError):
        cpt_corpus.check_exclusions([(Path("."), "phoenixgamma_2027_Q1")], {}, {"phoenixgamma"})


def test_only_seen_sealed_reports():
    docs = {d for _, d in cpt_corpus.plan(CFG)}
    for split in ("test_split", "faith_split"):
        for c, sl in _split(CFG["reports"][split]).items():
            assert (f"{c}_2026_Q3" in docs) == (sl == "seen"), c


def _split(path: str) -> dict[str, str]:
    import csv

    rows = csv.DictReader((ROOT / path).open(encoding="utf-8-sig"))
    return {r["company"]: r["slice"] for r in rows}


def test_full_page_text_no_cap(tmp_path, monkeypatch):
    long = "x" * (PAGE_CAP + 10)
    monkeypatch.setattr(cpt_corpus, "plan", lambda cfg, root: [(tmp_path, "phoenix_2025_FY")])
    (tmp_path / "page_labels.csv").write_text("x", encoding="utf-8")
    pages = {"phoenix_2025_FY": [("phoenix_2025_FY_p2", "short"), ("phoenix_2025_FY_p1", long)]}
    monkeypatch.setattr(cpt_corpus, "load_pages", lambda wc, root: pages)
    rows, stats = cpt_corpus.build({"reports": {}}, tmp_path)
    assert [r["page"] for r in rows] == [1, 2]
    assert rows[0]["text"] == long
    assert stats["pages_longer_than_cap"] == 1


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def test_synthetic_file_keeps_doc_page_text(tmp_path):
    _jsonl(tmp_path / "reports_raw.jsonl", [{"doc": "a_2026_Q3", "page": 1, "text": "raw"}])
    rw = {"doc": "a_2026_Q3", "page": 1, "style": 2, "i": 0, "tokens": 3, "text": "שכתוב"}
    _jsonl(tmp_path / "trimmed.jsonl", [rw, rw | {"i": 1, "text": "עוד"}])
    cfg = {"out_dir": ".", "synthetic": {"rewrites": "trimmed.jsonl"}}
    rows, stats = cpt_corpus.synthetic(cfg, tmp_path)
    assert rows == [
        {"doc": "a_2026_Q3", "page": 1, "text": "שכתוב"},
        {"doc": "a_2026_Q3", "page": 1, "text": "עוד"},
    ]
    assert stats["rewrites"] == 2 and stats["pages"] == 1 and stats["docs"] == 1


def test_synthetic_rewrite_of_a_page_outside_the_raw_arm_fails(tmp_path):
    _jsonl(tmp_path / "reports_raw.jsonl", [{"doc": "a_2026_Q3", "page": 1, "text": "raw"}])
    _jsonl(tmp_path / "trimmed.jsonl", [{"doc": "isracard_2026_Q3", "page": 1, "text": "x"}])
    cfg = {"out_dir": ".", "synthetic": {"rewrites": "trimmed.jsonl"}}
    with pytest.raises(ValueError, match="isracard"):
        cpt_corpus.synthetic(cfg, tmp_path)


# --- general part --------------------------------------------------------------------------

DOMAINS = ["tase.co.il", "fnx.co.il", "leumi.co.il"]


@pytest.mark.parametrize(
    "url",
    [
        "https://maya.tase.co.il/he/reports/1",
        "http://mayafiles.tase.co.il/rpdf/x.pdf",
        "https://www.fnx.co.il/about",
        "HTTPS://WWW.LEUMI.CO.IL/x",
    ],
)
def test_blocked_domains(url):
    assert blocked(url, DOMAINS)


@pytest.mark.parametrize(
    "url", ["https://notase.co.il/", "https://example.com/tase.co.il", None, ""]
)
def test_not_blocked(url):
    assert not blocked(url, DOMAINS)


def test_host():
    assert host("https://www.Example.com:8080/a") == "example.com"


REPORT = " ".join(f"מילה{i}" for i in range(40))


def test_overlap_finds_a_shared_13_gram_and_not_a_12_gram():
    ov = Overlap([REPORT], n=13)
    words = REPORT.split()
    assert ov.hits("פתיח " + " ".join(words[5:18]) + " סוף") == 1
    assert ov.hits("פתיח " + " ".join(words[5:17]) + " סוף") == 0


def test_number_runs_do_not_count_as_overlap():
    ov = Overlap([" ".join(["0"] * 30) + " " + " ".join(str(i) for i in range(50, 80))])
    assert ov.hits("x = [" + ", ".join(["0"] * 20) + "]") == 0
    assert ov.hits(" ".join(str(i) for i in range(56, 70))) == 0


def test_draw_filters_and_stops_at_budget():
    src = {"id": "id", "url": "url"}
    rows = [
        {"id": "a", "url": "https://maya.tase.co.il/x", "text": "one two three"},
        {"id": "b", "url": "https://ok.org", "text": REPORT},
        {"id": "c", "url": "https://ok.org", "text": ""},
        {"id": "d", "url": "https://ok.org", "text": "fine text here"},
        {"id": "e", "url": "https://ok.org", "text": "more fine text"},
        {"id": "f", "url": "https://ok.org", "text": "never reached"},
    ]
    stream = (("f.parquet", 0, i, r) for i, r in enumerate(rows))
    count = lambda t: len(t.split())  # noqa: E731
    kept, why = draw(stream, src, 6, count, DOMAINS, Overlap([REPORT]))
    assert [k["id"] for k in kept] == ["d", "e"]
    assert kept[-1]["cum_tokens"] == 6
    assert why == Counter(blocked_domain=1, report_overlap=1, no_text=1, kept=2)


def test_python_rows_without_text_are_dropped():
    src = {"id": "blob_id", "url": None}
    rec = {"blob_id": "x", "text": "print(1)", "download_success": False}
    assert general_text.reason(rec, src, DOMAINS, Overlap([]), 1) == "no_text"


def test_s3_text_uses_cache_and_marks_missing_blobs(tmp_path):
    import gzip

    fill = general_text.S3Text.__new__(general_text.S3Text)  # no boto3 client: cache only
    fill.cache, fill.id, fill.workers = tmp_path, "blob_id", 2
    (tmp_path / "a.gz").write_bytes(gzip.compress("x = 'é'".encode("latin-1")))
    fill.get = lambda k, g=fill.get: g(k) if k == "a" else None  # "b": NoSuchKey
    recs = [{"blob_id": "a", "src_encoding": "ISO-8859-1"}, {"blob_id": "b"}]
    fill(recs)
    assert recs[0]["text"] == "x = 'é'" and recs[0]["download_success"]
    assert recs[1]["text"] == "" and recs[1]["download_success"] is False
    src = {"id": "blob_id", "url": None}
    assert general_text.reason(recs[1], src, DOMAINS, Overlap([]), 1) == "no_text"


def test_budgets_cover_the_largest_arm_with_margin():
    r = 7_750_000
    per_pass = r / CFG["shares"]["reports"]
    b = general_text.budgets(CFG, r)
    assert set(b) == set(CFG["general"]["sources"])
    for s, v in b.items():
        top = max(CFG["general"]["arms"][a][s] for a in CFG["general"]["arms"])
        assert v == round(round(top * per_pass * 16) * (1 + CFG["general"]["margin"]))
    # the placebo (general text only) is the largest arm for every source
    need = general_text.needs(CFG, r)
    assert all(need["placebo"][s] > need["raw"][s] for s in b)


def test_short_draw_fails_instead_of_repeating():
    need = general_text.needs(CFG, 7_750_000)
    full = {s: need["placebo"][s] for s in need["placebo"]}
    general_text.check_no_repeat(need, full)
    with pytest.raises(ValueError, match="placebo/math"):
        general_text.check_no_repeat(need, {**full, "math": need["raw"]["math"]})


def test_draw_never_keeps_a_page_twice_and_sinks_text():
    src = {"id": "id", "url": "url"}
    rows = [{"id": "a", "url": "https://ok.org", "text": "w x"}] * 3
    got = []
    stream = (("f", 0, i, r) for i, r in enumerate(rows))
    kept, why = draw(stream, src, 99, lambda t: 2, DOMAINS, Overlap([]),
                     sink=lambda r, t: got.append((r["id"], t)))  # fmt: skip
    assert [k["id"] for k in kept] == ["a"] and got == [("a", "w x")]
    assert why["duplicate_id"] == 2


def test_unexpected_missing_report_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(cpt_corpus, "plan", lambda cfg, root: [(tmp_path, "phoenix_2023_Q1")])
    with pytest.raises(FileNotFoundError, match="phoenix_2023_Q1"):
        cpt_corpus.build({"reports": {"expected_missing": ["clal_2026_Q3"]}}, tmp_path)
    monkeypatch.setattr(cpt_corpus, "plan", lambda cfg, root: [(tmp_path, "clal_2026_Q3")])
    rows, stats = cpt_corpus.build({"reports": {"expected_missing": ["clal_2026_Q3"]}}, tmp_path)
    assert rows == [] and stats["missing"] == ["clal_2026_Q3"]


def test_overlap_audit_shares():
    from slim.data import overlap_audit

    page = REPORT + " יתרה 1,234,567 ו 7654321 ו 123,456"
    corpus = [" ".join(REPORT.split()[:20]) + " 1234567"]
    (row,) = overlap_audit.audit({"x_2026_Q3_p3": page}, corpus)
    assert row["doc"] == "x_2026_Q3" and row["page"] == 3
    assert row["numbers"] == 2 and row["numbers_in_corpus"] == 1  # 123,456 is too short
    assert row["ngrams_in_corpus"] == 8  # words 0-19 hold 8 of the page's 13-grams
    (rep,) = overlap_audit.per_report([row])
    assert rep["pages_ngram_over_20"] == 1 and rep["pages_ngram_over_50"] == 0
