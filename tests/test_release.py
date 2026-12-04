"""Paper 2 release package (D80, D86): qrels, the sealed-path guard, the canary, analyst rows,
run files and their check, the leaderboard, the loader, and the standalone scorer against
sealed_run.per_question. Tiny fixtures, no real data."""

import json
import random
import sys
import types

import pytest

from slim.data import makor_search as ms
from slim.data import release as r
from slim.eval import sealed_run as s


def q(qid="q1", gold=(("f_p1",), ("f_p2", "f_p9")), values=("1,234",), filing="f"):
    return {"id": qid, "filing": filing, "question": "שאלה", "gold": [list(x) for x in gold],
            "values": list(values), "answer": "5"}  # fmt: skip


def test_qrels_list_every_page_of_every_slot_once():
    lines = r.qrels_lines([q(), q("q2", gold=(("f_p3",), ("f_p3",)))])
    assert lines == ["q1 0 f_p1 1", "q1 0 f_p2 1", "q1 0 f_p9 1", "q2 0 f_p3 1"]
    path_rows = [ln.split() for ln in lines]
    assert all(len(x) == 4 and x[1] == "0" and x[3] == "1" for x in path_rows)


def test_extended_qrels_add_judged_pages_to_their_slot():
    qs = [q()]
    n = r.add_extended(qs, "dev", {("dev", "q1"): {1: ["f_p20"], 0: ["f_p1"]}})
    assert qs[0]["gold_extended"] == [["f_p1"], ["f_p2", "f_p9", "f_p20"]] and n == 2
    assert "q1 0 f_p20 1" in r.qrels_lines(qs, "gold_extended")
    assert "q1 0 f_p20 1" not in r.qrels_lines(qs)


def test_release_row_carries_canary_and_page_numbers_and_no_notes():
    row = r.release_row(q() | {"notes": "internal", "unit": ""}, "dev")
    assert row["canary"] == r.CANARY and r.CANARY_GUID in row["canary"]
    assert row["gold_pages"] == ["1", "2|9"] and row["two_page"] is True
    assert "notes" not in row and row["unit"] is None and row["split"] == "dev"


def test_build_has_no_sealed_split_and_refuses_sealed_inputs(tmp_path):
    assert "sealed" not in r.SPLITS and set(r.EXPECTED) == set(r.SPLITS)
    r.assert_public()  # the real input list holds no path under data/processed/test
    sealed = tmp_path / "test"
    with pytest.raises(SystemExit):
        r.assert_public((tmp_path / "ok.jsonl", sealed / "x" / "q.jsonl"), sealed)
    r.assert_public((tmp_path / "ok.jsonl", tmp_path / "testing.jsonl"), sealed)


def test_analyst_row_is_one_slot_without_builder_notes():
    src = {"id": "a1", "filing": "f", "question": "שאלה", "gold": ["f_p3", "f_p7", "f_p3"],
           "values": ["x (p3)"], "how_found": "grep notes", "sector": "bank",
           "source_url": "https://example.com/t", "source_company": "Co",
           "source_paraphrase": "How did fees move?"}  # fmt: skip
    row = r.analyst_row(src, "dev")
    assert row["gold"] == [["f_p3", "f_p7"]] and row["gold_pages"] == ["3|7"]
    assert "how_found" not in row and row["canary"] == r.CANARY
    assert row["corpus_split"] == "dev" and row["split"] == "analyst_dev"
    # one slot: r@10 is hit@10, met by either gold page
    assert ms.score([row], {"a1": ["f_p9", "f_p7"]})["r@10"] == 1.0


def test_analyst_config_ships_sources_and_scores_not_text():
    assert r.ANALYST_CLEARED is False
    stats = {
        sp: {"filings": 1, "issuers": 1, "pages": 2, "questions": 3, "two_page": 1,
             "gold_slots": 4, "published": "a – b", "pdf_mb": 1.0, "judged_extra_pages": 1}
        for sp in r.SPLITS
    } | {"analyst_held_out": {"questions": 60}, "analyst_dev": {"questions": 232},
         "_runs": {"dev": 2, "held_out": 1}, "_analyst_sources": {"fool.com": 3},
         "_leaderboard": "| table |", "_analyst_scores": "| scores |",
         "_sec_scores": "| sec scores |", "_phoenix_filings": ["phoenix_2025_FY"],
         "sec_letters": {"questions": 237, "filings": 38, "gold_pages": 262,
                         "source_letters": 100, "source_companies": 70,
                         "source_years": "2014 – 2026", "sectors": {"bank": 82},
                         "systems_ge_0.96": 9}}  # fmt: skip
    text = r.readme(stats)
    head = text.split("\n---\n", 1)[0]
    assert "path: analyst/dev/sources.jsonl" in head and "analyst/system_scores.csv" in head
    assert "questions.jsonl" not in head.split("config_name: analyst", 1)[1].split("sec_letters")[0]
    assert "# - config_name: sealed_test" in head and "# - config_name: sec_letters" not in head
    assert "path: sec_letters/dev/questions.jsonl" in head and "| sec scores |" in text
    assert "0.778 (CI 0.644 – 0.869)" in text and "9 of 16 systems" in text
    assert "public domain" in text and r.EXTRA_LABEL in text
    assert "pending license check" in text and "| scores |" in text
    assert "fool.com (3)" in text and "`phoenix_2025_FY`" in text and "| table |" in text
    assert "sealed/questions.jsonl" not in text and "${" not in text
    assert r.CONTACT in text and "LiranMazor/makor-search" in text and r.wandb_id() in text


def test_analyst_source_row_has_no_question_text_or_gold():
    src = {"id": "a1", "filing": "f", "question": "שאלה", "gold": ["f_p3"], "values": ["x"],
           "how_found": "n", "sector": "bank", "source_url": "https://example.com/t",
           "source_company": "Co", "source_paraphrase": "How did fees move?"}  # fmt: skip
    row = r.analyst_source_row(r.analyst_row(src, "dev"), 7)
    assert row == {"id": "a1", "index": 7, "split": "analyst_dev", "filing": "f",
                   "sector": "bank", "source_company": "Co",
                   "source_url": "https://example.com/t"}  # fmt: skip


def test_analyst_scores_table_from_b2_rows(tmp_path):
    b2 = tmp_path / "b2.json"
    row = {"analyst_hit@10": 0.9, "analyst_ci95": [0.8, 0.95], "ai_hit@10": 0.85,
           "ai_ci95": [0.8, 0.9], "held_analyst_hit@10": 0.88,
           "dev_analyst_hit@10": 0.91}  # fmt: skip
    b2.write_text(json.dumps({"rows": {"BM25": row, "MAKOR-Embed (3 seeds)": row | {
        "analyst_hit@10": 0.95}}}), encoding="utf-8")  # fmt: skip
    rows = r.analyst_scores(b2)
    assert rows[0]["system"] == "MAKOR-Embed (3 seeds)"
    assert rows[0]["runs"] == "ft-b ft-b.14 ft-b.15"
    md = r.analyst_scores_md(rows)
    assert "| BM25 | 90.0 (80.0 – 95.0) | 85.0 (80.0 – 90.0) |" in md


def test_sec_row_is_one_slot_with_its_citation_and_no_builder_notes():
    src = {"id": "f_sq01", "filing": "f", "question": "שאלה", "gold": ["f_p3", "f_p3"],
           "values": ["x (p3)"], "how_found": "grep notes", "sector": "bank", "label": "l",
           "src_id": "s1", "source_url": "https://www.sec.gov/x.pdf", "source_company": "Co",
           "source_date": "2021-12-22", "source_accession": "0000000000-21-015294",
           "source_comment_n": 4, "source_paraphrase": "What is revenue by source?"}  # fmt: skip
    row = r.sec_row(src)
    assert row["gold"] == [["f_p3"]] and row["corpus_split"] == "dev"
    assert not {"how_found", "src_id", "label"} & set(row) and row["canary"] == r.CANARY
    for k in ("source_company", "source_date", "source_accession", "source_url",
              "source_comment_n"):  # fmt: skip
        assert row[k] == src[k]


def test_verify_runs_on_hit10_counts_any_gold_page():
    qs = [q("a", gold=(("f_p1",), ("f_p2",))), q("b", gold=(("f_p3",),))]
    runs = {"x": {"a": ["f_p2"], "b": []}}
    assert r.hit10(qs, runs["x"]) == 0.5
    out = r.verify_runs(qs, runs, {"X": (["x"], 0.5)}, tol=1e-9, metric="hit@10")
    assert out["X"]["ok"] and out["X"]["hit@10"] == 0.5
    with pytest.raises(SystemExit):  # r@10 of the same run is 1/3, not 0.5
        r.verify_runs(qs, runs, {"X": (["x"], 0.5)}, tol=1e-3)


def test_run_filename_is_safe_on_windows_and_the_hub():
    assert r.run_filename("06b-s0@20:hyb:ft-b") == "06b-s0@20_hyb_ft-b.trec"
    assert ":" not in r.run_filename("hyb:bgem3")


def test_verify_runs_passes_matching_numbers_and_stops_on_a_gap():
    qs = [q("a", gold=(("f_p1",),)), q("b", gold=(("f_p2",), ("f_p3",)))]
    runs = {"x": {"a": ["f_p1"], "b": ["f_p2"]}, "y": {"a": [], "b": ["f_p3", "f_p2"]}}
    out = r.verify_runs(qs, runs, {"X": (["x"], 2 / 3), "XY": (["x", "y"], (2 / 3 + 2 / 3) / 2)},
                        tol=1e-9)  # fmt: skip
    assert out["X"]["ok"] and out["XY"]["runs"] == ["x", "y"]
    with pytest.raises(SystemExit):
        r.verify_runs(qs, runs, {"X": (["x"], 0.5)}, tol=1e-3)


def test_r10_ci_point_matches_the_scorer_and_brackets_it():
    rng = random.Random(1)
    qs = [q(f"q{i}", gold=((f"f{i % 4}_p{i}",),), filing=f"f{i % 4}") for i in range(40)]
    run = {x["id"]: [x["gold"][0][0]] if rng.random() < 0.6 else [] for x in qs}
    pt, lo, hi = r.r10_ci(qs, {"t": run})["t"]
    assert pt == pytest.approx(ms.score(qs, run)["r@10"])
    assert lo <= pt <= hi and hi - lo > 0


def test_leaderboard_marks_unrun_splits_and_keeps_sealed_out_of_the_csv():
    lb = {"dev": {"ft-b": (0.8, 0.7, 0.9)}, "held_out": {"titan-v2": (0.4, 0.3, 0.5)}}
    md, rows = r.leaderboard(lb)
    line = next(x for x in md.splitlines() if "MAKOR-Embed" in x)
    assert "80.0 (70.0 – 90.0)" in line and line.endswith(f"| {100 * r.SEALED_R10['ft-b']:.1f} |")
    assert "—" in next(x for x in md.splitlines() if "Titan" in x)
    assert {x["run"] for x in rows} == {"ft-b", "titan-v2"}
    assert all("sealed" not in k for x in rows for k in x)


def test_every_leaderboard_system_has_a_run_tag_convention():
    arms = {a for _, a in r.LEADERBOARD}
    assert set(r.SEALED_R10) <= arms
    held_tags = {t for ts in r.SYSTEM_TAGS.values() for t in ts}
    for must in ("gemini", "ft-b", "06b-s0@20:hyb:ft-b", "cohere@20:hyb:ft-b"):
        assert must in held_tags
    for must in ("voyage", "voyage@20:hyb:ft-b", "jina-v3.5@20:hyb:ft-b", "gemini"):
        assert must in arms


def test_run_file_round_trip_orders_by_score(tmp_path):
    run = tmp_path / "run.trec"
    ms.write_run(run, {"q1": ["a", "b", "c"]}, tag="t")
    assert ms.read_run(run) == {"q1": ["a", "b", "c"]}
    run.write_text("q1 Q0 a 1 0.1 t\nq1 Q0 b 2 0.9 t\n", encoding="utf-8")
    assert ms.read_run(run) == {"q1": ["b", "a"]}


def test_load_split_finds_the_corpus_of_another_split(tmp_path):
    dev = tmp_path / "dev"
    r._wjl(dev / "questions.jsonl", [r.release_row(q(filing="f"), "dev")])
    r._wjl(dev / "corpus.jsonl", [{"page_id": "f_p1", "text": "1,234"}])
    r._wtext(dev / "qrels.txt", "q1 0 f_p1 1\n")
    got = ms.load_split(tmp_path, "dev")
    assert got["qrels"] == {"q1": {"f_p1": 1}} and "f_p1" in got["corpus"]
    assert got["qrels_extended"] is None
    an = tmp_path / "analyst" / "dev"
    r._wjl(an / "questions.jsonl", [{"id": "a1", "corpus_split": "dev", "gold": [["f_p1"]]}])
    r._wtext(an / "qrels.txt", "a1 0 f_p1 1\n")
    assert "f_p1" in ms.load_split(tmp_path / "analyst", "dev")["corpus"]


def test_download_asks_the_hub_for_a_dataset_repo(monkeypatch):
    seen = {}
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = lambda **kw: seen.update(kw) or "/tmp/x"
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert ms.download("org/makor-search", revision="v1.0.0", allow_patterns=["dev/*"]) == "/tmp/x"
    assert seen["repo_type"] == "dataset" and seen["revision"] == "v1.0.0"
    assert seen["allow_patterns"] == ["dev/*"]


def test_scorer_matches_sealed_run_per_question():
    rng = random.Random(0)
    pages = [f"f_p{i}" for i in range(40)]
    texts = {p: f"סך {rng.randint(1, 3)},{rng.randint(100, 999)} ו-{rng.randint(1, 99)}%"
             for p in pages}  # fmt: skip
    nums = {p: s.page_numbers(t) for p, t in texts.items()}
    ms_nums = {p: ms.page_numbers(t) for p, t in texts.items()}
    assert ms_nums == nums
    corpus = {p: {"text": t} for p, t in texts.items()}
    qs, run = [], {}
    for i in range(60):
        slots = [rng.sample(pages, rng.choice((1, 1, 2))) for _ in range(rng.choice((1, 2)))]
        vals = [rng.choice(list(nums[rng.choice(pages)]) or ["0"]) for _ in range(2)]
        qs.append({"id": str(i), "filing": "f", "gold": slots, "values": vals,
                   "statement": [False] * len(slots)})  # fmt: skip
        run[str(i)] = rng.sample(pages, rng.randint(0, 25))
    for qq in qs:
        a = s.per_question(run[qq["id"]], qq, nums)
        b = ms.per_question(run[qq["id"]], qq["gold"], qq["values"], ms_nums)
        for k in ("r@10", "r@20", "n_slots", "all@10", "ndcg@10", "mrr@10", "value@10",
                  "n_values"):  # fmt: skip
            assert a[k] == pytest.approx(b[k]), k
    got = ms.score(qs, run, corpus)
    V = s._vals(run, qs, nums)
    W = s.point(qs)
    for m in ("r@10", "r@20", "ndcg@10", "mrr@10", "all@10", "value@10"):
        assert got[m] == pytest.approx(float(s._ratio(V, m, W))), m


def test_released_questions_file_is_jsonl_with_canary(tmp_path):
    path = tmp_path / "questions.jsonl"
    r._wjl(path, [r.release_row(q(), "train"), r.release_row(q("q2"), "train")])
    rows = ms.load_questions(tmp_path)
    assert len(rows) == 2 and all(x["canary"] == r.CANARY for x in rows)
    assert json.loads(path.read_text("utf-8").splitlines()[0])["id"] == "q1"
