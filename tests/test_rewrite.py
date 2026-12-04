"""Rewrite test (D83 point 4): job planning, metrics and closed-book scoring, CPU only."""

import random

import pytest

from slim.data import rewrite as rw
from slim.eval import rewrite_metrics as rm
from slim.eval import rewrite_score as rs

B = {"ratio": 3.0, "min_tokens": 600, "max_tokens": 12000, "chars_per_token": 2.4,
     "call_tokens": 1200}  # fmt: skip
REPORTS = {"phoenix_2025_FY": "הפניקס 2025"}


# --- config and planning


def test_configs_load_and_exclude_gamma():
    cfg = rw.load_cfg()
    assert rw.GAMMA not in cfg["reports"]
    assert set(cfg["reports"]) == {"phoenix_2025_FY", "phoenix_2026_Q1", "phoenixfin_2026_Q2"}
    for t in cfg["techniques"]:
        assert rw.load_cfg(t)["name"] == t
    runs = rw.load_cfg("test_runs")
    assert set(runs["runs"]) == {"raw", *cfg["techniques"]}


def test_gamma_refused():
    with pytest.raises(ValueError):
        rw.served_pages({"reports": {rw.GAMMA: "x"}, "pages": {"min_chars": 0}})


def test_budget_same_for_every_technique_and_clamped():
    assert rw.page_budget("א" * 2400, B) == 3000
    assert rw.page_budget("א" * 10, B) == 600
    assert rw.page_budget("א" * 10**6, B) == 12000
    assert rw.n_calls("א" * 2400, B) == 3


def test_prompts_format_with_every_placeholder():
    pages = {"phoenix_2025_FY_p3": 'סה"כ נכסים 197,940,010'}
    plans = {"phoenix_2025_FY_p3": {"summary": "s", "entities": ["א", "ב", "ג"],
                                    "strategies": ["שאל וענה"]}}  # fmt: skip
    for name in ("entigraph", "active_reading", "paraphrase_qa"):
        tech = rw.load_cfg(name)
        for j in rw.plan_jobs(tech, pages, REPORTS, B):
            assert "197,940,010" in j.user and "{report}" not in j.user and "{page}" not in j.user
        jobs = rw.text_jobs(tech, pages, REPORTS, B, plans, seed=0)
        assert len(jobs) == rw.n_calls(pages["phoenix_2025_FY_p3"], B)
        assert all("197,940,010" in j.user and "הפניקס 2025" in j.user for j in jobs)
        assert len({j.key("m") for j in jobs}) == len(jobs)  # distinct requests, distinct cache


def test_text_jobs_skip_pages_without_plan():
    tech = rw.load_cfg("entigraph")
    assert rw.text_jobs(tech, {"phoenix_2025_FY_p1": "x"}, REPORTS, B, {}, 0) == []


def test_entity_groups_seeded_and_shaped():
    tech = {"relations": {"triple_share": 0.5}}
    a = rw.entity_groups(["א", "ב", "ג", "ד"], 6, tech, random.Random(1))
    b = rw.entity_groups(["א", "ב", "ג", "ד"], 6, tech, random.Random(1))
    assert a == b and len(a) == 6
    assert sorted(len(g) for g in a) == [2, 2, 2, 3, 3, 3]
    assert all(len(set(g)) == len(g) for g in a)


def test_entity_groups_two_entities_only_pairs():
    tech = {"relations": {"triple_share": 0.5}}
    assert rw.entity_groups(["א", "ב"], 3, tech, random.Random(0)) == [["א", "ב"]] * 3


def test_parse_plan():
    assert rw.parse_plan('```json\n{"entities": ["א", " ", "ב"]}\n```', "entigraph") == {
        "entities": ["א", "ב"]
    }
    assert rw.parse_plan('{"strategies": ["x"]}', "active_reading") == {"strategies": ["x"]}
    assert rw.parse_plan("no json", "entigraph") is None
    assert rw.parse_plan('{"entities": "x"}', "entigraph") is None


def test_cost_estimate_batch_and_gpu():
    w = {"backend": "anthropic_batch", "thinking_headroom": 0, "price_in_per_mtok": 4.0,
         "price_out_per_mtok": 20.0, "batch_discount": 0.5}  # fmt: skip
    j = rw.Job("p", "text", "", "א" * 2_400_000, 1_000_000)
    assert rw.estimate_usd([j], w, 2.4) == pytest.approx((4.0 + 20.0) * 0.5)
    assert rw.estimate_usd([j], {"backend": "openai_compat"}, 2.4) == 0.0


# --- metrics


def test_page_facts_drop_years_dates_markers():
    facts = rm.page_facts("ליום 31.12.2025 בשנת 2025 באור 5: 1,234 ו-18.4% ושוב 1,234")
    assert [f.value for f in facts] == [1234, 18.4]


def test_coverage_counts_exact_mentions():
    page = "התחייבויות 112,964,442 נכסים 197,940,010 תשואה 15.12%"
    assert rm.coverage(page, ["כ-113 מיליארד", "תשואה של 15.12%", "112,964,442 אלפי"]) == (2, 3)
    assert rm.coverage(page, []) == (0, 3)


def test_number_match_and_drop_rate():
    recs = [{"text": "1 2 3", "bad_numbers": [], "kept": True},
            {"text": "4 5", "bad_numbers": ["5"], "kept": False}]  # fmt: skip
    m = rm.number_match(recs, {})
    assert m["number_match"] == pytest.approx(4 / 5)
    assert m["drop_rate"] == pytest.approx(0.5)


def test_variety_identical_vs_distinct():
    same = rm.variety({"p": ["א ב ג ד ה", "א ב ג ד ה"]}, {})
    diff = rm.variety({"p": ["א ב ג ד ה", "ו ז ח ט י"]}, {})
    assert same["pairwise_jaccard4"] == 1.0 and diff["pairwise_jaccard4"] == 0.0
    assert diff["distinct4"] == 1.0 and same["distinct4"] == 0.5


def test_copy_rate():
    src = "א ב ג ד ה ו ז ח ט"
    v = rm.variety({"p": [src, "י כ ל מ נ ס ע פ צ"]}, {"p": src})
    assert v["copy_rate8"] == pytest.approx(0.5)


def test_cost_per_page():
    w = {"backend": "anthropic_batch", "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0,
         "batch_discount": 0.5}  # fmt: skip
    c = rm.cost(w, 1_000_000, 1_000_000, 0, 10)
    assert c["usd"] == pytest.approx(12.0) and c["usd_per_page"] == pytest.approx(1.2)
    g = rm.cost({"backend": "openai_compat", "gpu_usd_per_hr": 2.0}, 0, 0, 1800, 4)
    assert g["usd"] == pytest.approx(1.0) and g["usd_per_page"] == pytest.approx(0.25)


def test_match_tokens_per_page_minimum():
    by = {"a": {"p": ["xx", "xxx", "x"], "q": ["xxxx"]},
          "b": {"p": ["xxxx", "x"], "q": ["xx", "xx", "xx"]},
          "c": {"p": ["xxx xxx"]}}  # fmt: skip
    m = rm.match_tokens(by)
    assert set(m["a"]) == {"p"}  # q missing from c: left out everywhere
    assert m["a"]["p"] == ["xx", "xxx"] and m["b"]["p"] == ["xxxx", "x"]
    assert m["c"]["p"] == ["xxx"]  # cut at the word boundary to stay within 5


def test_match_tokens_equal_totals():
    by = {"a": {"p": ["w " * 50, "w " * 50]}, "b": {"p": ["v " * 70]}}
    m = rm.match_tokens(by)
    tot = {t: sum(map(len, m[t]["p"])) for t in m}
    assert tot["a"] <= 140 and tot["b"] == 140 and tot["a"] >= 138


# --- closed-book scoring


DEV_CSV = (
    "id,file,question,page_1,table_1,row_1,column_1,value_1,unit_1,page_2,table_2,row_2,"
    "column_2,value_2,unit_2,formula,answer,unit,type,verified,notes\n"
    '1,phoenix_2025_FY.pdf,ש1,336,ט,התחייבויות,2025,112964442,"אלפי ש""ח",337,ט2,הכנסות,2025,'
    '9801698,"אלפי ש""ח",f,11.52,יחס,computed,y,\n'
    "2,phoenix_2025_FY.pdf,ש2,,,,,,,,,,,,,,not in the report,,unanswerable,y,\n"
    '3,phoenix_2026_Q2.pdf,ש3,38,ט,הון,2026,5,"אלפי ש""ח",,,,,,,f,1.0,%,computed,y,\n'
)
_SLOTS = ",".join(
    f"file_{k},page_{k},table_{k},row_{k},column_{k},value_{k},unit_{k}" for k in range(1, 6)
)
CROSS_CSV = (
    f"id,files,question,{_SLOTS},formula,answer,unit,type,segment,verified,notes\n"
    'X1,f,ש,alt_2025_FY.pdf,1,ט,ר,ע,7,"אלפי ש""ח",phoenix_2025_FY.pdf,337|338,ט2,הכנסות,2025,'
    '9801698,"אלפי ש""ח"' + ",,,,,,," * 3 + ",f,a,u,max,s,y,\n"
)


@pytest.fixture
def items(tmp_path):
    dev, cross = tmp_path / "dev.csv", tmp_path / "cross.csv"
    dev.write_text(DEV_CSV, "utf-8")
    cross.write_text(CROSS_CSV, "utf-8")
    return rs.build_items(REPORTS, dev, cross)


def test_items_dev_only_dedup_and_no_gamma(items):
    cells = [i for i in items if i["kind"] == "cell"]
    qs = [i for i in items if i["kind"] == "question"]
    assert sorted(c["gold"] for c in cells) == [9801698, 112964442]  # shared cell counted once
    assert next(c for c in cells if c["gold"] == 9801698)["sources"] == ["1", "X1"]
    assert [q["id"] for q in qs] == ["q1"]  # unanswerable and Phoenix Gamma left out
    assert all(i["report"] == "phoenix_2025_FY" for i in items)
    assert {i["cluster"] for i in items} == {"v:112964442.0", "v:9801698.0", "q:q1"}


def test_prompt_has_shots_and_ends_open(items):
    p = rs.prompt(items[0])
    assert p.count("ערך:") == 3 and p.endswith("ערך:")
    assert "הפניקס 2025" in p and "112964442" not in p


@pytest.mark.parametrize(
    "completion,right",
    [(" 112,964,442\n", True), (" 112964442 אלפי ש\"ח", True), (" 112.96 מיליארד", True),
     (" 112,000,000", False), (" לא ידוע", False), ("", False), ("\n112,964,442", True),
     (" אחר\n112,964,442", False),
     (" 113 מיליארד", True)],
)  # fmt: skip
def test_grade(items, completion, right):
    cell = next(i for i in items if i.get("gold") == 112964442)
    assert rs.grade(completion, cell) is right


def test_grade_ratio_question(items):
    q = next(i for i in items if i["kind"] == "question")
    assert rs.grade(" 11.52", q) and rs.grade(" 11.4", q) is False


def test_score_paired_vs_raw(items):
    gens = []
    for it in items:
        gens.append({"id": it["id"], "arm": "raw", "completion": " 0"})
        gens.append({"id": it["id"], "arm": "entigraph", "completion": f" {it['gold']}"})
    res = rs.score(items, gens, {"n_boot": 200, "seed": 0})
    assert res["arms"]["raw"]["all"]["mean"] == 0.0
    assert res["arms"]["entigraph"]["all"]["mean"] == 1.0
    d = res["vs_raw"]["entigraph"]["cell"]
    assert d["mean"] == 1.0 and d["n"] == 2 and d["clusters"] == 2
    assert res["vs_raw"]["entigraph"]["dev"]["n"] == 3  # the real dev items, own subset


def test_score_needs_raw_arm(items):
    with pytest.raises(ValueError):
        rs.score(
            items, [{"id": items[0]["id"], "arm": "x", "completion": ""}], {"n_boot": 1, "seed": 0}
        )


# --- table items generated from the dev reports' tables

TABLE_MD = """כותרת העמוד אלפי ש"ח
|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| בינואר 1 ליום | בדצמבר 31 ליום | בדצמבר 31 ליום |  | מאוחדים על המצב הכספי |
|  2024 |  2024 |  2025 | באור |  |
|  19,303,547 |  17,724,306 |  23,265,946 | 5 | מזומנים ושווי מזומנים |
|  ( 8,132 ) |  ( 226,800 ) |  1,000 |  | הוצאות נטו מחוזי ביטוח |
|  1 |  2 |  3 |  | סעיף קטן מאוד |
|  500 |  600 |  700 |  | סך הכל |
|  111 |  222 |  333 |  | נכסים אחרים בקבוצה |
|  444 |  555 |  666 |  | נכסים אחרים בקבוצה |
"""


@pytest.mark.parametrize(
    "header,period",
    [("מבוקר - 2025 - בדצמבר 31 ביום שהסתיימה לשנה", "לשנה שהסתיימה ביום 31 בדצמבר 2025"),
     ("אלפי ש\"ח - 2026 - במרס 31 ביום שהסתיימו חודשים שלושה לתקופה של",
      "לתקופה של שלושה חודשים שהסתיימה ביום 31 במרס 2026"),
     ("בדצמבר 31 ליום 2024", "ליום 31 בדצמבר 2024"),
     ("1-12/2025", "לשנה שהסתיימה ביום 31 בדצמבר 2025"),
     ("במיליוני ש\"ח - 4-6/2026", "לתקופה של שלושה חודשים שהסתיימה ביום 30 ביוני 2026"),
     ("1-6/2026", "לתקופה של שישה חודשים שהסתיימה ביום 30 ביוני 2026"),
     ("1-9/2025", "לתקופה של תשעה חודשים שהסתיימה ביום 30 בספטמבר 2025"),
     ("2025", None), ("1-5/2025", None), ("בדצמבר 31 2025 2024 ליום", None),
     ("בדצמבר 31 2025", None), ("באור", None)],
)  # fmt: skip
def test_column_period(header, period):
    assert rs.column_period(header) == period


@pytest.mark.parametrize(
    "cell,val",
    [("19,303,547", (19303547, 1)), ("( 8,132 )", (8132, -1)), ("(8,132)", (8132, -1)),
     ("-12.5", (12.5, -1)), ("12.5%", (12.5, 1)), ("א' 5", None), ("-", None), ("", None),
     ("12,34", None)],
)  # fmt: skip
def test_cell_value(cell, val):
    assert rs.cell_value(cell) == val


def test_page_table_cells_rules():
    cells = rs.page_table_cells(TABLE_MD)
    got = {(c["row"], c["column"], c["gold"], c["sign"]) for c in cells}
    assert ("מזומנים ושווי מזומנים", "ליום 31 בדצמבר 2025", 23265946, 1) in got
    assert ("מזומנים ושווי מזומנים", "ליום 1 בינואר 2024", 19303547, 1) in got
    assert ("הוצאות נטו מחוזי ביטוח", "ליום 31 בדצמבר 2024", 226800, -1) in got
    rows = {c["row"] for c in cells}
    assert "סעיף קטן מאוד" not in rows  # one-digit values skipped
    assert "סך הכל" not in rows  # generic label
    assert "נכסים אחרים בקבוצה" not in rows  # label twice in the table
    assert all(c["gold"] != 5 for c in cells)  # note column skipped
    assert {c["unit"] for c in cells} == {'אלפי ש"ח'}  # unit from the text above the table


def test_page_table_cells_needs_unit_and_header():
    no_unit = TABLE_MD.replace('אלפי ש"ח', "")
    assert rs.page_table_cells(no_unit) == []
    no_head = "\n".join(line for line in TABLE_MD.split("\n")[:1] + TABLE_MD.split("\n")[5:])
    assert rs.page_table_cells(no_head) == []


def test_table_items_dedupe_ambiguous_and_seeded(tmp_path, monkeypatch):
    pages = tmp_path / "pages"
    pages.mkdir()
    other = TABLE_MD.replace("23,265,946", "99,999,999")  # same key, other value: ambiguous
    (pages / "phoenix_2025_FY_p1.md").write_text(TABLE_MD, "utf-8")
    (pages / "phoenix_2025_FY_p2.md").write_text(TABLE_MD, "utf-8")  # repeats p1: dedupe
    (pages / "phoenix_2025_FY_p3.md").write_text(other, "utf-8")
    (pages / "phoenix_2026_Q2_p1.md").write_text(TABLE_MD, "utf-8")  # Phoenix Gamma
    rows = ["page_id,file,company,period,report_type,page,kind,has_table,heading"]
    for pid in ("phoenix_2025_FY_p1", "phoenix_2025_FY_p2", "phoenix_2025_FY_p3",
                "phoenix_2026_Q2_p1"):  # fmt: skip
        stem, page = pid.rsplit("_p", 1)
        rows.append(f"{pid},{stem}.pdf,x,y,z,{page},table,1,h")
    labels = tmp_path / "labels.csv"
    labels.write_text("\n".join(rows) + "\n", "utf-8")
    monkeypatch.setattr(rs, "PAGES", pages)
    monkeypatch.setattr(rs, "LABELS", labels)
    cfg = {"target": 100, "per_page": 100, "seed": 0}
    items = rs.table_items(REPORTS, cfg)
    assert items and all(i["report"] == "phoenix_2025_FY" and i["page"] == 1 for i in items)
    assert len({i["gold"] for i in items}) == len(items)  # one item per value
    assert all(i["cluster"] == f"v:{i['gold']}" for i in items)
    assert all(i["gold"] not in (23265946, 99999999) for i in items)
    assert len({(i["row"], i["column"]) for i in items}) == len(items)
    assert items == rs.table_items(REPORTS, cfg)
    small = rs.table_items(REPORTS, {"target": 3, "per_page": 100, "seed": 0})
    assert len(small) == 3 and all(i["kind"] == "table" for i in small)
    last = rs.prompt(small[0]).split("\n\n")[-1]
    assert "טבלה:" not in last and last.endswith("ערך:")
    excl = frozenset(i["gold"] for i in items)
    assert rs.table_items(REPORTS, cfg, excl) == []


@pytest.mark.parametrize(
    "label,bad",
    [("מזומנים ושווי מזומנים", False), ("הוצאות נטו מחוזי ביטוח", False),
     ('סה"כ נכסים פיננסיים', False), ("רווח (הפסד) כולל אחר", False),
     ("2 מכשירי הון רובד", True), ("פריטי רווח כולל אחר: רווח לתקופה", True),
     ("רווח (הפסד כולל", True), ("ם ינכסים", True), ("םינכס שווי", True),
     ("הכנסות מדמי ניהול ב", True), ("שווי הוגן נכסים פיננסים שאינם", False),
     ("נכסי מיסים נדחים Deferred", True), ("א ב ג ד ה ו ז ח ט י כ", True)],
)  # fmt: skip
def test_garbled(label, bad):
    assert rs.garbled(label) is bad


def test_same_value_twice_in_a_table_kept_once(tmp_path, monkeypatch):
    md = TABLE_MD.replace("|  111 |  222 |  333 |  | נכסים אחרים בקבוצה |",
                          "|  111 |  222 |  23,265,946 |  | נכסים לא שוטפים |")  # fmt: skip
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "phoenix_2025_FY_p1.md").write_text(md, "utf-8")
    labels = tmp_path / "labels.csv"
    head = "page_id,file,company,period,report_type,page,kind,has_table,heading\n"
    labels.write_text(head + "phoenix_2025_FY_p1,phoenix_2025_FY.pdf,x,y,z,1,table,1,h\n", "utf-8")
    monkeypatch.setattr(rs, "PAGES", pages)
    monkeypatch.setattr(rs, "LABELS", labels)
    items = rs.table_items(REPORTS, {"target": 100, "per_page": 100, "seed": 0})
    assert [i["row"] for i in items if i["gold"] == 23265946] == ["מזומנים ושווי מזומנים"]


def test_paraphrase_styles_spread_across_one_call_pages():
    tech = rw.load_cfg("paraphrase_qa")
    pages = {f"phoenix_2025_FY_p{i}": "x" for i in range(200)}  # one call each
    jobs = rw.text_jobs(tech, pages, REPORTS, B, {}, seed=0)
    assert len(jobs) == 200 and {j.meta["style"] for j in jobs} == {0, 1, 2, 3}
    one = {"phoenix_2025_FY_p1": "x"}
    four = rw.text_jobs(tech, one, REPORTS, B, {}, 0, {"phoenix_2025_FY_p1": 4})
    assert sorted(j.meta["style"] for j in four) == [0, 1, 2, 3]  # all styles, any start


def test_spend_stop_per_key_and_total(tmp_path):
    import json

    cfg = rw.load_cfg()["writers"]["opus"]
    w = rw.AnthropicBatch("opus", cfg, tmp_path)
    jobs = [rw.Job(f"p{i}", "text", "", "x", 1200) for i in range(1000)]
    assert w.allowed(jobs) == 1000  # no ledger: no stop
    w.ledger, w.key_env, w.stop_key, w.stop_total = tmp_path / "s.json", "K2", 95.0, 190.0
    led = {"K2": {"calls": 3000, "tokens_in": 0, "tokens_out": 0, "usd": 90.0, "batches": []}}
    w.ledger.write_text(json.dumps(led))
    assert w.allowed(jobs) == int(5 / (0.03 * 1.1))  # $5 left on K2 at $0.033 a call
    w.key_env = "K1"
    led["K1"] = {"calls": 3000, "tokens_in": 0, "tokens_out": 0, "usd": 99.0, "batches": []}
    w.ledger.write_text(json.dumps(led))
    assert w.allowed(jobs) == 0  # all keys at $189 of $190


def _rec(page: int, style: int, kept: bool = True) -> dict:
    return {"page_id": f"phoenix_2025_FY_p{page}", "style": style, "kept": kept}


def test_trim_covers_every_page_first_then_fills_to_the_target():
    # pages 1-3: p1 has one kept rewrite (style 2); p2 has three (styles 0, 1, 2), one dropped
    recs = [_rec(1, 2), _rec(2, 0), _rec(2, 1), _rec(2, 2), _rec(2, 3, False), _rec(3, 1),
            _rec(3, 2)]  # fmt: skip
    tokens = [100] * len(recs)
    one_each = rw.trim(recs, tokens, 300, seed=0)
    assert sorted(recs[i]["page_id"] for i in one_each) == [f"phoenix_2025_FY_p{n}" for n in "123"]
    assert all(recs[i]["kept"] for i in one_each)
    assert rw.trim(recs, tokens, 399, seed=0) == one_each  # the next one does not fit
    more = rw.trim(recs, tokens, 500, seed=0)
    assert more[:3] == one_each and len(more) == 5 and len(set(more)) == 5
    assert rw.trim(recs, tokens, 10**6, seed=0)[:3] == one_each  # all 6 kept ones, same start
    assert len(rw.trim(recs, tokens, 10**6, seed=0)) == 6
    assert rw.trim(recs, tokens, 500, seed=0) == more  # seeded
    with pytest.raises(ValueError):
        rw.trim(recs, tokens, 299, seed=0)  # one per page already over the target


def test_trim_prefers_a_style_the_neighbouring_pages_did_not_take():
    # p1 and p3 have one kept rewrite each (styles 0 and 1); p2 may take 0, 1 or 3
    recs = [_rec(1, 0), _rec(2, 0), _rec(2, 1), _rec(2, 3), _rec(3, 1)]
    for seed in range(20):
        picked = rw.trim(recs, [100] * 5, 300, seed)
        assert {recs[i]["style"] for i in picked if recs[i]["page_id"].endswith("_p2")} == {3}
    # no free style: any of the page's kept rewrites
    recs = [_rec(1, 0), _rec(2, 0), _rec(2, 1), _rec(3, 1)]
    assert len(rw.trim(recs, [100] * 4, 300, seed=0)) == 3
