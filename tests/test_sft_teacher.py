"""SFT teacher data (slim.train.sft_teacher): question conversion, the keep filter and its
report, the episode's thinking capture, rendering in the student's template, logprob packing."""

import csv
import json
from types import SimpleNamespace

import pytest

from slim.eval import harness as h
from slim.train import sft_teacher as s

PAGE = "acme_2024_FY_p7"
TEXT = {PAGE: "פרמיות ברוטו 3,952 ביטוח משנה 1,427", "acme_2024_FY_p8": "other"}
COMP = {"id": "c1", "writer": "w1", "report": "acme_2024_FY", "page": PAGE, "type": "computed",
        "question": "q", "cells": [{"value": "3,952"}, {"value": "1,427"}], "unit": "מיליוני ש\"ח",
        "gold": 2525.0, "direction_checked": True}  # fmt: skip
UNANS = COMP | {"id": "u1", "type": "unanswerable", "cells": [], "unit": "", "gold": None,
                "writer": "w2", "direction_checked": False}  # fmt: skip


def call(name, **args):
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"id": name, "type": "function", "function": fn}


def graded(q, final):
    """An episode record as generate writes it, graded by the harness scorer."""
    hq = s.as_harness(q)
    return {"id": q["id"], "type": q["type"], "writer": q["writer"], "messages": [],
            "grade": h.grade(hq, final, TEXT)}  # fmt: skip


def test_gold_unit_maps_writer_words_onto_the_scorer():
    assert s.gold_unit("percent") == s.gold_unit("אחוזים") == s.gold_unit("נקודות אחוז") == "%"
    assert s.gold_unit("million NIS") == 'מיליוני ש"ח'
    assert s.gold_unit("ש״ח") == 'ש"ח'
    assert s.gold_unit('אלפי ש"ח') == 'אלפי ש"ח'


def test_as_harness():
    q = s.as_harness(COMP)
    assert q["filing"] == "acme_2024_FY" and q["gold_pages"] == {7}
    assert h.number(q["answer"]) == 2525.0 and q["values"] == ["3,952", "1,427"]
    assert s.as_harness(UNANS)["answer"] == ""


def test_keep_uses_the_harness_grade():
    ok = graded(COMP, {"value": "2,525", "unit": 'מיליוני ש"ח', "pages": [7]})
    scaled = graded(COMP, {"value": "2525000", "unit": 'אלפי ש"ח', "pages": [7]})
    off = graded(COMP, {"value": "2600", "unit": 'מיליוני ש"ח', "pages": [7]})
    badcite = graded(COMP, {"value": "2525", "unit": 'מיליוני ש"ח', "pages": [8]})
    abstain = graded(UNANS, {"not_in_report": True})
    halluc = graded(UNANS, {"value": "5", "unit": "%", "pages": [7]})
    assert s.keep(ok) and s.keep(scaled) and not s.keep(off)
    assert s.keep(badcite) and not s.keep(badcite, require_cited_ok=True)
    assert s.keep(abstain) and s.keep(abstain, require_cited_ok=True) and not s.keep(halluc)
    late = abstain | {"rejected_answers": 1}
    assert s.keep(late) and not s.keep(late, drop_rejected_refusals=True)
    assert s.keep(abstain, drop_rejected_refusals=True)
    assert not s.keep({"id": "x", "failed": "HTTPError 400"})
    broken = ok | {"messages": [{"role": "assistant", "tool_calls": [
        {"function": {"name": "python", "arguments": "{not json"}}]}]}  # fmt: skip
    assert not s.keep(broken)


def test_keep_report_rates():
    qs = [COMP, COMP | {"id": "c2"}, UNANS, UNANS | {"id": "u2"}]
    recs = [graded(COMP, {"value": "2525", "unit": 'מיליוני ש"ח', "pages": [8]}),
            graded(UNANS, {"not_in_report": True}),
            {"id": "u2", "failed": "boom", "type": "unanswerable", "writer": "w2"}]  # fmt: skip
    rep, kept, number = s.keep_report(recs, qs)
    assert kept == number == ["c1", "u1"]
    rep_c, kept_c, number_c = s.keep_report(recs, qs, require_cited_ok=True)
    assert kept_c == ["u1"] and number_c == ["c1", "u1"]  # bad-cite c1 still scored
    assert rep_c["right_number_bad_cite"] == 1 and rep_c["kept_number_only"] == 2
    assert rep["all"] == {"asked": 4, "kept": 2, "rate": 0.5}
    assert rep["by_type"]["computed"]["kept"] == 1 and rep["by_writer"]["w2"]["asked"] == 2
    assert rep["direction_unchecked"] == {"asked": 2, "kept": 1, "rate": 0.5}
    assert rep["kept_if_cited_ok_required"] == 1  # c1 cited a page without the values
    assert rep["lost"] == {"missing": 1, "failed": 1}


def test_episode_keeps_thinking_out_of_the_conversation():
    """The model never sees its earlier thinking (as in the frozen harness); the record has it."""
    sent = []
    script = iter(
        [
            ([call("search", query="פרמיות")], "think one"),
            ([call("answer", value="2525", unit='מיליוני ש"ח', pages=[7])], "think two"),
        ]
    )

    def post(msgs, tools):
        sent.append(json.dumps(msgs, ensure_ascii=False))
        calls, think = next(script)
        return (
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"prompt_tokens": 1, "completion_tokens": 1, "reasoning": think},
        )

    rec = s.episode(COMP, post, lambda f, q, k: [(PAGE, 1.0)], TEXT, dict(TEXT))
    assert rec["grade"]["correct"] and rec["writer"] == "w1"
    assert not any("think one" in x for x in sent)
    asst = [m for m in rec["messages"] if m["role"] == "assistant"]
    assert [m["reasoning_content"] for m in asst] == ["think one", "think two"]


def test_target_turn_skips_errors_and_prose():
    msgs = [{"role": "assistant", "content": "hi"},
            {"role": "assistant", "tool_calls": [call("read_page", page=99)]},
            {"role": "tool", "content": "error: no such page\n[turns left: 3]"},
            {"role": "assistant", "tool_calls": [call("answer", value="1")]},
            {"role": "tool", "content": "answer not accepted: give the unit"},
            {"role": "assistant", "tool_calls": [call("search", query="x")]},
            {"role": "tool", "content": "page 1: x"}]  # fmt: skip
    assert [i for i in range(len(msgs)) if msgs[i]["role"] == "assistant"
            and s.target_turn(msgs, i)] == [5]  # fmt: skip
    assert s.target_turn(msgs, 1, "all") and not s.target_turn(msgs, 0, "all")


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3.5-4B tokenizer not in the local HF cache")


def test_render_in_the_student_template(tok):
    tools = s.tools_for_render()
    rec = {"id": "d", "messages": [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "", "reasoning_content": "THINK1",
         "tool_calls": [call("search", query="x")]},
        {"role": "tool", "tool_call_id": "search", "content": "page 3: y\n[turns left: 11]"},
        {"role": "assistant", "content": "", "reasoning_content": "THINK2",
         "tool_calls": [call("answer", not_in_report=True)]},
        {"role": "tool", "tool_call_id": "answer", "content": "accepted"}]}  # fmt: skip
    ex = s.turns(rec, tok, tools)
    assert [e["turn"] for e in ex] == [2, 4]
    first, second = ex
    assert first["prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert first["target"].startswith("THINK1\n</think>\n\n<tool_call>\n<function=search>")
    # turn 2 sees turn 1 as the harness sent it: no thinking, an empty think block
    assert "THINK1" not in second["prompt"]
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>" in second["prompt"]
    # the student's template writes a bool as Python does; the teacher's would write "true"
    assert "<parameter=not_in_report>\nTrue\n</parameter>" in second["target"]
    assert second["target"].endswith("</tool_call><|im_end|>")
    p, t = s.encode(tok, second)
    assert tok.decode(p + t) == second["prompt"] + second["target"]
    assert t[-1] == tok.convert_tokens_to_ids("<|im_end|>")


def test_pack_and_save(tmp_path):
    np = pytest.importorskip("numpy")
    # prompt of 3 tokens, target of 2; rows 0..2 unscored (start = 2), rows 3 and 4 scored
    flat = SimpleNamespace(start_indices=[0, 0, 0, 0, 3], end_indices=[0, 0, 0, 3, 6],
                           token_ids=[11, 12, 13, 21, 22, 99], logprobs=[-0.1, -2.5, -4.0,
                                                                         -0.5, -1.5, -9.0],
                           ranks=[1, 2, 3, 1, 2, 40])  # fmt: skip
    ids, lp, tlp, trank = s.pack(flat, [12, 99], start=2, k=2)
    assert ids.tolist() == [[11, 12], [21, 22]] and lp.dtype == np.float16
    assert trank.tolist() == [2, 40] and tlp[1] == pytest.approx(-9.0)
    with pytest.raises(ValueError):
        s.pack(flat, [12, 77], start=2, k=2)
    path = tmp_path / "part-0000.npz"
    a = (ids, lp, tlp, trank, np.asarray([12, 99], np.int32))
    s.save_shard(path, [{"id": "c1", "turn": 2, "prompt_len": 3, "prompt_sha": "x"}], [a])
    z = np.load(path)
    assert z["ids"].shape == (2, 2) and z["tgt"].tolist() == [12, 99]
    idx = [json.loads(x) for x in path.with_suffix(".index.jsonl").read_text().splitlines()]
    assert idx == [{"id": "c1", "turn": 2, "prompt_len": 3, "prompt_sha": "x", "offset": 0,
                    "rows": 2}]  # fmt: skip
    assert s.bytes_per_row(64) == 394


def test_shards_resume(tmp_path):
    hub = SimpleNamespace(push=lambda p: pushed.append(p.name))
    pushed = []
    sh = s.Shards(tmp_path, 2, hub)
    for i in range(3):
        sh.write({"id": f"q{i}"})
    sh.close()
    assert pushed == ["part-0000.jsonl", "part-0001.jsonl"]
    (tmp_path / "part-0001.jsonl").open("a").write('{"id": "cut')  # a line cut by a dead pod
    again = s.Shards(tmp_path, 2, hub)
    assert again.done == {"q0", "q1", "q2"} and again.i == 2


def test_stage_copies_only_pool_reports(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "stage"
    (src / "train_pages").mkdir(parents=True)
    (src / "train_vision" / "md").mkdir(parents=True)
    rows = [{"page_id": f"{r}_p1", "file": f"{r}.pdf", "heading": ""}
            for r in ("acme_2024_FY", "other_2024_FY")]  # fmt: skip
    with (src / "train_page_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["page_id", "file", "heading"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        (src / "train_pages" / f"{r['page_id']}.md").write_text("t", encoding="utf-8")
    (src / "train_context_lines.jsonl").write_text(
        "".join(json.dumps({"page_id": r["page_id"], "context": "c"}) + "\n" for r in rows)
    )
    monkeypatch.setattr(s, "pool", lambda cfg: [COMP])
    assert s.stage({}, dst, src) == 1
    assert [p.name for p in (dst / "pages").iterdir()] == ["acme_2024_FY_p1.md"]
    assert "other" not in (dst / "context_lines.jsonl").read_text()
    monkeypatch.setattr(s, "pool", lambda cfg: [COMP | {"report": "meitav_2024_FY"}])
    with pytest.raises(AssertionError):
        s.stage({}, dst, src)


def test_search_runs_over_the_stage_root_with_its_own_vectors(tmp_path):
    """frozen_search's Search(root=stage, vec_dir=...): the stage's pages, not the dev set's."""
    import numpy as np

    from slim.eval.search_report import Search

    (tmp_path / "pages").mkdir()
    rows = [("acme_2024_FY_p1", "פרמיות ברוטו 3,952"), ("acme_2024_FY_p2", "הוצאות הנהלה")]
    with (tmp_path / "page_labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "file", "heading"])
        for pid, t in rows:
            w.writerow([pid, "acme_2024_FY.pdf", ""])
            (tmp_path / "pages" / f"{pid}.md").write_text(t, encoding="utf-8")
    with (tmp_path / "context_lines.jsonl").open("w", encoding="utf-8") as f:
        for pid, _ in rows:
            f.write(json.dumps({"page_id": pid, "context": "acme"}) + "\n")
    vecs = tmp_path / "vectors"
    vecs.mkdir()
    (vecs / "ids.json").write_text(json.dumps([pid for pid, _ in rows]))
    np.save(vecs / "pages_ctx.npy", np.eye(2, 1024, dtype=np.float32))
    sr = Search(None, root=tmp_path, vec_dir=vecs)
    assert set(sr.pages) == {"acme_2024_FY"}
    assert sr.first_stage("acme_2024_FY", "פרמיות", np.eye(1, 1024, dtype=np.float32)[0])[0] == (
        "acme_2024_FY_p1"
    )
