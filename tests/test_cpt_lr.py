"""LR-sweep scoring (src/slim/eval/cpt_lr.py): paired bootstrap, eval-point lookup, tool-call
format counts. CPU only, no model."""

import json

import pytest

from slim.eval.cpt_lr import eval_losses, heldout_pool, paired_boot, tool_stats


def test_paired_boot():
    r = paired_boot([1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5, 4.5])
    assert r["mean"] == pytest.approx(0.5) and r["lo"] == pytest.approx(0.5) and r["n"] == 4
    r = paired_boot([0.0] * 50 + [1.0] * 50, [1.0] * 50 + [0.0] * 50)
    assert r["lo"] < 0 < r["hi"]
    with pytest.raises(ValueError):
        paired_boot([1.0], [1.0, 2.0])


def test_eval_losses_and_pool(tmp_path):
    p = tmp_path / "eval.jsonl"
    rows = [
        {"tag": "pass0", "set": "heldout_a", "losses": [1.0]},
        {"tag": "pass0", "set": "heldout_b", "losses": [2.0, 3.0]},
        {"tag": "pass0", "set": "phoenix_dev", "losses": [9.0]},
        {"tag": "pass2", "set": "heldout_a", "losses": [5.0]},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    l0 = eval_losses(p, "pass0")
    assert heldout_pool(l0) == [1.0, 2.0, 3.0] and l0["phoenix_dev"] == [9.0]
    assert eval_losses(p, "pass2") == {"heldout_a": [5.0]}


def test_tool_stats():
    call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search"}}]}
    plain = {"role": "assistant", "content": "<tool_call>broken"}
    recs = [
        {"messages": [call, {"role": "tool"}, call], "final": {"value": 1},
         "grade": {"correct": True},
         "tool_calls": [{"name": "search", "args": {}}, {"name": "answer", "args": {}}]},
        {"messages": [plain, call], "final": None, "grade": {"correct": False},
         "tool_calls": [{"name": "serch", "args": None}]},
    ]  # fmt: skip
    s = tool_stats(recs)
    assert s["turns"] == 4 and s["turns_with_call"] == 0.75
    assert s["bad_json"] == 1 and s["unknown_tool"] == 1
    assert s["answered"] == 0.5 and s["accuracy"] == 0.5
