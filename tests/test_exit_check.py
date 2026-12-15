"""D89 early-exit rerank, dev check: the gate and the serving rule (slim.eval.exit_check)."""

from pathlib import Path

import yaml

from slim.eval import exit_check as ec

ROOT = Path(__file__).parents[1]


def test_an_exit_passes_only_if_both_cutoffs_clear_the_bar():
    d = {5: (-0.016, (-0.06, 0.03)), 10: (-0.011, (-0.05, 0.01))}  # 3 and 2 of 190 gold pages
    assert ec.verdict(d, -0.02) == {"passes": True, "non_inferior": False}
    assert not ec.verdict(d | {10: (-0.021, (-0.05, 0.01))}, -0.02)["passes"]  # 4 pages
    assert not ec.verdict(d | {5: (-0.021, (-0.05, 0.01))}, -0.02)["passes"]
    ok = {5: (0.0, (-0.02, 0.02)), 10: (0.005, (-0.016, 0.02))}
    assert ec.verdict(ok, -0.02) == {"passes": True, "non_inferior": True}
    # a CI that clears the bar does not rescue a point estimate below it
    assert ec.verdict({5: (-0.03, (-0.02, 0.0)), 10: (0.0, (0.0, 0.0))}, -0.02) == {
        "passes": False, "non_inferior": False}  # fmt: skip


def test_the_first_passing_exit_is_served():
    order = ["exit16", "exit24"]
    assert ec.served(order, {"exit16": True, "exit24": True}) == "exit16"
    assert ec.served(order, {"exit16": False, "exit24": True}) == "exit24"
    assert ec.served(order, {"exit16": False, "exit24": False}) is None


def test_the_job_reads_the_trained_exits_against_the_full_depth_adapter():
    job = yaml.safe_load((ROOT / "configs/p3/exit-check.yaml").read_text("utf-8"))
    arms = {a["name"]: a for a in job["arms"]}
    cfg = {n: yaml.safe_load((ROOT / a["config"]).read_text("utf-8")) for n, a in arms.items()}
    ref = arms[job["reference"]]
    assert "exit_layer" not in ref and not {"exit_layer", "exit_layers"} & set(cfg["full"])
    assert job["bar"] == -0.02 and job["serve"] == ["exit16", "exit24"]  # lowest exit first
    for n in job["serve"]:  # an exit the adapter was trained for, read from that adapter
        assert arms[n]["exit_layer"] in cfg[n]["exit_layers"]
        assert arms[n]["adapter"] == f"data/processed/p3/{cfg[n]['name']}/adapter"
    assert [arms[n]["exit_layer"] for n in job["serve"]] == cfg["exit16"]["exit_layers"]
    for n, at in (("full-at16", 16), ("full-at24", 24)):  # controls: the reference, cut
        assert (arms[n]["adapter"], arms[n]["config"]) == (ref["adapter"], ref["config"])
        assert arms[n]["exit_layer"] == at
    assert len(arms) == len(job["arms"])  # names are file names: no duplicates
