"""CPU tests for the served early-exit rerank (D89 rerank-cost test 3): slim.serve.earlyexit, the
replay's variant handling and the serving configs."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from slim.serve import earlyexit as ee
from slim.serve import replay as rp
from slim.serve import sched

ROOT = Path(__file__).parents[1]
EXIT = {"exit": {"lora": "one-rerank", "layer": 16}}


def test_patch_source_swaps_the_one_eager_switch():
    src = (
        "def execute_model(self):\n"
        "    skip_compiled = False\n"
        "    if enc:\n"
        "        skip_compiled = True\n"
    )
    out = ee.patch_source(src)
    assert "    skip_compiled = self._makor_exit_step\n" in out and "= False" not in out
    compile(out, "x", "exec")
    for bad in (src.replace("skip_compiled = False", "pass"), src + "    skip_compiled = False\n"):
        with pytest.raises(RuntimeError):  # a vLLM whose execute_model reads differently
            ee.patch_source(bad)


def test_a_step_is_all_early_exit_or_none():
    assert ee.step_kind(["a", "b"], {"a", "b", "c"}) is True
    assert ee.step_kind(["a", "b"], {"c"}) is False and ee.step_kind([], {"a"}) is False
    with pytest.raises(RuntimeError, match="mixed"):
        ee.step_kind(["a", "b"], {"a"})


def test_exit_layer_must_be_inside_the_model():
    assert ee.exit_layer({"layer": 16}, 32) == 16 and ee.exit_layer({"layer": 32}, 32) == 32
    for n in (0, 33):
        with pytest.raises(ValueError):
            ee.exit_layer({"layer": n}, 32)


def test_plugin_is_off_without_its_switch(monkeypatch):
    monkeypatch.delenv(ee.ENV, raising=False)
    assert not ee.enabled()
    ee.register()  # returns before importing vLLM (not installed here)


def _runner(cfg=EXIT):
    lm = NS(layers=[None] * 32, end_layer=32)
    return NS(vllm_config=NS(additional_config={"makor_sched": cfg}), _makor_exit_step=False,
              model=NS(language_model=NS(model=lm))), lm  # fmt: skip


def _step(new=(), scheduled=(), finished=()):
    reqs = [NS(req_id=i, lora_request=NS(lora_name=n) if n else None,
               sampling_params=NS(extra_args=x)) for i, n, x in new]  # fmt: skip
    return NS(scheduled_new_reqs=reqs, num_scheduled_tokens=dict.fromkeys(scheduled, 7),
              finished_req_ids=set(finished))  # fmt: skip


def test_an_early_exit_step_runs_cut_and_eager_and_is_put_back():
    seen = []

    def exec0(self, so, it, dummy, **kw):
        seen.append((self.model.language_model.model.end_layer, self._makor_exit_step, kw))
        return "out"

    run, (r, lm) = ee.wrap(exec0), _runner()
    new = [("p1", "one-rerank", None), ("p2", "one-rerank", None), ("a1", "one-agent", None),
           ("c1", None, {sched.EXIT_FLAG: True})]  # fmt: skip
    assert run(r, _step(new, ["p1", "p2", "c1"])) == "out"  # reranks + the flagged canary
    assert seen[-1][:2] == (16, True) and (lm.end_layer, r._makor_exit_step) == (32, False)
    run(r, _step((), ["a1"]), None, False, is_profile=True)  # an agent step: full depth, compiled
    assert seen[-1] == (32, False, {"is_profile": True})
    run(r, _step((), ["p2"]))  # a later chunk of a known request: still an early-exit step
    assert seen[-1][:2] == (16, True)
    with pytest.raises(RuntimeError, match="mixed"):  # never cut a full-depth request
        run(r, _step((), ["p1", "a1"]))
    assert len(seen) == 3 and (lm.end_layer, r._makor_exit_step) == (32, False)
    run(r, _step((), ["p1"], finished=["p1"]))  # a finished id is forgotten (ids are reused)
    assert seen[-1][:2] == (32, False)


def test_the_cut_is_undone_when_the_step_fails_and_skipped_without_the_setting():
    def boom(self, so, it, dummy, **kw):
        raise ValueError("oom")

    r, lm = _runner()
    with pytest.raises(ValueError):
        ee.wrap(boom)(r, _step([("p1", "one-rerank", None)], ["p1"]))
    assert (lm.end_layer, r._makor_exit_step) == (32, False)
    seen = []
    r, lm = _runner(cfg={"mode": "base"})  # no exit setting: vLLM's own path, nothing tracked
    ee.wrap(lambda self, *a, **kw: seen.append(lm.end_layer))(
        r, _step([("p1", "one-rerank", None)], ["p1"])
    )
    assert seen == [32] and "_makor_exit_ids" not in r.__dict__
    r, lm = _runner()  # vLLM's warm-up and profiling runs are never cut
    ee.wrap(lambda self, *a, **kw: seen.append(lm.end_layer))(r, _step(), None, True)
    assert seen == [32, 32]


def test_pair_score_needs_both_tokens_for_the_logit():
    lp = {7: NS(logprob=-0.5), 9: NS(logprob=-3.0), 4: NS(logprob=-2.0)}
    assert rp.pair_score(lp, 7, 9, logit=True) == 2.5
    assert rp.pair_score(lp, 7, 9) == pytest.approx(1 / (1 + math.exp(-2.5)))
    # the timed path: a token outside the returned ones counts as very unlikely
    assert rp.pair_score({7: lp[7]}, 7, 9) == 1.0
    with pytest.warns(RuntimeWarning, match="overflow"):
        assert rp.pair_score({9: lp[9]}, 7, 9) == 0.0
    with pytest.raises(KeyError):  # the pairs path never ranks by a filled-in value
        rp.pair_score({7: lp[7], 4: lp[4]}, 7, 9, logit=True)


def test_exit_canary_rule():
    assert rp.exit_check(16, 32, 0.61, 0.999) and not rp.exit_check(16, 32, 0.9999, 0.999)
    # the control at full depth: the eager step must reproduce the normal one
    assert rp.exit_check(32, 32, 0.99999, 0.999) and not rp.exit_check(32, 32, 0.98, 0.999)


@pytest.mark.parametrize("name", ["exit-l40s", "exit-smoke-l40s"])
def test_exit_variants_change_only_the_rerank_path(name, tmp_path):
    cfg = yaml.safe_load((ROOT / f"configs/serving/{name}.yaml").read_text("utf-8"))
    fix = yaml.safe_load((ROOT / "configs/serving/fix-l40s.yaml").read_text("utf-8"))
    assert cfg["setups"] == {"C": fix["setups"]["C"]} and cfg["jobs"] == {"C": fix["jobs"]["C"]}
    assert cfg["grid"]["f4k"] == fix["grid"]["f4k"]  # the frozen reference, untouched
    same = ("trace", "trace_sha256", "half", "seed", "warmup_requests", "concurrency", "sampling")
    assert all(cfg[k] == fix[k] for k in same) and cfg["half"] == "T"
    base = rp.Setup(cfg, "C", tmp_path, "f4k").engines["one"].spec
    assert rp.exit_cfg(base["kw"]) is None
    train = yaml.safe_load((ROOT / "configs/p3/rerank-4b-exits.yaml").read_text("utf-8"))
    fmt = yaml.safe_load((ROOT / cfg["jobs"]["C"]["rerank"]).read_text("utf-8"))
    assert {k: v for k, v in train.items() if k not in ("name", "exit_layers")} == {
        k: v for k, v in fmt.items() if k != "name"
    }  # the swapped adapter reads the same inputs
    for v, layer in (("tdm", 32), ("exit16", 16), ("exit24", 24)):
        s = rp.Setup(cfg, "C", tmp_path, v)
        e = s.engines["one"].spec
        assert rp.exit_cfg(e["kw"]) == {"lora": "one-rerank", "layer": layer}
        assert "loras" not in e["kw"] and e["kw"]["scheduler_cls"].endswith("MakorAsyncScheduler")
        kw = {k: x for k, x in e["kw"].items()
              if k not in ("scheduler_cls", "additional_config", "async_scheduling")}  # fmt: skip
        assert kw == base["kw"] and e["kw"]["async_scheduling"] is True
        assert e["kw"]["additional_config"]["makor_sched"]["mode"] == "base"
        rest = {j: a for j, a in e["loras"].items() if j != "rerank"}
        assert rest == {j: a for j, a in base["loras"].items() if j != "rerank"}
        if v == "tdm":  # the control keeps the full-depth adapter
            assert e["loras"] == base["loras"]
        else:
            assert e["loras"]["rerank"] == {"path": f"data/processed/p3/{train['name']}/adapter"}
            assert layer in train["exit_layers"]
        assert s.prio("agent") == s.prio("rerank") == 0  # fcfs, as f4k
    assert cfg["setups"]["C"]["engines"]["one"]["loras"]["rerank"] == base["loras"]["rerank"]
