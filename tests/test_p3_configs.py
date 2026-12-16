"""Paper 3 (D89) training configs: a LoRA on the one base and its specialist are the same run
(data, steps, batch, seed, hyperparameters) except for the model and its own input format, and
a run that varies one thing (question set, seed, data size) differs from its base only there."""

import re
from pathlib import Path

import pytest
import yaml

P3 = Path(__file__).resolve().parents[1] / "configs" / "p3"
MODEL = {"name", "model", "revision", "specialist"}
PAIRS = [  # one-base LoRA, specialist, format keys that may differ
    ("text-search-4b", "text-search-qwen3-embedding-4b", {"query_instruction", "page_instruction"}),
    ("image-search-4b", "image-search-qwen3-vl-embedding-2b", set()),
    ("image-search-4b", "image-search-qwen3-vl-embedding-8b", set()),
    ("rerank-4b", "rerank-qwen3-reranker-4b", set()),
]
VARIANTS = [  # a run that varies one thing, its base run, the keys that may differ
    *[(f"{job}-set-{s}", base, {"set"}) for s in "bc"  # writer arms B and C (D92)
      for job, base in (("text-search-4b", "text-search-4b"), ("rerank-4b", "rerank-4b"),
                        ("image-search-4b", "image-search-4b-long"))],
    *[(f"image-search-{m}-acb{n}k", f"image-search-{m}-long", {"set", "epochs", "max_steps"})
      for m in ("4b", "qwen3-vl-embedding-8b") for n in (4, 8)],  # data curve, equal steps (D89)
    *[(f"text-search-4b-b{n}", "text-search-4b", {"set"}) for n in (560, 1100, 2000, 4000)],
    ("text-search-4b-b4000-1pass", "text-search-4b", {"set", "epochs"}),
    *[(f"image-search-{m}-distill", f"image-search-{m}-long", {"distill"})  # D89 item 8
      for m in ("4b", "qwen3-vl-embedding-2b", "qwen3-vl-embedding-8b")],
    ("rerank-4b-exits", "rerank-4b", {"exit_layers"}),  # D89 early-exit rerank
    ("rerank-4b-pagefirst", "rerank-4b", {"page_first"}),  # D89 page-first rerank test
]  # fmt: skip


def _load(name: str) -> dict:
    return yaml.safe_load((P3 / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("lora", "spec", "fmt"), PAIRS)
def test_pair_differs_only_in_model_and_format(lora, spec, fmt):
    a, b = _load(lora), _load(spec)
    la, lb = a.pop("lora"), b.pop("lora")
    del la["target_regex"], lb["target_regex"]  # module names differ by model family
    assert la == lb
    skip = MODEL | fmt
    assert {k: v for k, v in a.items() if k not in skip} == {
        k: v for k, v in b.items() if k not in skip
    }


def test_every_run_names_itself_and_pins_its_model():
    for name in sorted({n for p in PAIRS for n in p[:2]}):
        c = _load(name)
        assert c["name"] == name and c["kind"] in ("embed", "rerank", "image")
        assert re.fullmatch(r"[0-9a-f]{40}", c["revision"]), name  # a run is config + commit
        re.compile(c["lora"]["target_regex"])


@pytest.mark.parametrize(("variant", "base", "keys"), VARIANTS)
def test_variant_differs_from_its_base_only_in_declared_keys(variant, base, keys):
    a, b = _load(variant), _load(base)
    assert a["name"] == variant and keys <= set(a)
    skip = keys | {"name"}
    assert {k: v for k, v in a.items() if k not in skip} == {
        k: v for k, v in b.items() if k not in skip
    }


def test_the_image_curve_points_run_the_4_pass_step_count():
    for m in ("4b", "qwen3-vl-embedding-8b"):
        for n in (4, 8):
            assert _load(f"image-search-{m}-acb{n}k")["max_steps"] == 1140  # 2,234 q x 4 passes


def test_every_scoring_job_names_runs_that_exist():
    """A held-out scoring job (slim.eval.p3_heldout) ranks each arm with its own run's adapter."""
    jobs = sorted(P3.glob("eval-heldout-*.yaml"))
    assert jobs
    for f in jobs:
        job = yaml.safe_load(f.read_text(encoding="utf-8"))
        names = [a["name"] for a in job["arms"]]
        assert len(names) == len(set(names)), f.name
        for a in job["arms"]:
            cfg = P3.parents[1] / a["config"]
            assert cfg.exists(), f"{f.name}: {a['config']}"
            run = yaml.safe_load(cfg.read_text(encoding="utf-8"))["name"]
            if "adapter" in a:  # the trained arm carries its run's name
                assert a["adapter"] == f"data/processed/p3/{run}/adapter", f"{f.name}: {a['name']}"
                assert a["name"] == run, f"{f.name}: {a['name']}"
