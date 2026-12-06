"""Paper 3 (D89) training configs: a LoRA on the one base and its specialist are the same run
(data, steps, batch, seed, hyperparameters) except for the model and its own input format."""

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
