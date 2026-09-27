import importlib

import pytest


@pytest.mark.parametrize("module", ["data", "sandbox", "rewards", "train", "eval"])
def test_subpackage_imports(module):
    importlib.import_module(f"slim.{module}")
