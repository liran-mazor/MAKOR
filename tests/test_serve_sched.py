"""CPU tests for slim.serve.sched (D89 serving fix tests)."""

import pytest

from slim.serve import sched as s


def test_allowance_modes():
    assert s.allowance({"mode": "base"}, 4096, 500, 3000) is None
    assert s.allowance({"mode": "chunk", "chunk": 576}, 4096, 500, 3000) is None
    assert s.allowance({"mode": "first"}, 4096, 0, 3000) is None  # no search pending: no limit
    assert s.allowance({"mode": "first"}, 4096, 10, 3000) == 0
    assert s.allowance({"mode": "reserve", "reserve": 1216}, 4096, 10, 3000) == 2880
    assert s.allowance({"mode": "share"}, 4096, 1000, 3000) == 3072
    with pytest.raises(ValueError):
        s.allowance({"mode": "nope"}, 4096, 1, 1)


def test_cap_limits_only_agent_prefill():
    cfg = {"mode": "first"}
    assert s.cap(cfg, 50, 0, agent_prefill=False, left=0, waiting=False) == (50, 0)  # search
    assert s.cap(cfg, 4096, 0, agent_prefill=True, left=0, waiting=False) == (0, 0)
    assert s.cap(cfg, 4096, 0, agent_prefill=True, left=0, waiting=True) == (1, 0)  # assert > 0
    n, left = s.cap({"mode": "share"}, 3000, 0, True, 2000, False)
    assert (n, left) == (2000, 0)
    assert s.cap({"mode": "chunk", "chunk": 576}, 3000, 0, True, None, False) == (576, None)
    assert s.cap({"mode": "base"}, 3000, 512, True, None, False) == (512, None)  # vLLM's own cap


def test_patch_source_replaces_both_caps():
    src = (
        "def schedule(self):\n"
        "    while x:\n"
        "        if 0 < long_prefill_token_threshold < num_new_tokens:\n"
        "            num_new_tokens = long_prefill_token_threshold\n"
        "    for y in z:\n"
        "                if 0 < long_prefill_token_threshold < num_new_tokens:\n"
        "                    num_new_tokens = long_prefill_token_threshold\n"
    )
    out = s.patch_source(src)
    assert out.count("self._makor_cap(request, num_new_tokens, long_prefill_token_threshold)") == 2
    assert "num_new_tokens = long_prefill_token_threshold\n" not in out
    compile(out, "x", "exec")
    with pytest.raises(RuntimeError):
        s.patch_source(src.split("    for y")[0])


def test_search_by_lora_name():
    assert s.is_search("text") and s.is_search("rerank") and s.is_search(None)
    assert not s.is_search("agent")


def test_protect_embed_limits_reranks():
    assert s.protected("text", "embed") and s.protected("image", "embed")
    assert not s.protected("rerank", "embed") and not s.protected("agent", "embed")
    assert s.protected("rerank") and not s.protected("agent")


def test_limit_caps_every_step():
    assert s.allowance({"mode": "base", "limit": 1152}, 4096, 0, 900) == 1152
    assert s.allowance({"mode": "reserve", "reserve": 1216, "limit": 1152}, 4096, 50, 900) == 1152
    assert s.allowance({"mode": "first", "limit": 1152}, 4096, 50, 900) == 0


def test_replay_lora_names():
    # replay registers `<engine>-<job>`; rounds 1-3 compared bare job names and matched nothing
    assert not s.is_search("one-agent") and s.is_search("one-rerank")
    assert s.protected("one-text", "embed") and not s.protected("one-rerank", "embed")
