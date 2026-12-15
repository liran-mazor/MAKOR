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


SCHEDULE = (  # the lines of vLLM's Scheduler.schedule the patch looks for, in its loops
    "def schedule(self):\n"
    "    while x:\n"
    "        request = self.running[req_index]\n"
    "        if 0 < long_prefill_token_threshold < num_new_tokens:\n"
    "            num_new_tokens = long_prefill_token_threshold\n"
    "    for y in z:\n"
    "                request = request_queue.peek_request()\n"
    "                if 0 < long_prefill_token_threshold < num_new_tokens:\n"
    "                    num_new_tokens = long_prefill_token_threshold\n"
)


def test_patch_source_replaces_both_caps():
    out = s.patch_source(SCHEDULE)
    assert out.count("self._makor_cap(request, num_new_tokens, long_prefill_token_threshold)") == 2
    assert "num_new_tokens = long_prefill_token_threshold\n" not in out
    compile(out, "x", "exec")
    with pytest.raises(RuntimeError, match="caps"):
        s.patch_source(SCHEDULE.split("    for y")[0])


def test_patch_source_adds_a_skip_where_each_loop_takes_its_request():
    out = s.patch_source(SCHEDULE)
    assert (
        "        request = self.running[req_index]\n"
        "        if self._makor_skip(request):\n"
        "            req_index += 1\n"
        "            continue\n"
    ) in out
    assert (
        "                request = request_queue.peek_request()\n"
        "                if self._makor_skip(request):\n"
        "                    skip_request(request_queue)\n"
        "                    continue\n"
    ) in out
    run, wait = "request = self.running[req_index]\n", "request = request_queue.peek_request()\n"
    for line, what in ((run, "running"), (wait, "waiting")):  # a vLLM whose loop reads differently
        with pytest.raises(RuntimeError, match=what):
            s.patch_source(SCHEDULE.replace(line, "pass\n"))
        with pytest.raises(RuntimeError, match=what):
            s.patch_source(SCHEDULE + "    if x:\n        " + line)


def test_early_exit_requests_by_lora_name_or_flag():
    cfg = {"exit": {"lora": "one-rerank", "layer": 16}}
    assert s.is_exit(cfg, "one-rerank", None)
    assert not s.is_exit(cfg, "one-text", {}) and not s.is_exit(cfg, None, None)
    assert not s.is_exit(cfg, "rerank", None)  # the engine's own LoRA name, not the job's
    assert s.is_exit(cfg, None, {s.EXIT_FLAG: True})  # the canary's request without the LoRA
    assert not s.is_exit({}, "one-rerank", {s.EXIT_FLAG: True})  # no exit setting: no such steps


def test_step_kinds_alternate_while_both_have_work():
    assert s.exit_step(False, 3, 2) and not s.exit_step(True, 3, 2)
    assert s.exit_step(True, 3, 0) and s.exit_step(False, 3, 0)  # only reranks: every step
    assert not s.exit_step(False, 0, 2) and not s.exit_step(True, 0, 2)
    assert not s.exit_step(True, 0, 0)
    kinds, prev = [], False
    for n_exit, n_other in [(2, 5), (2, 5), (2, 5), (0, 5), (4, 5), (4, 0), (4, 0), (1, 1)]:
        prev = s.exit_step(prev, n_exit, n_other)
        kinds.append(prev)
    assert kinds == [True, False, True, False, True, True, True, False]


def test_has_work_is_vllms_own_last_token_test():
    from types import SimpleNamespace

    def req(placeholders, computed, max_tokens):
        return SimpleNamespace(num_output_placeholders=placeholders, num_computed_tokens=computed,
                               num_prompt_tokens=100, max_tokens=max_tokens)  # fmt: skip

    assert s.has_work(req(0, 0, 1))  # new
    assert s.has_work(req(0, 60, 1))  # a prefill chunk done, more to read
    # async scheduling: a 1-token request whose whole prompt is scheduled waits in `running`
    assert not s.has_work(req(1, 100, 1))
    assert s.has_work(req(1, 105, 50)) and not s.has_work(req(1, 149, 50))  # an agent turn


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
