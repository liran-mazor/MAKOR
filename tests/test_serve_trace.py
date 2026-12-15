import pytest

from slim.serve import trace as tr


def test_split_halves_disjoint_fixed_and_balanced():
    ids = [str(i) for i in range(115)]
    T, M = tr.split_halves(ids)
    assert len(T) == 58 and len(M) == 57
    assert not set(T) & set(M) and set(T) | set(M) == set(ids)
    assert tr.split_halves(list(reversed(ids))) == (T, M)  # order of input does not matter
    assert tr.split_halves(ids + ids[:5]) == (T, M)  # repeated ids (samples) collapse


def test_search_calls_and_seen_rule():
    calls = [
        {"turn": 1, "name": "search", "args": {"query": "a"}},
        {"turn": 1, "name": "read_page", "args": {"page": 3}},
        {"turn": 2, "name": "search", "args": None},  # bad JSON: never searched
        {"turn": 3, "name": "search", "args": {}},
    ]
    assert [c["query"] for c in tr.search_calls(calls)] == ["a"]
    assert [c["query"] for c in tr.search_calls(calls, empty=True)] == ["a", ""]
    rec = {"id": "x", "tool_calls": calls, "seen_pages": list(range(10))}
    assert len(tr.backend_searches(rec)) == 2  # pre-D75 run: the empty query searched too
    rec["seen_pages"] = list(range(5))
    assert len(tr.backend_searches(rec)) == 1
    rec["seen_pages"] = list(range(7))
    with pytest.raises(ValueError):
        tr.backend_searches(rec)


def test_seen_per_search():
    assert tr.seen_per_search([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 2) == [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
    ]
    with pytest.raises(ValueError):
        tr.seen_per_search([1, 2, 3], 1)


def test_fill_candidates_keeps_seen_first_and_is_seeded():
    report = [f"r_p{i}" for i in range(1, 51)]
    seen = ["r_p7", "r_p3", "r_p7", "r_p9"]
    c = tr.fill_candidates(seen, report, 20, "q1-s0|0")
    assert c[:3] == ["r_p7", "r_p3", "r_p9"] and len(c) == 20 and len(set(c)) == 20
    assert set(c) <= set(report)
    assert c == tr.fill_candidates(seen, report, 20, "q1-s0|0")  # fixed seed
    assert c != tr.fill_candidates(seen, report, 20, "q1-s0|1")  # another search, other fill
    small = tr.fill_candidates(["r_p1"], report[:6], 20, "k")  # small report: all its pages
    assert small[0] == "r_p1" and sorted(small) == sorted(report[:6])


def test_share_thinking_even_split():
    n, think = tr.share_thinking([10, 20, 30], 100)
    assert think == 40 and n == [24, 33, 43] and sum(n) == 100
    n, think = tr.share_thinking([10, 0], 5)  # visible over tokens_out: no thinking, >= 1 each
    assert think == -5 and n == [10, 1]


def test_turn_tokens_and_prefix_roundtrip():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "a2"},
    ]

    def render(ms, gen):  # one token per message, +1 for the generation prompt
        return [len(m["content"]) + i for i, m in enumerate(ms)] + ([99] if gen else [])

    turns = tr.turn_tokens(msgs, render)
    assert [len(t["prompt"]) for t in turns] == [3, 5]
    assert [t["visible"] for t in turns] == [0, 0]  # gen token replaced by the message
    rec = {
        "id": "q",
        "sample": 0,
        "tool_calls": [{"turn": 1, "name": "search", "args": {"query": "x"}}],
        "seen_pages": [1, 2, 3, 4, 5],
        "tokens_in": 8,
        "tokens_out": 10,
    }
    report = [f"f_p{i}" for i in range(1, 30)]
    steps, st = tr.build_trajectory(rec, turns, report, k=20)
    assert [s["k"] for s in steps] == ["turn", "search", "turn"]  # turn -> its searches -> next
    assert (
        steps[1]["cands"][:5] == [f"f_p{i}" for i in range(1, 6)] and len(steps[1]["cands"]) == 20
    )
    assert tr.turn_prompts(steps) == [t["prompt"] for t in turns]
    assert steps[2]["prefix"] == 2  # shares system + user with the previous prompt
    assert st["prompt_tokens"] == 8 and st["out_tokens"] == 10 and st["thinking_tokens"] == 10


def test_duplicate_query_dropped():
    rec = {
        "id": "q",
        "sample": 1,
        "seen_pages": list(range(1, 11)),
        "tokens_in": 0,
        "tokens_out": 2,
        "tool_calls": [
            {"turn": 1, "name": "search", "args": {"query": "x"}},
            {"turn": 2, "name": "search", "args": {"query": "x"}},
        ],
    }
    turns = [{"prompt": [1], "visible": 1}, {"prompt": [1, 2], "visible": 1}]
    steps, st = tr.build_trajectory(rec, turns, [f"f_p{i}" for i in range(1, 30)])
    assert st["searches"] == 1 and st["dup_searches"] == 1


def test_replay_summarize_drops_warmup():
    from slim.serve import replay as rp

    qs = [{"first_seq": 0, "t0": 0.0, "t1": 10.0}, {"first_seq": 5, "t0": 2.0, "t1": 8.0},
          {"first_seq": 7, "t0": 4.0, "t1": 14.0}]  # fmt: skip
    reqs = [{"seq": i, "job": "agent", "t0": 0.0, "t1": 1.0, "ttft": 0.1, "tpot": 0.01,
             "n_got": 3, "n_out": 3} for i in range(9)]  # fmt: skip
    reqs.append({"seq": 9, "job": "rerank", "t0": 0.0, "t1": 2.0})
    s = rp.summarize(qs, reqs, warmup=5)
    assert s["questions_kept"] == 2 and s["requests_kept"] == 5
    assert s["window_s"] == 12.0 and s["answers_per_hour"] == 600.0
    assert s["e2e_s"]["n"] == 2 and s["rerank_batch_s"]["p50"] == 2.0
    assert s["out_tokens_mismatch"] == 0 and s["text_embed_s"]["n"] == 0


def test_rename_adapter(tmp_path):
    import json

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from slim.serve import replay as rp

    src = tmp_path / "src"
    src.mkdir()
    st.save_file({"base_model.model.layers.0.mlp.up_proj.lora_A.weight": torch.zeros(2, 3),
                  "base_model.model.score.weight": torch.zeros(1, 3)},
                 str(src / "adapter_model.safetensors"))  # fmt: skip
    (src / "adapter_config.json").write_text(
        json.dumps({"target_modules": ".*", "r": 2,
                    "modules_to_save": ["classifier", "score", "pre_classifier"]})
    )  # fmt: skip
    dst = rp.rename_adapter(src, tmp_path / "dst", "base_model.model.layers.",
                            "base_model.model.model.layers.")  # fmt: skip
    keys = set(st.load_file(str(dst / "adapter_model.safetensors")))
    assert keys == {"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight",
                    "base_model.model.score.weight"}  # fmt: skip
    cfg = json.loads((dst / "adapter_config.json").read_text())
    assert cfg["target_modules"] == ["up_proj"] and cfg["r"] == 2
    assert cfg["modules_to_save"] == ["score"]  # only modules the adapter holds weights for


def test_setup_variant_overrides_every_engine_and_sets_priority(tmp_path):
    import yaml

    from slim.serve import replay as rp

    cfg = yaml.safe_load(open("configs/serving/tune-l40s.yaml", encoding="utf-8"))
    for name in ("A", "B", "C"):
        f = rp.Setup(cfg, name, tmp_path, "p4k")
        for e in f.engines.values():
            assert e.spec["kw"]["max_num_batched_tokens"] == 4096
            assert e.spec["kw"]["scheduling_policy"] == "priority"
        assert f.prio("agent") == 1 and f.prio("text") == f.prio("rerank") == 0
        g = rp.Setup(cfg, name, tmp_path, "f16k")
        assert all(e.spec["kw"]["max_num_batched_tokens"] == 16384 for e in g.engines.values())
        assert g.prio("agent") == 0  # fcfs takes no priority
        assert set(g.route) == {"agent", "text", "image", "rerank"}
    # the config file itself is untouched by a variant
    assert cfg["setups"]["C"]["engines"]["one"]["kw"]["max_num_batched_tokens"] == 8192


def test_replay_summarize_search_call():
    from slim.serve import replay as rp

    q = [{"first_seq": 0, "t0": 0.0, "t1": 10.0}]
    r = [{"seq": 1, "job": "search", "t0": 1.0, "t1": 3.0}]
    assert rp.summarize(q, r, 0)["search_call_s"]["p50"] == 2.0


def test_measure_config_is_frozen_f4k_on_half_m(tmp_path):
    import yaml

    from slim.serve import replay as rp

    cfg = yaml.safe_load(open("configs/serving/measure.yaml", encoding="utf-8"))
    assert cfg["half"] == "M"
    for name in ("A", "B", "C"):
        for v in cfg["grid"]:
            s = rp.Setup(cfg, name, tmp_path, v)
            for e in s.engines.values():
                assert e.spec["kw"]["max_num_batched_tokens"] == 4096
                assert "concurrency" not in e.spec["kw"] and "scheduling_policy" not in e.spec["kw"]
            assert s.prio("agent") == 0
    assert all(c in cfg["trajectories"] for v in cfg["grid"].values() for c in v["concurrency"])


def test_replay_splits():
    from slim.serve import replay as rp

    r = [
        {"seq": 0, "job": "agent", "t0": 0.0, "t1": 5.0, "ttft": 2.0},
        {"seq": 1, "job": "search", "t0": 1.0, "t1": 4.0},  # during the prompt read
        {"seq": 2, "job": "search", "t0": 3.0, "t1": 3.5},  # after the first token
    ]
    q = [
        {"rid": "a", "first_seq": 0, "t0": 0.0, "t1": 10.0},
        {"rid": "b", "first_seq": 1, "t0": 0.0, "t1": 20.0},
    ]
    s = rp.splits(q, r, 0, {"a": 3, "b": 9})
    assert s["search"]["busy"]["p50"] == 3.0 and s["search"]["free"]["p50"] == 0.5
    assert s["search"]["busy_share"] == 0.5
    assert s["e2e_short"]["p50"] == 10.0 and s["e2e_long"]["p50"] == 20.0


def test_replay_cache_stats_and_hit_position():
    from slim.serve import replay as rp

    assert [rp.hit_at(w, 64) for w in (1, 64, 65, 128, 1434)] == [0, 0, 64, 64, 1408]
    t = {"t0": 0.0, "t1": 1.0}
    reqs = [
        {"seq": 0, "job": "rerank", **t, "tokens": [100], "cached": [64], "prefix": [70]},
        {"seq": 5, "job": "rerank", **t, "tokens": [200, 200, 50], "cached": [128, 64, 0],
         "prefix": [160, 160, 40]},
        {"seq": 6, "job": "rerank", **t},  # a classify engine tells nothing about its cache
        {"seq": 6, "job": "search", **t, "rid": "r"},
    ]  # fmt: skip
    s = rp.cache_stats(reqs, warmup=5, unit=64)  # the first row is inside the warm-up window
    assert s["pairs"] == 3 and s["pair_tokens"] == 450
    assert s["cached_share"] == 192 / 450 and s["hit_share"] == 2 / 3
    # 160-token prefixes hit at 128 (one of the two does); a 40-token prefix has nothing to hit
    assert s["prefix_hit_share"] == 0.5
    qf = [{"seq": 9, "job": "rerank", **t, "tokens": [300, 300], "cached": [0, 0]}]
    s = rp.cache_stats(qf, warmup=5)  # query-first: no page prefix, no match unit needed
    assert s["cached_share"] == 0 and s["hit_share"] == 0 and s["prefix_hit_share"] is None
    assert rp.cache_stats([], 0)["cached_share"] is None


def test_prepare_adds_page_prefixes_only_for_a_page_first_rerank():
    from slim.serve import replay as rp

    class Tok:  # one token per character
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids):
            return "".join(map(chr, ids))

    class Q:  # a query formatter stand-in
        def query(self, q):
            return [0]

    def fmts(cfg, cls=rp.Formats):
        return {"text": Q(), "image": Q(), "rerank": cls("rerank", "generate", cfg, Tok())}

    trajs = [{"rid": "r", "steps": [{"k": "search", "query": "מה", "cands": ["a", "b"]}]}]
    pages = {"a": "עמוד ארוך מאוד", "b": "קצר"}
    (pf,) = rp.prepare(trajs, pages, fmts({"max_page_tokens": 8, "page_first": True}))
    (qf,) = rp.prepare(trajs, pages, fmts({"max_page_tokens": 8}))
    s = pf["steps"][0]
    assert len(s["prefix"]) == len(s["pairs"]) == 2
    for x, w in zip(s["pairs"], s["prefix"], strict=True):
        assert x[: len(w)] == w and len(x) > len(w)
    # the page is cut to its 8 tokens before the prompt is built, as in training
    assert "".join(map(chr, s["prefix"][0])).endswith("<Document>: עמוד ארו\n<Query>:")
    assert "prefix" not in qf["steps"][0]
    assert sorted(qf["steps"][0]["pairs"][1]) == sorted(s["pairs"][1])  # the same text, reordered

    class Bad(rp.Formats):  # a prefix the pair does not start with must stop the run
        def prefix(self, pid, text):
            return [1, 2, 3]

    with pytest.raises(RuntimeError, match="page prefix"):
        rp.prepare(trajs, pages, fmts({"max_page_tokens": 8, "page_first": True}, Bad))


def test_hot_set_spans_the_candidates_lengths_and_every_search_reranks_it():
    from slim.serve import replay as rp

    class Tok:  # one token per character
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids):
            return "".join(map(chr, ids))

    class Q:
        def query(self, q):
            return [0]

    job = {"max_page_tokens": 500, "page_first": True}
    fr = rp.Formats("rerank", "generate", job, Tok())
    pages = {f"p{i}": "x" * (10 * i) for i in range(1, 41)}  # prefix lengths 10 apart
    trajs = [
        {"rid": f"r{k}", "steps": [{"k": "turn"}, {"k": "search", "query": "q", "cands": c}]}
        for k, c in enumerate(([f"p{i}" for i in range(1, 21)], [f"p{i}" for i in range(21, 41)]))
    ]
    hot = rp.hot_set(trajs, pages, fr, 4)
    assert hot == rp.hot_set(trajs, pages, fr, 4) and len(set(hot)) == 4
    # 40 slots, one per page: the pages nearest the 12.5, 37.5, 62.5 and 87.5% quantiles of
    # the slots' lengths (58.75, 156.25, 253.75, 351.25 characters of page text)
    assert [len(pages[p]) for p in hot] == [60, 160, 250, 350]
    flat = rp.Formats("rerank", "generate", job, Tok())  # a Formats caches each page's prefix
    same = rp.hot_set(trajs, {p: "x" * 100 for p in pages}, flat, 3)
    assert same == ["p1", "p2", "p3"]  # equal lengths: distinct pages, first seen first
    steps = [{"k": "search", "query": "מה", "cands": ["p1", "p2"]}]
    fm = {"text": Q(), "image": Q(), "rerank": fr}
    (got,) = rp.prepare([{"rid": "r", "steps": steps}], pages, fm, hot)
    assert got["steps"][0]["prefix"] == [fr.prefix(p, pages[p]) for p in hot]
    assert got["steps"][0]["pairs"] == [fr.pair("מה", p, pages[p]) for p in hot]


def test_page_first_config_swaps_only_the_rerank_lora(tmp_path):
    import yaml

    from slim.serve import replay as rp

    cfg = yaml.safe_load(open("configs/serving/pagefirst-l40s.yaml", encoding="utf-8"))
    fix = yaml.safe_load(open("configs/serving/fix-l40s.yaml", encoding="utf-8"))
    # the serving fix rounds' frozen setup C, trace half, warm-up rule and f4k
    assert cfg["setups"]["C"] == fix["setups"]["C"] and cfg["jobs"]["C"] == fix["jobs"]["C"]
    for k in ("trace", "trace_sha256", "half", "seed", "warmup_requests", "sampling"):
        assert cfg[k] == fix[k], k
    assert cfg["grid"]["f4k"] == fix["grid"]["f4k"] and cfg["half"] == "T"
    base = rp.Setup(cfg, "C", tmp_path, "f4k")
    assert not base.hot and not base.check and base.unit is None
    assert base.jobs == cfg["jobs"]["C"]
    for v, g in cfg["grid"].items():
        s = rp.Setup(cfg, "C", tmp_path, v)
        kw, loras = s.engines["one"].spec["kw"], s.engines["one"].spec["loras"]
        assert kw["max_num_batched_tokens"] == 4096 and "scheduling_policy" not in kw
        assert not {"page_first", "concurrency", "rerank_k"} & set(kw)
        pf = g.get("page_first")
        if pf:
            assert s.unit == kw["prefix_match_unit"] == 64  # 64 divides the 576-token block
            assert loras["rerank"] == {"path": pf["adapter"]} and s.jobs["rerank"] == pf["job"]
            assert yaml.safe_load(open(pf["job"], encoding="utf-8"))["page_first"] is True
            assert s.hot == pf.get("hot") and s.check == pf.get("check", False)
        else:
            assert loras == base.engines["one"].spec["loras"] and s.jobs == base.jobs
        rest = {j: a for j, a in loras.items() if j != "rerank"}
        assert rest == {j: a for j, a in cfg["setups"]["C"]["engines"]["one"]["loras"].items()
                        if j != "rerank"}  # fmt: skip
        assert all(c in cfg["trajectories"] for c in g.get("concurrency", cfg["concurrency"]))
    # a variant leaves the config itself alone
    assert cfg["setups"]["C"]["engines"]["one"]["loras"]["rerank"]["path"].endswith(
        "rerank-4b/adapter"
    )
    # the report compares replayed variants only; the upper bound holds one search's 20 pages
    assert all(
        cfg["grid"][v].get("concurrency", cfg["concurrency"]) for c in cfg["compare"] for v in c
    )
    assert rp.Setup(cfg, "C", tmp_path, "pfhot").hot == 20
    bad = cfg | {"grid": {"x": {"page_first": {"job": "j", "adapter": "a"}}}}
    with pytest.raises(ValueError, match="prefix_match_unit"):
        rp.Setup(bad, "C", tmp_path, "x")
