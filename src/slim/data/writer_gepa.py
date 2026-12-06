"""D89 recipe arm: GEPA tunes the writer instructions for a local writer (Qwen3.5-27B-FP8).

The tuned text is the writer prompt only (`rerank_train_data.WRITER`); pages, checks, checker
prompt and question budget stay fixed. The writer runs on a vLLM server (OpenAI API, thinking
off, the model's default sampling, seed 0) reached through an SSH tunnel; Claude Opus 5.5
reflects. Tuning uses writer batches of 6 training reports (4 train, 2 val), never the smoke
report (`altshuler_2024_FY`), the 3 held-out reports, dev or test. The smoke report then scores
the seed and the tuned prompt the same way the smoke runs did.

Score per batch: questions that pass the code checks and the writer's own round trip, two-page
ones counting 1 and one-page 0.5, capped at the prompt's budget (12 two-page, 6 one-page),
over 15. Feedback names every drop and its reason.

    uv run python -m slim.data.writer_gepa run URL [MAX_METRIC_CALLS]
    uv run python -m slim.data.writer_gepa smoke URL   # seed vs tuned on the smoke report

Second try (D89 "GEPA v2"; env GEPA_OUT=gepa2 GEPA_VAL_ALL=1): val on every batch of the 2 val
reports, a one-shot Opus rewrite from all seed failures on the tune batches, then a larger test:

    uv run python -m slim.data.writer_gepa oneshot URL  # -> OUT/writer_oneshot.txt
    uv run python -m slim.data.writer_gepa test URL     # every prompt, 9 unseen reports, 2 seeds
"""

import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from slim.data import rerank_train_data as rt

GEN = rt.PROC / "writer_study"
OUT = GEN / os.environ.get("GEPA_OUT", "gepa")
MODEL = "Qwen/Qwen3.5-27B-FP8"
SMOKE = "altshuler_2024_FY"
TOKENS = {"write": 6000, "check": 3000}
KEY_ENV = os.environ.get("GEPA_KEY_ENV", "ANTHROPIC_API_KEY_2")  # the key with credit
OPUS_USD = (4.0, 20.0)  # $/MTok in, out (list price, claude-api skill table, 2026-12-05)
BUDGET_USD = float(
    os.environ.get("GEPA_BUDGET_USD", 12.5)
)  # the key holds ~$13 (Liran: spend it all)
CAP_TWO, CAP_ONE = 12, 6
_THINK = re.compile(r"<think>.*?</think>", re.S)

TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The following are examples of different task inputs provided to the assistant along with the
assistant's response for each of them, and feedback from automatic checks on each question:
```
<side_info>
```

Your task is to write a new instruction for the assistant. The assistant is a 27B open model
writing in Hebrew; it sees the instruction followed by the numbered pages of one report.

How questions are checked: every figure in "values" must appear on its cited page exactly as
printed (after removing spaces and thousands separators); the formula on the values must give
the stated answer within 1%; then the same assistant, seeing only the cited pages, must answer
the question and reach the same number. A question that fails any check is wasted.

Read the responses and the feedback. Find why questions fail (figures copied wrongly or
invented, misread tables, wrong arithmetic, ambiguous questions, broken JSON) and write
instructions that prevent those failures. Keep what the task asks for: at least 6 and up to 12
questions that combine two figures from two different pages, up to 6 one-figure questions,
Hebrew questions in an analyst's own words, and the output format exactly as it is now (JSON
lines with the keys pages, values, formula, answer, question). Do not add page numbers or
examples copied from the pages below.

Provide the new instructions within ``` blocks."""


def json_lines(text: str) -> list[str]:
    """Same parser as runs/runpod/writer_gen.py: one object per line, unparseable kept raw."""
    text, out, dec, i = _THINK.sub("", text), [], json.JSONDecoder(), 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, i)
            out.append(json.dumps(obj, ensure_ascii=False))
        except json.JSONDecodeError:
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            out.append(text[i:end])
            i = end
    return out


class Writer:
    def __init__(self, url: str, seed: int = 0):
        self.url, self.seed = url.rstrip("/") + "/v1/chat/completions", seed

    def one(self, prompt: str, max_tokens: int) -> str:
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": False}}  # fmt: skip
        req = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except OSError:
                if attempt == 2:
                    raise
        return ""

    def many(self, prompts: list[str], max_tokens: int) -> list[str]:
        with ThreadPoolExecutor(64) as ex:
            return list(ex.map(lambda p: self.one(p, max_tokens), prompts))


def load_batches() -> dict[str, list[dict]]:
    """Writer batches (page blocks from the prepared prompt files) for tune/val/smoke."""
    files = sorted((GEN / "inputs").glob("r[12]/w-*.md"))
    by_report: dict[str, list[dict]] = {}
    for f in files:
        b = f.stem[2:]
        report = re.sub(r"-(r2-)?\d+$", "", b)
        block = f.read_text("utf-8").removeprefix(rt.WRITER + "\n\n")
        by_report.setdefault(report, []).append({"batch": f"{f.parent.name}/{b}", "pages": block})
    pool = sorted(r for r in by_report if r != SMOKE and r.split("_")[0] not in rt.HELD_OUT)
    pick = random.Random(0).sample(pool, 6)
    tune = [x for r in pick[:4] for x in by_report[r] if "/r2-" not in x["batch"]]
    val = [x for r in pick[4:] for x in by_report[r] if "/r2-" not in x["batch"]]
    val_all = [x for r in pick[4:] for x in by_report[r]]
    val = random.Random(0).sample(val, min(10, len(val)))
    smoke = [x for x in by_report[SMOKE] if x["batch"].startswith("r1/")]
    test = [x for r in sorted(set(pool) - set(pick)) + [SMOKE] for x in by_report[r]
            if x["batch"].startswith("r1/")]  # fmt: skip
    return {"tune": tune, "val": val, "val_all": val_all, "smoke": smoke, "test": test,
            "reports": pick}  # fmt: skip


def grade(lines: list[str], text: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Code checks per line -> (passed, verdicts). Same rules as rt._written."""
    passed, verdicts = [], []
    for line in lines:
        try:
            r = json.loads(line)
            pages, values = list(r["pages"]), [str(v) for v in r["values"]]
        except (json.JSONDecodeError, KeyError, TypeError):
            verdicts.append({"q": line[:200], "verdict": "DROPPED: not a valid JSON object"})
            continue
        q = str(r.get("question", ""))[:300]
        if len(pages) != len(values):
            verdicts.append({"q": q, "verdict": "DROPPED: pages and values differ in length"})
            continue
        bad = [(p, v) for p, v in zip(pages, values, strict=True)
               if not (p in text and rt._norm(v) and rt._norm(v) in rt._norm(text[p]))]  # fmt: skip
        if bad:
            why = "; ".join(f"'{v}' is not printed on page {p}" for p, v in bad)
            verdicts.append({"q": q, "verdict": f"DROPPED: {why}"})
            continue
        calc, ans = rt._calc(str(r.get("formula", ""))), rt._num(r.get("answer"))
        if not rt._close(calc, ans):
            why = f"formula '{r.get('formula')}' gives {calc}, stated answer {r.get('answer')}"
            verdicts.append({"q": q, "verdict": f"DROPPED: {why}"})
            continue
        passed.append(r | {"values": values, "_v": len(verdicts)})
        verdicts.append({"q": q, "verdict": "passed code checks"})
    return passed, verdicts


def check_prompt(qs: list[dict], text: dict[str, str]) -> str:
    ids = sorted({p for q in qs for p in q["pages"]})
    listing = "\n".join(f"q{i}: {q.get('question', '')}" for i, q in enumerate(qs))
    return rt.CHECKER + "\n\n" + rt._pages_block(ids, text) + "\n\nQuestions:\n" + listing


def run_batches(w: Writer, writer_text: str, batch: list[dict], text: dict[str, str]) -> list[dict]:
    raw = w.many([writer_text + "\n\n" + x["pages"] for x in batch], TOKENS["write"])
    graded = [grade(json_lines(t), text) for t in raw]
    todo = [i for i, (p, _) in enumerate(graded) if p]
    checks = w.many([check_prompt(graded[i][0], text) for i in todo], TOKENS["check"])
    got: dict[int, dict] = {}
    for i, t in zip(todo, checks, strict=True):
        got[i] = {}
        for line in json_lines(t):
            try:
                r = json.loads(line)
                got[i][str(r["id"])] = rt._num(r["answer"]) if r["answer"] is not None else None
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    out = []
    for i, (x, t, (passed, verdicts)) in enumerate(zip(batch, raw, graded, strict=True)):
        two = one = 0
        for k, q in enumerate(passed):
            back = got.get(i, {}).get(f"q{k}")
            v = verdicts[q["_v"]]
            if rt._close(back, rt._num(q["answer"])):
                is_two = len(set(q["pages"])) > 1
                two, one = two + is_two, one + (not is_two)
                v["verdict"] = f"KEPT ({'two pages' if is_two else 'one page'})"
            else:
                v["verdict"] = (f"DROPPED: a second reading of the cited pages got {back}, "
                                f"stated answer {q['answer']}")  # fmt: skip
        score = (min(two, CAP_TWO) + 0.5 * min(one, CAP_ONE)) / (CAP_TWO + 0.5 * CAP_ONE)
        n = len(verdicts)
        kept = sum(v["verdict"].startswith("KEPT") for v in verdicts)
        out.append({"batch": x["batch"], "raw": t, "verdicts": verdicts, "score": score,
                    "kept": kept, "two": two, "one": one, "n": n})  # fmt: skip
    return out


def adapter(w: Writer, text: dict[str, str]):
    from gepa.core.adapter import EvaluationBatch, GEPAAdapter

    class WriterAdapter(GEPAAdapter):
        def evaluate(self, batch, candidate, capture_traces=False):
            res = run_batches(w, candidate["writer"], batch, text)
            return EvaluationBatch(outputs=res, scores=[r["score"] for r in res],
                                   trajectories=res if capture_traces else None)  # fmt: skip

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"writer": [_feedback(r) for r in eval_batch.trajectories]}

    return WriterAdapter()


def reflection_lm(prompt) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ[KEY_ENV])
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    with client.messages.stream(model="claude-opus-5-5", max_tokens=32000, messages=msgs,
                                output_config={"effort": "high"}) as s:  # fmt: skip
        m = s.get_final_message()
    usage = OUT / "reflection_usage.jsonl"
    with usage.open("a") as f:
        f.write(json.dumps({"in": m.usage.input_tokens, "out": m.usage.output_tokens}) + "\n")
    return "".join(b.text for b in m.content if b.type == "text")


def spent() -> float:
    f = OUT / "reflection_usage.jsonl"
    rows = [json.loads(x) for x in f.open()] if f.exists() else []
    return sum(r["in"] * OPUS_USD[0] + r["out"] * OPUS_USD[1] for r in rows) / 1e6


def over_budget(_state) -> bool:
    """GEPA stop condition: the next reflection could pass the Opus budget."""
    return spent() > BUDGET_USD - 0.6


def run(url: str, max_calls: str = "200") -> None:
    import gepa

    OUT.mkdir(parents=True, exist_ok=True)
    data, text, w = load_batches(), rt.page_text(), Writer(url)
    val = data["val_all"] if os.environ.get("GEPA_VAL_ALL") else data["val"]
    print(f"tune {len(data['tune'])} batches, val {len(val)}, reports {data['reports']}")
    res = gepa.optimize(
        seed_candidate={"writer": rt.WRITER}, trainset=data["tune"], valset=val,
        adapter=adapter(w, text), reflection_lm=reflection_lm, reflection_prompt_template=TEMPLATE,
        reflection_minibatch_size=3, max_metric_calls=int(max_calls), run_dir=str(OUT / "run"),
        seed=0, stop_callbacks=over_budget, use_wandb=True, display_progress_bar=True,
        raise_on_exception=False, use_merge=bool(os.environ.get("GEPA_VAL_ALL")),
        wandb_init_kwargs={"project": "makor-search", "name": f"p3-writer-{OUT.name}",
                           "tags": ["d89", "gepa", "exploratory"]},
    )  # fmt: skip
    best = res.best_candidate["writer"]
    (OUT / "writer_tuned.txt").write_text(best, "utf-8")
    print("val scores per candidate:", [round(s, 3) for s in res.val_aggregate_scores])
    print(f"opus ${spent():.2f}")


def smoke(url: str) -> None:
    data, text, w = load_batches(), rt.page_text(), Writer(url)
    tuned = (OUT / "writer_tuned.txt").read_text("utf-8")
    rows = {}
    for name, prompt in (("seed", rt.WRITER), ("tuned", tuned)):
        res = run_batches(w, prompt, data["smoke"], text)
        n, kept = sum(r["n"] for r in res), sum(r["kept"] for r in res)
        code = sum(sum(not v["verdict"].startswith("DROPPED: ") or "second reading" in
                       v["verdict"] for v in r["verdicts"]) for r in res)  # fmt: skip
        rows[name] = {"written": n, "passed_code": code, "kept": kept,
                      "two_page": sum(r["two"] for r in res),
                      "score": round(sum(r["score"] for r in res) / len(res), 3)}  # fmt: skip
        with (OUT / f"smoke_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, rows[name])
    (OUT / "smoke.json").write_text(json.dumps(rows, indent=1))


def dump(url: str) -> None:
    """Seed and GEPA v1 on the test batches, writer seed 0, keeping the kept questions for the
    blind Opus audit (the test itself saved counts only)."""
    data, text, w = load_batches(), rt.page_text(), Writer(url, 0)
    out = GEN / "gepa_audit"
    out.mkdir(parents=True, exist_ok=True)
    v1 = (GEN / "gepa" / "writer_tuned.txt").read_text("utf-8")
    for name, prompt in (("seed", rt.WRITER), ("gepa_v1", v1)):
        res, n_kept = run_batches(w, prompt, data["test"], text), 0
        with (out / f"kept_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in res:
                passed, _ = grade(json_lines(r["raw"]), text)
                for q in passed:
                    if r["verdicts"][q["_v"]]["verdict"].startswith("KEPT"):
                        n_kept += 1
                        f.write(json.dumps({"writer": name, "batch": r["batch"], "status": "kept",
                                            "pages": q["pages"], "values": q["values"],
                                            "formula": q.get("formula"), "answer": q.get("answer"),
                                            "question": q.get("question")},
                                           ensure_ascii=False) + "\n")  # fmt: skip
        print(name, f"{len(res)} batches, kept {n_kept}", flush=True)


def gen(url: str) -> None:
    """D92 set C: GEPA v1 instructions on every round-1 and round-2 writer batch of the 15
    training reports (Haiku's and the 27B arm's batches), writer seed 0, same checks and round
    trip. Exact repeats of a question in the same filing are dropped. -> qwen35_27b_gepa/"""
    text, w = rt.page_text(), Writer(url, 0)
    v1 = (GEN / "gepa" / "writer_tuned.txt").read_text("utf-8")
    batches = [{"batch": f"{f.parent.name}/{f.stem[2:]}",
                "pages": f.read_text("utf-8").removeprefix(rt.WRITER + "\n\n")}
               for f in sorted((GEN / "inputs").glob("r[12]/w-*.md"))]  # fmt: skip
    out, seen, n, dup = GEN / "qwen35_27b_gepa", set(), 0, 0
    out.mkdir(parents=True, exist_ok=True)
    res = run_batches(w, v1, batches, text)
    with (out / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            passed, _ = grade(json_lines(r["raw"]), text)
            for k, q in enumerate(passed):
                if not r["verdicts"][q["_v"]]["verdict"].startswith("KEPT"):
                    continue
                filing = q["pages"][0].rsplit("_p", 1)[0]
                if (filing, q.get("question")) in seen:
                    dup += 1
                    continue
                seen.add((filing, q.get("question")))
                n += 1
                f.write(json.dumps({
                    "id": f"{r['batch'].replace('/', '-')}-{k}", "filing": filing,
                    "question": q.get("question"), "positives": q["pages"],
                    "values": q["values"], "answer": q.get("answer"),
                    "two_page": len(set(q["pages"])) > 1,
                    "held_out": filing.split("_")[0] in rt.HELD_OUT,
                }, ensure_ascii=False) + "\n")  # fmt: skip
    written, two = sum(r["n"] for r in res), sum(r["two"] for r in res)
    summary = {"batches": len(res), "written": written, "kept": n, "repeats_dropped": dup,
               "two_page_before_dedup": two}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)


def _feedback(r: dict, raw_chars: int = 8000) -> dict:
    fb = "\n".join(f"- {v['q']} -> {v['verdict']}" for v in r["verdicts"])
    return {"Inputs": {"report batch": r["batch"]}, "Generated Outputs": r["raw"][:raw_chars],
            "Feedback": f"kept {r['kept']} of {r['n']} (two-page {r['two']}, one-page "
                        f"{r['one']}); score {r['score']:.2f}\n{fb}"}  # fmt: skip


def oneshot(url: str) -> None:
    """One Opus rewrite that sees the seed's failures on every round-1 tune batch at once."""
    OUT.mkdir(parents=True, exist_ok=True)
    data, text, w = load_batches(), rt.page_text(), Writer(url)
    batch = [x for x in data["tune"] if x["batch"].startswith("r1/")]
    res = run_batches(w, rt.WRITER, batch, text)
    side = "\n\n".join(f"### Example {i + 1}\n" + "\n".join(f"{k}: {v}" for k, v in
                        _feedback(r, 2500).items()) for i, r in enumerate(res))  # fmt: skip
    prompt = TEMPLATE.replace("<curr_param>", rt.WRITER).replace("<side_info>", side)
    out = reflection_lm(prompt)
    blocks = re.findall(r"```(?:[a-z]*\n)?(.*?)```", out, re.S)
    (OUT / "writer_oneshot.txt").write_text(max(blocks, key=len).strip(), "utf-8")
    print(f"seed on {len(res)} tune batches: kept {sum(r['kept'] for r in res)} of "
          f"{sum(r['n'] for r in res)}; opus ${spent():.2f}")  # fmt: skip


def _boot(diff: list[float], n: int = 10000) -> str:
    rng, k = random.Random(0), len(diff)
    means = sorted(sum(diff[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return f"{means[int(0.025 * n)]:+.2f} – {means[int(0.975 * n)]:+.2f}"


def test(url: str) -> None:
    """Every prompt on the round-1 batches of the 9 reports no tuning saw, writer seeds 0 and 1."""
    import wandb

    data, text = load_batches(), rt.page_text()
    prompts = {"seed": rt.WRITER}
    for name, f in (("gepa_v1", GEN / "gepa" / "writer_tuned.txt"),
                    ("gepa_v2", GEN / "gepa2" / "writer_tuned.txt"),
                    ("oneshot", GEN / "gepa2" / "writer_oneshot.txt")):  # fmt: skip
        if f.exists():
            prompts[name] = f.read_text("utf-8")
    done = OUT / "test_rows.jsonl"  # appended per arm, so a crash loses one arm at most
    rows = [json.loads(x) for x in done.open(encoding="utf-8")] if done.exists() else []
    for name, prompt in prompts.items():
        for seed in (0, 1):
            if any(r["prompt"] == name and r["seed"] == seed for r in rows):
                continue
            arm = []
            for r in run_batches(Writer(url, seed), prompt, data["test"], text):
                code = sum(not v["verdict"].startswith("DROPPED: ") or "second reading" in
                           v["verdict"] for v in r["verdicts"])  # fmt: skip
                arm.append({"prompt": name, "seed": seed, "batch": r["batch"], "n": r["n"],
                             "code": code, "kept": r["kept"], "two": r["two"],
                             "score": r["score"]})  # fmt: skip
            with done.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in arm)
            rows += arm
            print(name, seed, "done", flush=True)
    key = {(r["prompt"], r["seed"], r["batch"]): r for r in rows}
    base = [r for r in rows if r["prompt"] == "seed"]
    summary = {"batches": len(data["test"]), "reports": len({r["batch"] for r in base}) // 8}
    for name in prompts:
        mine = [key[(name, r["seed"], r["batch"])] for r in base]
        s = {m: sum(r[m] for r in mine) for m in ("n", "code", "kept", "two")}
        s["kept_per_batch"] = round(s["kept"] / len(mine), 2)
        if name != "seed":
            pairs = list(zip(mine, base, strict=True))
            s["kept_diff_ci"] = _boot([a["kept"] - b["kept"] for a, b in pairs])
            s["two_diff_ci"] = _boot([a["two"] - b["two"] for a, b in pairs])
        summary[name] = s
        print(name, s)
    (OUT / "test.json").write_text(json.dumps(summary, indent=1))
    run = wandb.init(project="makor-search", name="p3-writer-gepa-test",
                     tags=["d89", "gepa", "exploratory"], config={"model": MODEL})  # fmt: skip
    run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    cmds = {"run": run, "smoke": smoke, "oneshot": oneshot, "test": test, "dump": dump}
    cmds["gen"] = gen
    cmds[sys.argv[1]](*sys.argv[2:])
