"""Pod side of the D89 writer study: one local writer writes Haiku's training data, offline.

    python writer_gen.py MODEL NAME SMOKE_REPORT

On /app (repo src on PYTHONPATH, inputs from `slim.data.writer_study prepare`), vLLM 0.34, thinking
off, the model's own default sampling, seed 0. Order: smoke (writer prompt on one report's
batches + code checks; a writer that keeps under half its questions stops here), then all writer
batches, the code checks and checker files (`rerank_train_data.check`), the round trip by the
same writer, and the context lines. Output in /out/NAME: r1/, r2/ (w-*.jsonl, c-*.jsonl, as the
Haiku subagents wrote them), ctx_out.jsonl, meta.json (tokens, seconds, truncated, skipped).
"""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from slim.data import rerank_train_data as rt

MAX_LEN = int(os.environ.get("WG_MAX_LEN", 98_304))
TOKENS = {"write": 6000, "check": 3000, "ctx": 400}
SMOKE_FLOOR = 0.5
_THINK = re.compile(r"<think>.*?</think>", re.S)


def json_lines(text: str) -> str:
    """Model text -> one JSON object per line (drops an empty thought block, fences, prose;
    an object spread over several lines is joined). An object that does not parse is kept
    as its raw line, so the code checks count it as bad JSON."""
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
    return "\n".join(out)


class Writer:
    def __init__(self, model: str):
        from vllm import LLM

        extra: dict = {}
        if not os.environ.get("WG_TEXT_ONLY"):
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if os.environ.get("WG_TRUST"):
            extra["trust_remote_code"] = True
        self.llm = LLM(
            model=model, max_model_len=MAX_LEN, gpu_memory_utilization=0.9, seed=0,
            max_num_seqs=256, enable_prefix_caching=True, **extra,
        )  # fmt: skip
        self.tok = self.llm.get_tokenizer()
        self.meta: dict[str, dict] = {}

    def run(self, stage: str, items: list[tuple[str, str, str]]) -> dict[str, str]:
        """items [(key, system, user)] -> {key: text}; prompts too long are skipped."""
        from vllm.inputs import TokensPrompt

        sp = self.llm.get_default_sampling_params()
        sp.max_tokens, sp.seed = TOKENS[stage.split("-")[0]], 0
        keys, prompts, skipped = [], [], []
        for k, system, user in items:
            msgs = [{"role": "system", "content": system}] if system else []
            text = self.tok.apply_chat_template(
                msgs + [{"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )  # fmt: skip
            ids = self.tok.encode(text, add_special_tokens=False)
            if len(ids) > MAX_LEN - sp.max_tokens:
                skipped.append(k)
                continue
            keys.append(k)
            prompts.append(TokensPrompt(prompt_token_ids=ids))
        t0 = time.time()
        outs = self.llm.generate(prompts, sp) if prompts else []
        self.meta[stage] = {
            "n": len(keys), "skipped": skipped, "seconds": round(time.time() - t0, 1),
            "tokens_in": sum(len(o.prompt_token_ids) for o in outs),
            "tokens_out": sum(len(o.outputs[0].token_ids) for o in outs),
            "truncated": sum(o.outputs[0].finish_reason == "length" for o in outs),
        }  # fmt: skip
        print(stage, json.dumps({k: v for k, v in self.meta[stage].items() if k != "skipped"}),
              flush=True)  # fmt: skip
        return {k: o.outputs[0].text for k, o in zip(keys, outs, strict=True)}


def write_files(w: Writer, stage: str, files: list[Path]) -> None:
    """X-*.md prompt files -> X-*.jsonl next to them (the whole file is the user turn)."""
    out = w.run(stage, [(str(f), "", f.read_text("utf-8")) for f in files])
    for f in files:
        f.with_suffix(".jsonl").write_text(json_lines(out.get(str(f), "")), "utf-8")


def fix(model: str, name: str) -> None:
    """Round trip for the questions `writer_study repair` recovered (c-*.fix.md only)."""
    src, d = Path("/app/data/processed/writer_study") / name, Path("/out") / name
    files = sorted(src.glob("r[12]fix/c-*.fix.md"))
    for f in files:
        (d / f.parent.name).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / f.parent.name / f.name)
    w = Writer(model)
    write_files(w, "check-fix", sorted(d.glob("r[12]fix/c-*.fix.md")))
    (d / "meta_fix.json").write_text(json.dumps({"model": model, "stages": w.meta}, indent=1))


def topup(model: str, name: str) -> None:
    """D89 top-up: rounds 3 and 4 (`writer_study topup`), then the round trip; no smoke, no
    context lines (the pages are the same). Meta in meta_topup.json."""
    d, inp = Path("/out") / name, Path(f"/app/data/processed/writer_study/inputs/{name}_topup")
    for r in ("r3", "r4"):
        shutil.copytree(inp / r, d / r, dirs_exist_ok=True)
    w = Writer(model)
    write_files(w, "write-topup", sorted(f for r in ("r3", "r4") for f in (d / r).glob("w-*.md")))
    for r in ("r3", "r4"):
        rt.check(str(d / r))
    write_files(w, "check-topup", sorted(f for r in ("r3", "r4") for f in (d / r).glob("c-*.md")))
    (d / "meta_topup.json").write_text(json.dumps({"model": model, "stages": w.meta}, indent=1))


def main(model: str, name: str, smoke: str) -> None:
    if smoke == "--fix":
        return fix(model, name)
    if smoke == "--topup":
        return topup(model, name)
    d, inp = Path("/out") / name, Path("/app/data/processed/writer_study/inputs")
    for r in ("r1", "r2"):
        shutil.copytree(inp / r, d / r, dirs_exist_ok=True)
    w, text = Writer(model), rt.page_text()
    meta: dict = {"model": model, "name": name, "smoke_report": smoke}
    save = lambda: (d / "meta.json").write_text(json.dumps(meta | {"stages": w.meta}, indent=1))  # noqa: E731

    first = sorted((d / "r1").glob(f"w-{smoke}*.md"))
    write_files(w, "write-smoke", first)
    kept, drop = rt._written(d / "r1", text)
    rate = round(len(kept) / max(1, len(kept) + sum(drop.values())), 3)
    meta["smoke"] = {"kept": len(kept), "dropped": drop, "keep_rate": rate}
    print("smoke", meta["smoke"], flush=True)
    save()
    if rate < SMOKE_FLOOR or os.environ.get("WG_SMOKE_ONLY"):
        low = rate < SMOKE_FLOOR
        meta["stopped"] = f"smoke keep rate under {SMOKE_FLOOR}" if low else "smoke only"
        save()
        return
    rest = [f for r in ("r1", "r2") for f in sorted((d / r).glob("w-*.md")) if f not in first]
    write_files(w, "write", rest)
    for r in ("r1", "r2"):
        rt.check(str(d / r))
    write_files(w, "check", sorted(f for r in ("r1", "r2") for f in (d / r).glob("c-*.md")))
    save()

    rows = [json.loads(x) for x in (inp / "ctx.jsonl").open(encoding="utf-8")]
    out = w.run("ctx", [(r["page_id"], r["system"], r["user"]) for r in rows if "user" in r])
    with (d / "ctx_out.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            c = r.get("context") or _THINK.sub("", out.get(r["page_id"], "")).strip()
            by = model if "user" in r else "labels"
            row = {"page_id": r["page_id"], "context": c, "model": by}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta["done"] = True
    save()


if __name__ == "__main__":
    main(*sys.argv[1:4])
