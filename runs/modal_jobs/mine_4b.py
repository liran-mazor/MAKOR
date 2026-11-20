# Untuned Qwen3-Reranker-4B scores each training question's hybrid+ctx top-50 (D52 step 2):
# the source of hard negatives, and the untuned baseline on the 3 held-out reports.
# Same prompt, instruction and 2,048-token page cut as the dev reranker test (runs/kaggle/rerank).
# Input dir (from `rerank_train_data mine_in`): pages.json {page_id: text}, cands.jsonl
# {qid, question, cands: [page_id, ...]}. Output: <dir>/4b-base.json, qid -> [[page_id, p]]
# sorted by p, p = P(yes) from vLLM's yes/no head.
# Run: uvx modal run runs/modal_jobs/mine_4b.py --data data/processed/train_search/modal
import json
import sys
import time
from pathlib import Path

import modal

REPO = "Qwen/Qwen3-Reranker-4B"
MAX_LEN = 2048
app = modal.App("slim-mine-4b")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

PRE = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TASK = (
    "Given a question about a Hebrew financial report, retrieve the report page that "
    "contains the figures needed to answer it"
)


@app.function(
    image=image, gpu="H100", timeout=3 * 3600, volumes={"/root/.cache/huggingface": hf_cache}
)
def score(pages: dict[str, str], qs: list[dict]) -> dict:
    import vllm
    from vllm import LLM

    t0 = time.time()
    llm = LLM(
        model=REPO,
        runner="pooling",
        max_model_len=MAX_LEN + 256,
        # v1 ran out of memory: scoring needs little cache but big activations per batch
        gpu_memory_utilization=0.5,
        max_num_batched_tokens=16384,
        hf_overrides={
            "architectures": ["Qwen3ForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        },
    )
    tok = llm.get_tokenizer()
    needed = {pid for q in qs for pid in q["cands"]}
    cut = {}
    for pid in needed:  # cut the page, never the closing prompt (as on dev)
        ids = tok(pages[pid], add_special_tokens=False)["input_ids"]
        cut[pid] = pages[pid] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])
    prompts, keys = [], []
    for q in qs:
        for pid in q["cands"]:
            prompts.append(
                f"{PRE}<Instruct>: {TASK}\n<Query>: {q['question']}\n<Document>: {cut[pid]}{SUF}"
            )
            keys.append((q["qid"], pid))
    setup = time.time() - t0
    print(f"vllm {vllm.__version__}: {len(prompts)} pairs, setup {setup:.0f}s", flush=True)
    outs = llm.classify(prompts)
    out: dict[str, list] = {}
    for (qid, pid), o in zip(keys, outs, strict=True):
        out.setdefault(qid, []).append([pid, float(o.outputs.probs[-1])])
    for v in out.values():
        v.sort(key=lambda x: -x[1])
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return out


@app.local_entrypoint()
def main(data: str, limit: int = 0):
    d = Path(data)
    pages = json.loads((d / "pages.json").read_text(encoding="utf-8"))
    qs = [json.loads(line) for line in (d / "cands.jsonl").open(encoding="utf-8")]
    if limit:  # smoke test on a few questions before the full run
        qs = qs[:limit]
    out = score.remote(pages, qs)
    name = f"4b-base{'-smoke' if limit else ''}.json"
    (d / name).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {d / name}: {len(out)} questions", file=sys.stderr)
