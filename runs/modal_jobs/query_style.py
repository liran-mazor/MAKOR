# D73 query-style check on dev: each search stack (untrained, MAKOR, Gemini + Cohere) ranks the
# 115 answerable dev questions twice, once with the full question and once with the agent's own
# first search query (untrained run, try 0: written before any search result, so no arm sees it).
# Tests the guess that the commercial stack loses its benchmark lead on short keyword queries.
# Run: uvx modal run runs/modal_jobs/query_style.py
import json
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))
from slim.eval.harness_job import ctx_labels  # noqa: E402

R = "/root/data/processed"
LABELS = PROC / "page_labels_ctx.csv"  # only filings with context lines, as in harness_r2
OUT = PROC / "stage2" / "query_style_rankings_dev.json"
AGENT_Q = PROC / "stage2" / "agent_first_queries_dev.json"
GEM = PROC / "search_test/embed_out/gemini-embedding-2/dev"
if modal.is_local():
    ctx_labels(PROC, LABELS)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch", "transformers", "bm25s", "sentence-transformers", "peft", "numpy")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_file(ROOT / "data" / "dev_questions.csv", "/root/data/dev_questions.csv")
    .add_local_file(LABELS, f"{R}/page_labels.csv")
    .add_local_file(PROC / "context_lines.jsonl", f"{R}/context_lines.jsonl")
    .add_local_file(PROC / "search_test/bgem3/ids.json", f"{R}/search_test/bgem3/ids.json")
    .add_local_file(
        PROC / "search_test/bgem3/pages_ctx.npy", f"{R}/search_test/bgem3/pages_ctx.npy"
    )
    .add_local_dir(PROC / "search_test/embed_out/ft-b/dev", f"{R}/search_test/embed_out/ft-b/dev")
    .add_local_dir(PROC / "embed_model/ft-b/model", f"{R}/embed_model/ft-b/model")
    .add_local_dir(GEM, f"{R}/search_test/embed_out/gemini-embedding-2/dev")
    .add_local_file(AGENT_Q, f"{R}/stage2/agent_first_queries_dev.json")
    .add_local_dir(PROC / "vision" / "md", f"{R}/vision/md")
    .add_local_dir(PROC / "pages", f"{R}/pages")
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
app = modal.App("makor-query-style")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("slim-rerank-runs", create_if_missing=True)


@app.function(image=image, gpu="L40S", timeout=2 * 3600,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
              secrets=[modal.Secret.from_name("makor-api")])  # fmt: skip
def rank() -> dict:
    import gc

    import torch

    from slim.eval import embed_pages
    from slim.eval.search_report import COHERE, RERANK_06B, Search
    from slim.eval.search_test import dev_questions

    embed_pages.main("bgem3")  # D69 dev filings the Kaggle BGE-M3 run never encoded
    embed_pages.main("ft-b")  # no-op unless pages were added
    qs = dev_questions()  # answerable dev questions only
    agent = json.loads(Path(f"{R}/stage2/agent_first_queries_dev.json").read_text("utf-8"))
    out = {}
    for name, rr, embed, adapter in (("untrained", RERANK_06B, "bgem3", None),
                                     ("makor", RERANK_06B, "ft-b", "/runs/06b-s0/adapter"),
                                     ("commercial", COHERE, "gemini", None)):  # fmt: skip
        s = Search(rr, adapter=adapter, embed=embed)
        out[name] = {}
        for i, q in enumerate(qs):
            out[name][q["id"]] = {}
            for style, text in (("question", q["question"]), ("agent", agent[q["id"]])):
                first = s.first_stage(q["filing"], text)
                out[name][q["id"]][style] = [p for p, _ in s.rerank(text, first)]
            if i % 20 == 0:
                print(name, i, len(qs), flush=True)
        del s
        gc.collect()
        torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main():
    res = rank.remote()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res), encoding="utf-8")
    print(f"wrote {OUT}: {', '.join(f'{k} {len(v)}' for k, v in res.items())} questions")
