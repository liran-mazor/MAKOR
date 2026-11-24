# Score dev ONCE with the chosen LoRA (D52 selection rule): the 100% run at LoRA scale 1.0,
# picked on the 3 held-out training reports. Same prompt and 2,048-token page cut as training
# and as the untuned dev test. Input: cands.jsonl from `search_test cands hybrid+ctx DIR`
# ({qid, question, cands: [[page_id, text], ...]}). Output: qid -> [[page_id, score]].
# Run: uvx modal run runs/modal_jobs/eval_4b.py --cands DIR/cands.jsonl --adapter RUN/frac1.0
import json
from contextlib import nullcontext
from pathlib import Path

import modal
from train_4b import CFG, PRE, REPO, SUF, TASK, hf_cache, image, runs_vol

app = modal.App("slim-eval-4b")
image = image.add_local_python_source("train_4b")  # the container imports the shared prompt


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
)
def score(qs: list[dict], adapter: str, scale: float) -> dict:
    import torch
    from peft import PeftModel
    from peft.helpers import rescale_adapter_scale
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, padding_side="left")
    m = AutoModelForSequenceClassification.from_pretrained(REPO, torch_dtype=torch.bfloat16)
    m.config.pad_token_id = tok.pad_token_id
    # adapter "" = the untuned reranker (scale 0 is not that: the adapter also retrains the head)
    m = PeftModel.from_pretrained(m.cuda(), f"/runs/{adapter}/adapter") if adapter else m.cuda()
    m = m.eval()
    keep = CFG["max_len"] - 256

    def text(q, d):
        ids = tok(d, add_special_tokens=False)["input_ids"]
        d = d if len(ids) <= keep else tok.decode(ids[:keep])
        return f"{PRE}<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}{SUF}"

    out = {}
    with torch.no_grad(), rescale_adapter_scale(m, scale) if adapter else nullcontext():
        for n, q in enumerate(qs):
            if n % 50 == 0:
                print(f"question {n}/{len(qs)}", flush=True)
            s = []
            for i in range(0, len(q["cands"]), 16):
                part = [text(q["question"], d) for _, d in q["cands"][i : i + 16]]
                x = tok(
                    part,
                    padding=True,
                    truncation=True,
                    max_length=CFG["max_len"],
                    return_tensors="pt",
                ).to("cuda")
                s += m(**x).logits.float().view(-1).tolist()
            pairs = zip((p for p, _ in q["cands"]), s, strict=True)
            out[q["qid"]] = sorted(([p, v] for p, v in pairs), key=lambda z: -z[1])
    return out


@app.local_entrypoint()
def main(cands: str, adapter: str, out: str, scale: float = 1.0):
    qs = [json.loads(line) for line in Path(cands).open(encoding="utf-8")]
    Path(out).write_text(json.dumps(score.remote(qs, adapter, scale)), encoding="utf-8")
    print(f"wrote {out}: {len(qs)} questions")
