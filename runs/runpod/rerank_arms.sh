#!/usr/bin/env bash
# D65 step 9: targeted vs random new training questions, on the 0.6B reranker. One RunPod pod:
#   1. the untuned 4B (D52 teacher) scores each arm question's candidates, split over the GPUs;
#   2. hard negatives by the D52 rule (rerank_train_data.negs), per arm;
#   3. the 0.6B recipe (rerank_06b.sh) trains on D52 groups + one arm's groups, seeds 0 1 2 per
#      arm, one job per GPU in turn, each ranking the held-out union of the 2x2 candidate lists.
# Input: uv run python -m slim.data.rerank_arms pack. Copies back to
# data/processed/train_search/runs/<tag>-<arm>-s<seed>/ and <tag>-groups/. Held-out reports are
# ranked, never trained on.
# Run: bash runs/runpod/rerank_arms.sh     env: NGPU (6), GPUS, CLOUD (SECURE), MAX_H (4)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 PCIe,NVIDIA H100 NVL}
NGPU=${NGPU:-6}
PROC=data/processed
TAG="$(date +%Y%m%d-%H%M)-$(git rev-parse --short HEAD)-arms"

pod_up makor-rerank-arms "$GPUS" "${CLOUD:-SECURE}" "$NGPU" 80 "${MAX_H:-4}"
echo "shipping code and data"
tar czf - runs/modal_jobs/train_4b.py $PROC/rerank_train_negs.jsonl $PROC/rerank_train_v2.jsonl \
  $PROC/train_search/modal/pages.json $PROC/stage2/grid/union_cands.json \
  $PROC/stage2/grid/union_pages.json $PROC/rerank_arms |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"

"${SSH[@]}" "cat > /app/teacher.py" <<'EOF'
# Untuned 4B scores (the D52 teacher) for one shard of the arm questions' candidates.
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, "/app/runs/modal_jobs")
import train_4b  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

shard, n, smoke = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
d = Path("/app/data/processed/rerank_arms")
pages = json.loads((d / "pages.json").read_text(encoding="utf-8"))
qs = [json.loads(x) for a in ("targeted", "random") for x in (d / f"{a}.jsonl").open(encoding="utf-8")]
qs = qs[shard::n][: smoke or None]
tok = AutoTokenizer.from_pretrained(train_4b.REPO, padding_side="left")
m = AutoModelForSequenceClassification.from_pretrained(train_4b.REPO, torch_dtype=torch.bfloat16).cuda().eval()
m.config.pad_token_id = tok.pad_token_id
L = train_4b.CFG["max_len"]
def text(q, pid):  # identical to train_4b.train's text(): cut the page, keep the closing prompt
    ids = tok(pages[pid], add_special_tokens=False)["input_ids"]
    page = pages[pid] if len(ids) <= L - 256 else tok.decode(ids[: L - 256])
    return f"{train_4b.PRE}<Instruct>: {train_4b.TASK}\n<Query>: {q}\n<Document>: {page}{train_4b.SUF}"
out = {}
with torch.no_grad():
    for q in qs:
        s = []
        for i in range(0, len(q["cands"]), 16):
            x = tok([text(q["question"], p) for p in q["cands"][i:i + 16]], padding=True,
                    truncation=True, max_length=L, return_tensors="pt").to("cuda")
            s += m(**x).logits.float().view(-1).tolist()
        out[q["id"]] = [[p, v] for p, v in zip(q["cands"], s)]
(d / f"teacher-{shard}.json").write_text(json.dumps(out))
print("shard", shard, "scored", len(out), flush=True)
EOF

"${SSH[@]}" "cat > /app/groups.py" <<'EOF'
# Hard negatives per arm by the D52 rule (rerank_train_data.negs), from the teacher scores.
import json
from pathlib import Path
d = Path("/app/data/processed/rerank_arms")
s = {}
for f in d.glob("teacher-*.json"):
    s |= {k: dict(map(tuple, v)) for k, v in json.loads(f.read_text()).items()}
for arm in ("targeted", "random"):
    rows, counts = [], []
    for q in map(json.loads, (d / f"{arm}.jsonl").open(encoding="utf-8")):
        sc, top, clean = s[q["id"]], q["top"], set(q["clean"])
        by_4b = [p for p in sorted(top, key=lambda p: -sc[p]) if p not in q["positives"]]
        pool = [p for p in dict.fromkeys(top[2:30] + by_4b[:15]) if p not in q["positives"] and p in clean]
        for pos in q["positives"]:
            ok = [p for p in sorted(pool, key=lambda p: -sc[p]) if sc[p] < 0.95 * sc[pos]][:15]
            counts.append(len(ok))
            rows.append({"id": q["id"], "question": q["question"], "pos": [pos, round(sc[pos], 4)],
                         "negs": [[p, round(sc[p], 4)] for p in ok]})
    (d / f"groups-{arm}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(arm, len(rows), "groups, negatives mean", round(sum(counts) / len(counts), 1),
          "none", counts.count(0), flush=True)
EOF

"${SSH[@]}" "cat > /app/go.py" <<'EOF'
# One arm x seed: the 0.6B recipe on D52 groups + this arm's groups; ranks the held-out union.
import json, sys
from pathlib import Path
sys.path.insert(0, "/app/runs/modal_jobs")
import train_4b  # noqa: E402
from train_4b import train  # noqa: E402

train_4b.runs_vol = type("NoVolume", (), {"commit": staticmethod(lambda: None)})  # off Modal
train_4b.REPO = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
train_4b.CFG["scales"] = [1.0]
arm, seed, tag, smoke = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
d = Path("/app/data/processed")
groups = [json.loads(x) for x in (d / "rerank_train_negs.jsonl").open(encoding="utf-8")]
extra = [json.loads(x) for x in (d / "rerank_arms" / f"groups-{arm}.jsonl").open(encoding="utf-8")]
groups += extra
pages = json.loads((d / "train_search/modal/pages.json").read_text(encoding="utf-8"))
pages |= json.loads((d / "stage2/grid/union_pages.json").read_text(encoding="utf-8"))
pages |= json.loads((d / "rerank_arms/pages.json").read_text(encoding="utf-8"))
union = json.loads((d / "stage2/grid/union_cands.json").read_text(encoding="utf-8"))
qs = [json.loads(x) for x in (d / "rerank_train_v2.jsonl").open(encoding="utf-8")]
held = [{"qid": q["id"], "question": q["question"], "cands": union[q["id"]]}
        for q in qs if q["held_out"]]
co = lambda i: i.split("_", 1)[0]  # noqa: E731
assert len(held) == 504 and not any(co(g["id"]) in ("jerusalem", "ayalon", "meitav") for g in groups)
assert all(p in pages for g in extra for p in [g["pos"][0], *(n for n, _ in g["negs"])])
print(arm, seed, "groups", len(groups), "of which new", len(extra), flush=True)
if smoke:
    groups, held = extra[: smoke * 8], held[:smoke]
res = train.local(1.0, groups, pages, held, tag, seed)
out = Path(f"/runs/{tag}")
for name, r in res["ranked"].items():
    (out / f"frac1.0-{name}.json").write_text(json.dumps(r), encoding="utf-8")
meta = res["meta"] | {"model": train_4b.REPO, "arm": arm, "new_groups": len(extra)}
(out / "frac1.0-meta.json").write_text(json.dumps(meta, indent=1))
print("wrote", out, flush=True)
EOF

"${SSH[@]}" bash -s -- "$TAG" "$NGPU" <<'EOF'
set -e
TAG=$1; N=$2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
CUDA_VISIBLE_DEVICES=0 python teacher.py 0 "$N" 2 > smoke-t.log 2>&1 || { tail -20 smoke-t.log; echo "SMOKE FAILED"; exit 3; }
for g in $(seq 0 $((N - 1))); do CUDA_VISIBLE_DEVICES=$g python teacher.py $g "$N" 0 > teacher-$g.log 2>&1 & done
wait
cat teacher-*.log | grep scored
python groups.py
CUDA_VISIBLE_DEVICES=0 python go.py targeted 0 "$TAG-smoke" 2 > smoke.log 2>&1 || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -2 smoke.log
JOBS=(targeted:0 random:0 targeted:1 random:1 targeted:2 random:2)
for g in $(seq 0 $((N - 1))); do
  cmd=""
  for ((j = g; j < ${#JOBS[@]}; j += N)); do a=${JOBS[$j]%%:*}; s=${JOBS[$j]##*:}
    cmd+="python go.py $a $s $TAG-$a-s$s 0 > run-$a-s$s.log 2>&1; "; done
  CUDA_VISIBLE_DEVICES=$g nohup bash -c "$cmd" > /dev/null 2>&1 &
done
EOF
echo "training; polling every 5 min"
# [g]o.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[g]o.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-*.log; do echo \$f \$(grep -E 'group [0-9]+/' \$f | tail -1); done" || true
done
"${SSH[@]}" "tail -n 2 /app/run-*.log"
"${SSH[@]}" "mkdir -p /runs/$TAG-groups && cp /app/data/processed/rerank_arms/groups-*.jsonl /app/data/processed/rerank_arms/teacher-*.json /runs/$TAG-groups/"
"${SSH[@]}" "cd /runs && tar czf - $TAG-*" | tar xzf - -C "$PROC/train_search/runs"
echo "TAG=$TAG"
