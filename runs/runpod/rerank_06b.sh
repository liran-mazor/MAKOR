#!/usr/bin/env bash
# Can a 0.6B reranker stand in for the 4B (CPU-friendly serving)? The exact D52 recipe
# (runs/modal_jobs/train_4b.py, LoRA, 100% of the training questions) with the model swapped to
# Qwen3-Reranker-0.6B, seeds 0 1 2 on one RunPod pod (one GPU each). Each run ranks every
# held-out question's union of the D65 2x2 candidate lists (stage2/grid/union_cands.json), so the
# same scores fill every list; seed 0 also ranks with the adapter off (untuned 0.6B).
# Copies back to data/processed/train_search/runs/<tag>-s<seed>/, then:
#   uv run python -m slim.eval.stage2 grid_from_ranked <tag>   (writes scores-06b*.json + report)
# Run: bash runs/runpod/rerank_06b.sh     env: GPUS, CLOUD (SECURE), MAX_H (3)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 PCIe,NVIDIA H100 NVL}
PROC=data/processed
TAG="$(date +%Y%m%d-%H%M)-$(git rev-parse --short HEAD)-06b"
SEEDS=(0 1 2)

pod_up makor-rerank-06b "$GPUS" "${CLOUD:-SECURE}" ${#SEEDS[@]} 60 "${MAX_H:-3}"
echo "shipping code and data (held-out questions are ranked, never trained on)"
tar czf - runs/modal_jobs/train_4b.py $PROC/rerank_train_negs.jsonl $PROC/rerank_train_v2.jsonl \
  $PROC/train_search/modal/pages.json $PROC/stage2/grid/union_cands.json \
  $PROC/stage2/grid/union_pages.json |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
"${SSH[@]}" "cat > /app/go.py" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "/app/runs/modal_jobs")
import train_4b  # noqa: E402
from train_4b import train  # noqa: E402

train_4b.runs_vol = type("NoVolume", (), {"commit": staticmethod(lambda: None)})  # off Modal
train_4b.REPO = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
train_4b.CFG["scales"] = [1.0]

seed, tag, smoke = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
train_4b.CFG["rank_base"] = seed == 0
d = Path("/app/data/processed")
groups = [json.loads(x) for x in (d / "rerank_train_negs.jsonl").open(encoding="utf-8")]
pages = json.loads((d / "train_search/modal/pages.json").read_text(encoding="utf-8"))
pages |= json.loads((d / "stage2/grid/union_pages.json").read_text(encoding="utf-8"))
union = json.loads((d / "stage2/grid/union_cands.json").read_text(encoding="utf-8"))
qs = [json.loads(x) for x in (d / "rerank_train_v2.jsonl").open(encoding="utf-8")]
held = [{"qid": q["id"], "question": q["question"], "cands": union[q["id"]]}
        for q in qs if q["held_out"]]
assert len(held) == 504 and not any(g["id"].split("_", 1)[0] in
    ("jerusalem", "ayalon", "meitav") for g in groups)
if smoke:
    groups, held = groups[: smoke * 8], held[:smoke]
res = train.local(1.0, groups, pages, held, tag, seed)
out = Path(f"/runs/{tag}")
for name, r in res["ranked"].items():
    (out / f"frac1.0-{name}.json").write_text(json.dumps(r), encoding="utf-8")
(out / "frac1.0-meta.json").write_text(json.dumps(res["meta"] | {"model": train_4b.REPO}, indent=1))
print("wrote", out, flush=True)
EOF
"${SSH[@]}" bash -s -- "$TAG" "${SEEDS[@]}" <<'EOF'
set -e
TAG=$1; shift
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
CUDA_VISIBLE_DEVICES=0 python go.py 0 "$TAG-smoke" 2 > smoke.log 2>&1 \
  || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -2 smoke.log
g=0
for s in "$@"; do
  CUDA_VISIBLE_DEVICES=$g nohup python go.py "$s" "$TAG-s$s" 0 > "run-s$s.log" 2>&1 &
  g=$((g + 1))
done
EOF
echo "training seeds ${SEEDS[*]}; polling every 5 min"
# [g]o.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[g]o.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-s*.log; do echo \$f \$(grep -E 'group [0-9]+/' \$f | tail -1); done" || true
done
for s in "${SEEDS[@]}"; do
  "${SSH[@]}" "tail -2 /app/run-s$s.log"
  "${SSH[@]}" "tar czf - -C /runs $TAG-s$s" | tar xzf - -C "$PROC/train_search/runs"
done
echo "TAG=$TAG"
