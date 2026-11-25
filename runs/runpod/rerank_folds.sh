#!/usr/bin/env bash
# D65 step 9: the D52 reranker recipe trained 3 times, each on two of the three company folds
# (src/slim/eval/misses.py FOLDS), ranking the left-out fold's questions on their hybrid+ctx
# top 50. One RunPod pod, one GPU per fold, through train_4b.train via Function.local.
# Held-out reports are never shipped. Copies back rankings, meta and adapters to
# data/processed/train_search/runs/<tag>/f{1,2,3}/, then: python -m slim.eval.misses report DIR
# Run: bash runs/runpod/rerank_folds.sh     env: GPUS, CLOUD (SECURE), MAX_H (5)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 PCIe,NVIDIA H100 NVL}
PROC=data/processed
TAG="$(date +%Y%m%d-%H%M)-$(git rev-parse --short HEAD)-folds"
FOLDS=$(uv run python -c "import json; from slim.eval.misses import FOLDS; print(json.dumps(FOLDS))")

pod_up makor-rerank-folds "$GPUS" "${CLOUD:-SECURE}" 3 80 "${MAX_H:-5}"
echo "shipping code and training data (no held-out pages)"
tar czf - runs/modal_jobs/train_4b.py $PROC/rerank_train_negs.jsonl $PROC/rerank_train_v2.jsonl \
  $PROC/train_search/modal/pages.json $PROC/train_search/hybrid+ctx.json |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
"${SSH[@]}" "cat > /app/folds.json" <<<"$FOLDS"
"${SSH[@]}" "cat > /app/go.py" <<'EOF'
# One fold: train on the other folds' training questions, rank this fold's (never held-out).
import json, sys
from pathlib import Path
sys.path.insert(0, "/app/runs/modal_jobs")
import train_4b  # noqa: E402
from train_4b import train  # noqa: E402

train_4b.runs_vol = type("NoVolume", (), {"commit": staticmethod(lambda: None)})  # off Modal
train_4b.CFG["scales"] = [1.0]  # only the full adapter ranks the fold

fold, tag, smoke = sys.argv[1], sys.argv[2], int(sys.argv[3])
inside = set(json.load(open("/app/folds.json"))[fold])
co = lambda qid: qid.split("_", 1)[0]  # noqa: E731
d = Path("/app/data/processed/train_search")
qs = [json.loads(x) for x in (d.parent / "rerank_train_v2.jsonl").open(encoding="utf-8")]
qs = [q for q in qs if not q["held_out"]]
groups = [json.loads(x) for x in (d.parent / "rerank_train_negs.jsonl").open(encoding="utf-8")]
groups = [g for g in groups if co(g["id"]) not in inside]
pages = json.loads((d / "modal" / "pages.json").read_text(encoding="utf-8"))
ranked = json.loads((d / "hybrid+ctx.json").read_text(encoding="utf-8"))
held = [{"qid": q["id"], "question": q["question"], "cands": ranked[q["id"]][:50]}
        for q in qs if co(q["id"]) in inside]
assert held and all(co(g["id"]) not in inside for g in groups)
print(fold, "train groups", len(groups), "fold questions", len(held), flush=True)
if smoke:
    groups, held = groups[: smoke * 8], held[:smoke]
res = train.local(1.0, groups, pages, held, tag, 0)
out = Path(f"/runs/{tag}")
for name, r in res["ranked"].items():
    (out / f"frac1.0-{name}.json").write_text(json.dumps(r), encoding="utf-8")
(out / "frac1.0-meta.json").write_text(json.dumps(res["meta"] | {"fold": fold}, indent=1))
print("wrote", out, flush=True)
EOF
"${SSH[@]}" bash -s -- "$TAG" <<'EOF'
set -e
TAG=$1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
CUDA_VISIBLE_DEVICES=0 python go.py f1 "$TAG-smoke" 2 > smoke.log 2>&1 \
  || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -2 smoke.log
g=0
for f in f1 f2 f3; do
  CUDA_VISIBLE_DEVICES=$g nohup python go.py $f "$TAG/$f" 0 > "run-$f.log" 2>&1 &
  g=$((g + 1))
done
EOF
echo "training folds; polling every 5 min"
# [g]o.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[g]o.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-f*.log; do echo \$f \$(grep -E 'group [0-9]+/' \$f | tail -1); done" || true
done
for f in f1 f2 f3; do "${SSH[@]}" "tail -2 /app/run-$f.log"; done
"${SSH[@]}" "tar czf - -C /runs $TAG" | tar xzf - -C "$PROC/train_search/runs"
uv run python -m slim.eval.misses report "$PROC/train_search/runs/$TAG"
