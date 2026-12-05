#!/usr/bin/env bash
# score_grid.sh with one GPU per reranker, side by side (D65 2x2). Same scoring code
# (runs/modal_jobs/eval_4b.py via Function.local), same input data/processed/stage2/grid/cands.jsonl,
# same output stage2/grid/scores-NAME.json. Each NAME=ADAPTER gets its own GPU; an empty ADAPTER
# is the untuned reranker; ADAPTER is a run path under data/processed/train_search/runs/.
# Run: bash runs/runpod/score_par.sh base= s1=RUN/frac1.0 s2=RUN/frac1.0
#   env: GPUS, CLOUD (SECURE), MAX_H (4)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100-SXM4-80GB,NVIDIA A100 80GB PCIe}
RUNS=data/processed/train_search/runs
GRID=data/processed/stage2/grid
ADAPTERS=()
for a in "$@"; do p=${a#*=}; [ -n "$p" ] && ADAPTERS+=("$RUNS/$p/adapter"); done
for d in "${ADAPTERS[@]}"; do [ -f "$d/adapter_config.json" ] || { echo "missing $d"; exit 1; }; done

pod_up makor-score-par "$GPUS" "${CLOUD:-SECURE}" $# 60 "${MAX_H:-4}"
echo "shipping code, candidates and adapters"
tar czf - runs/modal_jobs/train_4b.py runs/modal_jobs/eval_4b.py "$GRID/cands.jsonl" \
  "${ADAPTERS[@]}" | "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
"${SSH[@]}" "mkdir -p /runs && cp -r /app/$RUNS/. /runs/ 2>/dev/null || true"
"${SSH[@]}" "cat > /app/go.py" <<'EOF'
# Score the 2x2 candidates with one reranker through eval_4b.score (adapter "" = untuned).
import json, sys
sys.path.insert(0, "/app/runs/modal_jobs")
from eval_4b import score  # noqa: E402

name, adapter, smoke = sys.argv[1], sys.argv[2], int(sys.argv[3])
qs = [json.loads(x) for x in open("/app/data/processed/stage2/grid/cands.jsonl", encoding="utf-8")]
res = score.local(qs[:smoke] if smoke else qs, adapter, 1.0)
open(f"/app/scores-{name}.json", "w").write(json.dumps(res))
print("wrote", name, len(res), flush=True)
EOF
"${SSH[@]}" bash -s -- "$@" <<'EOF'
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
first=$1; python go.py smoke "${first#*=}" 2 > smoke.log 2>&1 || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -1 smoke.log
g=0
for a in "$@"; do
  CUDA_VISIBLE_DEVICES=$g nohup python go.py "${a%%=*}" "${a#*=}" 0 > "run-${a%%=*}.log" 2>&1 &
  g=$((g + 1))
done
EOF
echo "scoring $*; polling every 5 min"
# [g]o.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[g]o.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-*.log; do echo \$f \$(grep -E 'question [0-9]+/' \$f | tail -1); done" || true
done
for a in "$@"; do
  n=${a%%=*}
  "${SSH[@]}" "tail -2 /app/run-$n.log"
  "${SSH[@]}" "cat /app/scores-$n.json" > "$GRID/scores-$n.json"
  python -c "import json,sys; print(sys.argv[1], len(json.load(open(sys.argv[1]))), 'questions')" "$GRID/scores-$n.json"
done
