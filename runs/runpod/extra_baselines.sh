#!/usr/bin/env bash
# Exploratory paper-2 baselines added after the sealed look (2026-12-04; slim.eval.runpod_extra).
# One throwaway pod per part, named makor-p2-extra-<part>, terminated on exit:
#   a  H100 80GB: Qwen3-Reranker-0.6B setup check, Qwen3-Reranker-8B, harrier-oss-v1-27b
#   b  L40S:      the Hebrew Semantic Retrieval 1st-place pipeline
# Outputs come back to data/processed/extra_runpod/out_<part>/ (with job.json: GPU, $/hr, hours).
# Run: uv run python -m slim.eval.runpod_extra prep; bash runs/runpod/extra_baselines.sh a|b
#      env: GPUS, CLOUD (COMMUNITY), MAX_H (a 6, b 6), JOBS (override the part's job list)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env. Sealed files are shipped, never printed.
set -euo pipefail
cd "$(dirname "$0")/../.."
PART=$1
source runs/runpod/pod.sh
IN=data/processed/extra_runpod/in
OUT=data/processed/extra_runpod/out_$PART
[ -s "$IN/b2_qs.jsonl" ] || { echo "run: uv run python -m slim.eval.runpod_extra prep"; exit 1; }
if [ "$PART" = a ]; then
  GPUS=${GPUS:-NVIDIA H100 PCIe,NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB,NVIDIA H100 NVL}
  JOBS=${JOBS:-check06b qwen8b harrier}; DISK=200
else
  GPUS=${GPUS:-NVIDIA L40S,NVIDIA RTX 6000 Ada Generation,NVIDIA L40}
  JOBS=${JOBS:-hebsr}; DISK=80
fi
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff --quiet HEAD -- src runs && echo false || echo true)
mkdir -p "$OUT"
STAGE=$(mktemp -d)
cp "$IN"/b2_qs.jsonl "$IN"/held_corpus.jsonl "$IN"/sealed_cands.json "$STAGE"/
cp data/processed/sealed_run/dev/corpus.jsonl "$STAGE"/dev_corpus.jsonl
cp data/processed/test/sealed_run/corpus.jsonl "$STAGE"/sealed_corpus.jsonl
cp data/processed/test/sealed_run/questions.jsonl "$STAGE"/sealed_questions.jsonl

pod_up "makor-p2-extra-$PART" "$GPUS" "${CLOUD:-COMMUNITY}" 1 "$DISK" "${MAX_H:-6}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr machine { gpuDisplayName } } }' \
  "{\"i\": {\"podId\": \"$POD\"}}")
GPU=$(echo "$RATE" | json "d['pod']['machine']['gpuDisplayName']" | tr -d '\r')
RATE=$(echo "$RATE" | json "d['pod']['costPerHr']" | tr -d '\r')
echo "shipping code and inputs to $GPU at \$$RATE/hr"
tar czf - src/slim runs/runpod/extra_baselines.py | "${SSH[@]}" "mkdir -p /app/in /out && tar xzf - --no-same-owner -C /app"
tar czf - -C "$STAGE" . | "${SSH[@]}" "tar xzf - --no-same-owner -C /app/in"
rm -rf "$STAGE"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e
"${SSH[@]}" bash -s -- $JOBS <<'EOF'
set -uo pipefail
cd /app
set -a; . ./.env; set +a
export PYTHONPATH=/app/src HF_HUB_ENABLE_HF_TRANSFER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q "transformers==5.23.0" "sentence-transformers>=5.4.1" accelerate bm25s \
  scikit-learn hf_transfer 2>&1 | tail -1
python -c "import torch, transformers, sentence_transformers as s; print(torch.__version__, transformers.__version__, s.__version__)"
RC=0
for job in "$@"; do
  echo "== $job $(date -u +%H:%M:%S)"
  python runs/runpod/extra_baselines.py "$job" > "/out/$job.log" 2>&1 || { RC=1; echo "FAILED $job"; }
  grep -v "it/s\]" "/out/$job.log" | tail -4
done
exit $RC
EOF
RC=$?
"${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'part': '$PART', 'jobs': '$JOBS', 'commit': '$SHA', 'dirty': $( [ "$DIRTY" = true ] && echo True || echo False ),
  'gpu_type': '$GPU', 'usd_per_hr': $RATE, 'gpu_hours': $HOURS,
  'usd': round($RATE * $HOURS, 2), 'exit_code': $RC}, open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
exit "$RC"
