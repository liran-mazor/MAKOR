#!/usr/bin/env bash
# Jina reranker v3.5 on the 504 held-out questions (2026-12-04; slim.eval.jina_held), as the D77
# dev / sealed runs. One throwaway L40S-class pod named makor-p2-jina-held, terminated on exit.
# Jobs in order: check (10 dev questions vs the dev run's cached scores), 20, 50; each job's
# output is copied back as soon as it ends, to data/processed/jina_held/out/ (+ job.json: GPU,
# $/hr, hours, commit).
# Run: uv run python -m slim.eval.jina_held prep; bash runs/runpod/jina_held.sh
#      env: GPUS, CLOUD (COMMUNITY), MAX_H (2.6: the pod's hard stop), MAX_RATE (1.15 $/hr),
#      JOBS (check 20 50)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env. Held-out and dev inputs only; nothing sealed.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
IN=data/processed/jina_held/in
OUT=data/processed/jina_held/out
[ -s "$IN/held_qs.jsonl" ] || { echo "run: uv run python -m slim.eval.jina_held prep"; exit 1; }
GPUS=${GPUS:-NVIDIA L40S,NVIDIA RTX 6000 Ada Generation,NVIDIA L40}
JOBS=${JOBS:-check 20 50}
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff --quiet HEAD -- src runs && echo false || echo true)
mkdir -p "$OUT"

pod_up makor-p2-jina-held "$GPUS" "${CLOUD:-COMMUNITY}" 1 60 "${MAX_H:-2.6}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr machine { gpuDisplayName } } }' \
  "{\"i\": {\"podId\": \"$POD\"}}")
GPU=$(echo "$RATE" | json "d['pod']['machine']['gpuDisplayName']" | tr -d '\r')
RATE=$(echo "$RATE" | json "d['pod']['costPerHr']" | tr -d '\r')
echo "$GPU at \$$RATE/hr; hard stop after ${MAX_H:-2.6} h = \$$(python -c "print(round($RATE * ${MAX_H:-2.6}, 2))") at most"
python -c "import sys; sys.exit(0 if $RATE <= ${MAX_RATE:-1.15} else 1)" ||
  { echo "rate above \$${MAX_RATE:-1.15}/hr; stopping"; exit 1; }
tar czf - src/slim runs/runpod/jina_held.py | "${SSH[@]}" "mkdir -p /app/in /out && tar xzf - --no-same-owner -C /app"
tar czf - -C "$IN" . | "${SSH[@]}" "tar xzf - --no-same-owner -C /app/in"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" bash -s <<'EOF'
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q "transformers==5.23.0" accelerate bm25s hf_transfer 2>&1 | tail -1
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
EOF
RC=0
for job in $JOBS; do
  echo "== $job $(date -u +%H:%M:%S)"
  "${SSH[@]}" "cd /app && set -a && . ./.env && set +a && export PYTHONPATH=/app/src HF_HUB_ENABLE_HF_TRANSFER=1 &&
    python runs/runpod/jina_held.py $job > /out/$job.log 2>&1; rc=\$?; grep -v 'it/s\]' /out/$job.log | tail -3; exit \$rc" ||
    { RC=1; echo "FAILED $job"; }
  "${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
  if [ "$job" = check ] && [ "$RC" = 0 ]; then  # stop before the held-out jobs if the setup drifts
    uv run python -c "from slim.eval.jina_held import check; c = check(); print('dev check', c)
assert c['same_order'] >= 8 and c['max_abs_diff'] < 0.05, 'pod does not reproduce the dev run'" ||
      RC=1
  fi
  [ "$RC" = 0 ] || break
done
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'jobs': '$JOBS', 'commit': '$SHA', 'dirty': $( [ "$DIRTY" = true ] && echo True || echo False ),
  'pod': 'makor-p2-jina-held', 'gpu_type': '$GPU', 'usd_per_hr': $RATE, 'gpu_hours': $HOURS,
  'usd': round($RATE * $HOURS, 2), 'exit_code': $RC}, open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
exit "$RC"
