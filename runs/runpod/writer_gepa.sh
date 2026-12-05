#!/usr/bin/env bash
# Paper 3 recipe arm (D89): GEPA tunes Qwen3.5-27B-FP8's writer instructions. The pod only
# serves the writer (vLLM 0.34 OpenAI server, same engine settings as writer_gen.py); GEPA,
# the checks and the Opus reflection run here, through an SSH tunnel, so no key leaves this
# machine. Then the seed and the tuned prompt are scored on the smoke report.
# Run: bash runs/runpod/writer_gepa.sh   (env: CALLS (200), MAX_H (5), GPUS, CLOUD,
#   STEPS ("run smoke"; v2: "oneshot run test" with GEPA_OUT=gepa2 GEPA_VAL_ALL=1))
# Needs RUNPOD_API_KEY, ANTHROPIC_API_KEY, WANDB_API_KEY in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
set -a && . ./.env && set +a
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H100 PCIe}
M=Qwen/Qwen3.5-27B-FP8
OUT=data/processed/writer_study/${GEPA_OUT:-gepa}
mkdir -p "$OUT"

pod_up makor-p3-gepa "$GPUS" "${CLOUD:-ALL}" 1 120 "${MAX_H:-5}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
echo "rate \$$RATE/hr"
"${SSH[@]}" bash -s <<EOF
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
uv pip install -q "vllm==0.34.0" "transformers==5.22.0" 2>&1 | tail -2
export HF_HUB_DISABLE_XET=1
for t in 1 2 3; do timeout 1800 hf download $M >/dev/null && break; echo "download try \$t failed"; done
nohup vllm serve $M --max-model-len 98304 --gpu-memory-utilization 0.9 --seed 0 \
  --max-num-seqs 256 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --port 8000 > /root/vllm.log 2>&1 &
EOF
n=${#SSH[@]}
"${SSH[@]:0:n-1}" -N -L 18000:127.0.0.1:8000 "${SSH[n-1]}" &
TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null; pod_cleanup' EXIT
for _ in $(seq 120); do
  curl -sf http://127.0.0.1:18000/v1/models >/dev/null && break
  sleep 15
done
curl -sf http://127.0.0.1:18000/v1/models >/dev/null || {
  "${SSH[@]}" "tail -30 /root/vllm.log"; echo "server never came up"; exit 1; }
echo "server up $(date -u +%H:%M)"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
for step in ${STEPS:-run smoke}; do
  if [ "$step" = run ]; then
    uv run python -m slim.data.writer_gepa run http://127.0.0.1:18000 "${CALLS:-200}" 2>&1 |
      tee "$OUT/run.log" | grep -E "Iteration .*(score|Best)|tune |val scores|Error|Traceback" || true
  else
    uv run python -m slim.data.writer_gepa "$step" http://127.0.0.1:18000 2>&1 | tee "$OUT/$step.log"
  fi
done
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'model': '$M', 'commit': '$(git rev-parse HEAD)', 'dirty': True,
  'usd_per_hr': $RATE, 'gpu_hours': $HOURS, 'usd': round($RATE * $HOURS, 2)},
  open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
