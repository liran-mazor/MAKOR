#!/usr/bin/env bash
# Paper 3 parity follow-up (D89): page-vector drift check on one throwaway RunPod L40S.
# Inputs in data/processed/serve_parity/drift_inputs (pages.json, pdfs.txt, hf.npy, vllm.npy).
# Run: bash runs/runpod/vision_drift.sh   (env: GPUS, CLOUD (COMMUNITY), MAX_H (1))
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA L40S}
IN=data/processed/serve_parity/drift_inputs
ADAPTER=data/processed/vision_pilot/pilot-35-4b/adapter
OUT=data/processed/serve_parity/drift
SHA=$(git rev-parse HEAD)
mkdir -p "$OUT"

pod_up makor-p3-drift "$GPUS" "${CLOUD:-COMMUNITY}" 1 60 "${MAX_H:-1}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
tar czf - pyproject.toml README.md src/slim runs/runpod/vision_drift.py "$ADAPTER" \
  "$IN/pages.json" $(cat "$IN/pdfs.txt" | tr -d '\r') |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e
"${SSH[@]}" bash -s <<'EOF'
set -euo pipefail
cd /app
set -a; . ./.env; set +a
mkdir -p inputs/pdfs /out && mv data/raw/*.pdf inputs/pdfs/ && cp data/processed/serve_parity/drift_inputs/pages.json inputs/
cp -r data/processed/vision_pilot/pilot-35-4b/adapter /app/adapter
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
uv pip install -q "vllm==0.34.0" "transformers==5.22.0" "peft==0.22.0" pillow pyyaml numpy \
  safetensors flash-linear-attention pymupdf 2>&1 | tail -2
uv pip install -q --no-deps /app 2>&1 | tail -1
python runs/runpod/vision_drift.py 2>&1 | tee /out/run.log | tail -20
EOF
RC=$?
"${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'commit': '$SHA', 'gpu_type': '$GPUS', 'usd_per_hr': $RATE,
  'gpu_hours': $HOURS, 'usd': round($RATE * $HOURS, 2), 'exit_code': $RC},
  open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
exit "$RC"
