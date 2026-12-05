#!/usr/bin/env bash
# Paper 3 serving parity on dev (D89), one throwaway RunPod L40S: the page-image search LoRA
# through HF + PEFT and through the one-engine vLLM 0.34.0 build (slim.serve), every dev
# question against every page of its report. Vectors + timings come back to
# data/processed/serve_parity/<RUN>/; then
#   uv run python -m slim.eval.serve_parity report RUN
#   uv run --extra track python -m slim.eval.serve_parity wandb RUN
# Run: bash runs/runpod/serve_parity.sh RUN   (env: GPUS, CLOUD (COMMUNITY), MAX_H (5), SMOKE=1)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env; inputs from `slim.eval.serve_parity prepare`.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=$1
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA L40S}
IN=data/processed/serve_parity/inputs
ADAPTER=data/processed/vision_pilot/pilot-35-4b/adapter
OUT=data/processed/serve_parity/$RUN
SET=${SET:-dev}  # dev | dev_heldout (D89 enlarged set: `prepare heldout`)
PDFS=$IN/pdfs.txt; [ "$SET" = dev ] || PDFS=$IN/pdfs_$SET.txt
[ -s "$IN/$SET.json" ] || { echo "run: uv run python -m slim.eval.serve_parity prepare"; exit 1; }
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff --quiet HEAD -- src runs configs pyproject.toml && echo false || echo true)
mkdir -p "$OUT"

pod_up makor-p3-serving "$GPUS" "${CLOUD:-COMMUNITY}" 1 80 "${MAX_H:-5}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
echo "shipping code, adapter, inputs and $(wc -l < "$PDFS") PDFs"
tar czf - pyproject.toml README.md src/slim runs/runpod/serve_parity.py "$ADAPTER" \
  "$IN/$SET.json" $(cat "$PDFS" | tr -d '\r') |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e
"${SSH[@]}" bash -s -- "$SET" "${VISION_FP32:-1}" "${SMOKE:+--smoke}" <<'EOF'
set -euo pipefail
SET=$1
export VISION_FP32=$2
SMOKE=${3:-}  # last: ssh drops an empty argument
cd /app
set -a; . ./.env; set +a
mkdir -p inputs/pdfs /out && mv data/raw/*.pdf inputs/pdfs/ && cp "data/processed/serve_parity/inputs/$SET.json" inputs/dev.json
cp -r data/processed/vision_pilot/pilot-35-4b/adapter /app/adapter
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the PoC's set (vLLM 0.34.0 brings torch 2.14); slim itself installs the vLLM plugin entry point
uv pip install -q "vllm==0.34.0" "transformers==5.22.0" "peft==0.22.0" pillow pyyaml numpy \
  safetensors flash-linear-attention pymupdf 2>&1 | tail -2
uv pip install -q --no-deps /app 2>&1 | tail -1
python -c "import vllm, torch, transformers, peft; print(vllm.__version__, torch.__version__, transformers.__version__, peft.__version__)"
python -c "from importlib.metadata import entry_points as e; print([p.value for p in e(group='vllm.general_plugins')])"
# weights first, with a time limit and retries: a stalled hub download once hung the engine
# (2026-12-04: downloads with our token crawled at ~28 KB/s, anonymous ran ~11 MB/s; public model)
export HF_HUB_DISABLE_XET=1
for t in 1 2 3; do timeout 600 env -u HF_TOKEN hf download Qwen/Qwen3.5-4B --revision main >/dev/null && break
  echo "weight download try $t failed"; [ "$t" = 3 ] && exit 1; done
python runs/runpod/serve_parity.py render $SMOKE 2>&1 | tail -2
# watchdog: if the engine has not reached the first page chunk in 20 min, dump every Python
# process's stacks into the log (faulthandler on SIGABRT) instead of hanging until MAX_H
export PYTHONFAULTHANDLER=1
( sleep 1200; grep -q "^pages " /out/vllm.log || pkill -ABRT -f python ) >/dev/null 2>&1 &
WD=$!
python runs/runpod/serve_parity.py vllm $SMOKE 2>&1 | tee /out/vllm.log | grep -v "it/s" | tail -40
kill $WD 2>/dev/null || true
python runs/runpod/serve_parity.py hf $SMOKE 2>&1 | tee /out/hf.log | tail -20
EOF
RC=$?
"${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'set': '$SET', 'vision_fp32': '${VISION_FP32:-1}','commit': '$SHA', 'dirty': $( [ "$DIRTY" = true ] && echo True || echo False ),
  'gpu_type': '$GPUS', 'usd_per_hr': $RATE, 'gpu_hours': $HOURS,
  'usd': round($RATE * $HOURS, 2), 'exit_code': $RC}, open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
exit "$RC"
