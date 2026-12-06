#!/usr/bin/env bash
# Paper 3 writer study (D89): three local writers write Haiku's search training data on one
# RunPod H100, one after another (runs/runpod/writer_gen.py). Results come back to
# data/processed/writer_study/<writer>/ every 10 minutes and at the end; then per writer
#   uv run python -m slim.data.writer_study collect WRITER
# Run: bash runs/runpod/writer_gen.sh   (env: GPUS, CLOUD (ALL), MAX_H (10), WRITERS)
# Per writer: MODEL=NAME[=VENV[=MAX_LEN[=FLAGS]]]; VENV nightly = vLLM nightly (new archs);
# FLAGS comma list of WG_* env (TEXT_ONLY, TRUST). SMOKE_ONLY=1 stops every writer after the smoke.
# Top-up: `writer_study topup W`, then ARG=--topup JOB=job_topup.json WRITERS=M=W (one writer)
# Repair round trip: `writer_study repair W`, then ARG=--fix EXTRA="$OUT/W" WRITERS=M=W (one writer)
# Needs RUNPOD_API_KEY in .env; inputs from `slim.data.writer_study prepare`.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H100 PCIe}
OUT=data/processed/writer_study
WRITERS=${WRITERS:-"Qwen/Qwen3.5-4B=qwen35_4b Qwen/Qwen3.5-27B-FP8=qwen35_27b RedHatAI/gemma-4-31B-it-FP8-dynamic=gemma4_31b"}
[ -s "$OUT/inputs/ctx.jsonl" ] || { echo "run: uv run python -m slim.data.writer_study prepare"; exit 1; }
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff --quiet HEAD -- src runs configs pyproject.toml && echo false || echo true)

pod_up makor-p3-writers "$GPUS" "${CLOUD:-ALL}" 1 200 "${MAX_H:-10}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
echo "rate \$$RATE/hr; shipping code, pages and prompts"
tar czf - pyproject.toml src/slim runs/runpod/writer_gen.py data/processed/train_pages \
  data/processed/train_page_labels.csv "$OUT/inputs" ${EXTRA:-} |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
echo "$WRITERS" | "${SSH[@]}" "cat > /app/writers.txt"  # ssh would split a quoted argument
echo "${ARG:-altshuler_2024_FY}" | "${SSH[@]}" "cat > /app/arg.txt"
[ -n "${SMOKE_ONLY:-}" ] && "${SSH[@]}" "echo 'export WG_SMOKE_ONLY=1' > /app/env.sh" || "${SSH[@]}" "touch /app/env.sh"
"${SSH[@]}" bash -s <<'EOF'
set -euo pipefail
cd /app && mkdir -p /out
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
uv pip install -q "vllm==0.34.0" "transformers==5.22.0" bm25s numpy pyyaml 2>&1 | tail -2
python -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)"
if grep -q "=nightly" /app/writers.txt; then
  uv venv -q -p 3.12 /venv-nightly
  VIRTUAL_ENV=/venv-nightly uv pip install -q --pre vllm bm25s numpy pyyaml     --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match 2>&1 | tail -2
  /venv-nightly/bin/python -c "import vllm, transformers; print('nightly', vllm.__version__, transformers.__version__)" || true
fi
cat > /app/go.sh <<'GO'
. /app/env.sh; cd /app && export PYTHONPATH=/app/src HF_HUB_DISABLE_XET=1
for wm in $(cat /app/writers.txt); do
  IFS== read -r m n venv maxlen flags <<< "$wm"
  . "/venv${venv:+-$venv}/bin/activate"
  unset WG_MAX_LEN WG_TEXT_ONLY WG_TRUST
  [ -n "$maxlen" ] && export WG_MAX_LEN=$maxlen
  for f in ${flags//,/ }; do export "WG_$f=1"; done
  echo "=== $n ($m) $(date -u +%H:%M)"
  for t in 1 2 3; do timeout 1800 hf download "$m" >/dev/null && break; echo "download try $t failed"; done
  python runs/runpod/writer_gen.py "$m" "$n" "$(cat /app/arg.txt)" 2>&1 | grep -v "it/s" | tee "/out/$n.log" | tail -30
  rm -rf ~/.cache/huggingface/hub/models--"${m//\//--}"
done
echo "=== all done $(date -u +%H:%M)"; touch /out/ALLDONE
GO
nohup bash /app/go.sh > /out/run.log 2>&1 &
echo "started"
EOF
fetch() { "${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT" || true; }
until "${SSH[@]}" "test -e /out/ALLDONE" 2>/dev/null; do
  sleep 600
  "${SSH[@]}" true 2>/dev/null || { echo "pod gone"; break; }
  fetch
  "${SSH[@]}" "tail -3 /out/run.log" 2>/dev/null || true
done
fetch
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'writers': '$WRITERS', 'commit': '$SHA', 'dirty': $( [ "$DIRTY" = true ] && echo True || echo False ),
  'gpu_type': '$GPUS', 'usd_per_hr': $RATE, 'gpu_hours': $HOURS,
  'usd': round($RATE * $HOURS, 2)}, open('$OUT/${JOB:-job.json}', 'w'), indent=1)"
cat "$OUT/${JOB:-job.json}"
