#!/usr/bin/env bash
# Paper 3 serving-cost replay (D89 claim 2), one throwaway RunPod GPU: the frozen dev trace
# (slim.serve.trace) replayed against setup A (four models, four vLLM engines) and setup C (one
# Qwen3.5-4B engine, four LoRAs, slim.serve), one setup per process, through
# `python -m slim.serve.replay`. Results come back to data/processed/serving/<RUN>/; then
#   uv run --extra track python -m slim.serve.replay wandb data/processed/serving/RUN
# Run: bash runs/runpod/serve_bench.sh CONFIG RUN   (env: GPUS, CLOUD (COMMUNITY), MAX_H (2),
#   SETUPS ("C A"), VARIANTS ("": none; else names from the config's `grid`, each setup runs
#   once per variant in a fresh process), SETUP_MIN (45, time limit per setup and variant),
#   POD_NAME (makor-p3-serving), PAIRS (SETUP-VARIANT, e.g. C-exit16: after the replays that
#   variant scores the pairs of PAIRS_DATA (data/processed/p3_eval/teacher_check) through its
#   served rerank path, `slim.serve.replay pairs`; PAIRS_LIMIT questions, 0 = all),
#   EXTRA (more files to ship, e.g. a prefix check's dev pairs))
# Needs RUNPOD_API_KEY in .env (weights download anonymously).
set -euo pipefail
cd "$(dirname "$0")/../.."
CFG=$1 RUN=$2
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA L40S}
OUT=data/processed/serving/$RUN
TRACE=$(uv run python -c "import yaml; print(yaml.safe_load(open('$CFG', encoding='utf-8'))['trace'])" | tr -d '\r')
[ -s "$TRACE" ] || { echo "run: uv run --extra search python -m slim.serve.trace build"; exit 1; }
SETUPS=${SETUPS:-C A}
VARIANTS=${VARIANTS:-}
PAIRS=${PAIRS:-} PAIRS_DATA=${PAIRS_DATA:-data/processed/p3_eval/teacher_check}
PAIR_FILES=""
[ -z "$PAIRS" ] || PAIR_FILES="$PAIRS_DATA/cands.jsonl $PAIRS_DATA/pages.json"
for f in $PAIR_FILES; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
# every adapter (the setups', and the ones this run's variants swap in, page-first included), job
# config and model@revision the config names
read -r ADAPTERS JOBCFGS MODELS < <(uv run python -c "
import yaml; c = yaml.safe_load(open('$CFG', encoding='utf-8'))
e = [x for s in c['setups'].values() for x in s['engines'].values()]
pf = [c['grid'][v]['page_first'] for v in '$VARIANTS'.split() if 'page_first' in c['grid'][v]]
a = sorted({l['path'] for x in e for l in x['loras'].values()}
           | {l['path'] for v in '$VARIANTS'.split() for l in c['grid'][v].get('loras', {}).values()}
           | {x['adapter'] for x in pf})
j = sorted({p for s in c['jobs'].values() for p in s.values()} | {x['job'] for x in pf})
m = sorted({x['model'] + '@' + x['revision'] for x in e})
print(','.join(a), ','.join(j), ','.join(m))" | tr -d '\r')
SHA=$(git rev-parse HEAD)
DIRTY=$(git diff --quiet HEAD -- src runs configs pyproject.toml && echo false || echo true)
mkdir -p "$OUT"

for a in ${ADAPTERS//,/ }; do
  [ -s "$a/adapter_model.safetensors" ] || { echo "missing adapter $a"; exit 1; }
done
pod_up "${POD_NAME:-makor-p3-serving}" "$GPUS" "${CLOUD:-COMMUNITY}" 1 120 "${MAX_H:-2}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
echo "shipping code, config, trace and adapters"
# code and configs in one tar stream; the trace and the adapters (~1.5 GB) over many (pod.sh
# psend): one stream per adapter has crawled, and a stalled upload keeps a paid pod idle
"${SSH[@]}" "mkdir -p /app"
ship() { tar cf - "$@" | timeout 600 "${SSH[@]}" "tar xf - --no-same-owner -C /app"; }
ship pyproject.toml README.md src/slim "$CFG" ${JOBCFGS//,/ } \
  $(printf '%s/adapter_config.json ' ${ADAPTERS//,/ })
psend "$TRACE" $PAIR_FILES ${EXTRA:-} $(printf '%s/adapter_model.safetensors ' ${ADAPTERS//,/ })
set +e
# ssh joins arguments with spaces and drops empty ones: lists travel comma-separated, the one
# that may be empty goes last
"${SSH[@]}" bash -s -- "$CFG" "$MODELS" "$SHA" "${SETUPS// /,}" "${SETUP_MIN:-45}" \
  "${PAIRS:--}" "$PAIRS_DATA" "${PAIRS_LIMIT:-0}" "${VARIANTS// /,}" <<'EOF'
set -euo pipefail
CFG=$1 MODELS=${2//,/ } SETUPS=${4//,/ } SETUP_MIN=$5 PAIRS=$6 PAIRS_DATA=$7 PAIRS_LIMIT=$8
VARIANTS=${9:-} && VARIANTS=${VARIANTS//,/ }
export GIT_SHA=$3
cd /app && mkdir -p /out
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee /out/gpu.txt
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the parity run's set (vLLM 0.34.0 brings torch 2.14); slim installs the vLLM plugin entry points
uv pip install -q "vllm==0.34.0" "transformers==5.22.0" pillow pyyaml numpy safetensors \
  flash-linear-attention 2>&1 | tail -2
uv pip install -q --no-deps /app 2>&1 | tail -1
python -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)" | tee /out/versions.txt
# weights first, anonymous, time limit + retries (a throttled token once crawled at ~28 KB/s)
export HF_HUB_DISABLE_XET=1
get() {  # one model@revision, three tries
  for t in 1 2 3; do timeout 1500 hf download "${1%@*}" --revision "${1#*@}" >/dev/null &&
    { echo "downloaded $1"; return 0; }; echo "weight download try $t failed ($1)"; done
  return 1
}
PIDS=""
for m in $MODELS; do get "$m" & PIDS="$PIDS $!"; done  # in parallel
for p in $PIDS; do wait "$p"; done
export PYTHONFAULTHANDLER=1
# FlashInfer's top-k/top-p sampler JIT-compiles at engine start and its ninja build fails
# on this image (CUDA 12.8 toolkit, torch cu130): the PyTorch sampler in every engine
export VLLM_USE_FLASHINFER_SAMPLER=0
RC=0
for S in $SETUPS; do for V in ${VARIANTS:--}; do
  [ "$V" = - ] && V= TAG=$S || TAG=$S-$V
  # a run that hangs gets its stacks dumped (SIGABRT -> faulthandler) and the next one runs
  timeout -s ABRT "${SETUP_MIN}m" python -m slim.serve.replay run "$CFG" "$S" /out $V 2>&1 |
    tee "/out/$TAG.log" | { grep --line-buffered -E "engine |canary|c=|done|Error|Traceback" || true; } ||
    RC=1
  pkill -9 -f "EngineCore" 2>/dev/null || true; sleep 5
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done; done
if [ "$PAIRS" != - ]; then  # the dev pairs through one variant's served rerank path
  timeout -s ABRT "${SETUP_MIN}m" python -m slim.serve.replay pairs "$CFG" "${PAIRS%%-*}" /out \
    "$PAIRS_DATA" "${PAIRS#*-}" "$PAIRS_LIMIT" 2>&1 | tee "/out/${PAIRS}_pairs.log" |
    { grep --line-buffered -E "engine |canary|pairs|Error|Traceback" || true; } || RC=1
  pkill -9 -f "EngineCore" 2>/dev/null || true
fi
exit $RC
EOF
RC=$?
"${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python -c "import json; json.dump({'config': '$CFG', 'commit': '$SHA', 'dirty': $( [ "$DIRTY" = true ] && echo True || echo False ),
  'pod': '$POD', 'gpu_type': '$GPUS', 'usd_per_hr': $RATE, 'gpu_hours': $HOURS,
  'usd': round($RATE * $HOURS, 2), 'exit_code': $RC}, open('$OUT/job.json', 'w'), indent=1)"
cat "$OUT/job.json"
exit "$RC"
