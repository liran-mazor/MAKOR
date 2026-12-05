#!/usr/bin/env bash
# Harness job (slim.eval.harness_job, D54) on a throwaway RunPod L40S pod, with the python tool
# inside nsjail (D57): unlike Modal's gVisor, a pod can run the jail, so it is checked first and
# the run stops if the jail does not work (JAIL=0 skips it). Ships code, the frozen page set and
# the reranker adapter over SSH, runs the job, copies the records back, and terminates the pod on
# any exit. The pod also carries a terminateAfter deadline (MAX_H hours), in case this script
# dies with the laptop.
# Needs RUNPOD_API_KEY in .env and the adapter in data/processed/rerank_adapter/<adapter>/adapter
#   (uvx modal volume get slim-rerank-runs <adapter>/adapter data/processed/rerank_adapter/<adapter>/)
# Run: bash runs/runpod/harness.sh <variants> [--k 3 --segment all --smoke 2 --model gemma4-e4b ...]
#   env: ADAPTER (default 06b-s0, the 0.6B of D70; 20261120-1412-2568b7b/frac1.0 = the old D52 4B), MAX_H (default 6), JAIL (1), CLOUD (SECURE),
#   SEARCH (r3 = D67's trained embedder, reranker reads 20; r2 = BGE-M3, reranker reads 50;
#   base = BGE-M3, reranker reads 20), ADAPTER=none for the untrained 0.6B reranker (D72)
set -euo pipefail
cd "$(dirname "$0")/../.."
VARIANTS=$1
shift
ADAPTER=${ADAPTER:-06b-s0}  # D70: the 0.6B for every stage
MAX_H=${MAX_H:-6}
JAIL=${JAIL:-1}
CLOUD=${CLOUD:-SECURE}
SEARCH=${SEARCH:-r3}
GPUS=${GPUS:-NVIDIA L40S}  # comma-separated fallbacks, all 48 GB (speed differs, results don't)
IMAGE=runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04
PROC=data/processed
[ "$ADAPTER" = none ] || [ -f "$PROC/rerank_adapter/$ADAPTER/adapter/adapter_model.safetensors" ] || {
  echo "adapter missing; see the header"; exit 1; }
export RUNPOD_API_KEY=$(grep -E '^RUNPOD_API_KEY=' .env | cut -d= -f2- | tr -d '"\r')
gql() {  # gql QUERY [VARIABLES_JSON] -> data as JSON; errors fail loudly
  python -c "
import json, os, sys, urllib.request
body = json.dumps({'query': sys.argv[1], 'variables': json.loads(sys.argv[2]) or {}}).encode()
req = urllib.request.Request('https://api.runpod.io/graphql', body, {'Content-Type':
    'application/json', 'Authorization': 'Bearer ' + os.environ['RUNPOD_API_KEY']})
r = json.load(urllib.request.urlopen(req, timeout=60))
if r.get('errors'): sys.exit('runpod: ' + json.dumps(r['errors'])[:500])
print(json.dumps(r['data']))" "$1" "${2:-null}"
}
json() { python -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

SHA=$(git rev-parse --short HEAD)
MODEL=qwen  # the --model argument, if any, names the run
for ((i = 1; i < $#; i++)); do [ "${!i}" = --model ] && { j=$((i + 1)); MODEL=${!j}; }; done
TAG="$(date +%Y%m%d-%H%M)-$SHA-$MODEL-runpod-${VARIANTS//,/+}"
[ "$SEARCH" = r3 ] && [ "$ADAPTER" = 06b-s0 ] || TAG="$TAG-$SEARCH-${ADAPTER////_}"  # D72 stacks
TMP=$(mktemp -d)
ssh-keygen -q -t ed25519 -N "" -f "$TMP/key"
POD="" T0=""
cleanup() {
  [ -n "$POD" ] && gql 'mutation($i: PodTerminateInput!) { podTerminate(input: $i) }' \
    "{\"i\": {\"podId\": \"$POD\"}}" >/dev/null && echo "pod $POD terminated"
  [ -n "$T0" ] && echo "pod lifetime $(( $(date +%s) - T0 )) s"
  rm -rf "$TMP"
}
trap cleanup EXIT

DEADLINE=$(python -c "import datetime as d; print((d.datetime.now(d.timezone.utc)
  + d.timedelta(hours=$MAX_H)).strftime('%Y-%m-%dT%H:%M:%SZ'))")
VARS=$(python -c "import json,sys; print(json.dumps({'i': {'name': 'makor-harness',
  'imageName': '$IMAGE', 'gpuTypeIdList': '$GPUS'.split(','), 'gpuCount': 1, 'cloudType': '$CLOUD',
  'containerDiskInGb': 120, 'volumeInGb': 0, 'ports': '22/tcp', 'startSsh': True,
  'supportPublicIp': True, 'terminateAfter': '$DEADLINE', 'minCudaVersion': '12.8',
  'env': [{'key': 'PUBLIC_KEY', 'value': open(sys.argv[1]).read().strip()}]}}))" "$TMP/key.pub")
POD=$(gql 'mutation($i: PodFindAndDeployOnDemandInput) {
  podFindAndDeployOnDemand(input: $i) { id costPerHr machine { gpuDisplayName } } }' "$VARS" |
  json "d['podFindAndDeployOnDemand']['id']")
T0=$(date +%s)
echo "pod $POD created (terminates by $DEADLINE at the latest), waiting for SSH"
POD=$(echo "$POD" | tr -d '\r')  # Windows python ends lines with \r
IP="" PORT="" ADDR=""
for _ in $(seq 90); do
  sleep 10
  ADDR=$(gql 'query($i: PodFilter) { pod(input: $i) { runtime { ports {
    ip isIpPublic privatePort publicPort } } } }' "{\"i\": {\"podId\": \"$POD\"}}" | python -c "
import json,sys
rt = json.load(sys.stdin)['pod']['runtime'] or {}
p = [p for p in rt.get('ports') or [] if p['privatePort'] == 22 and p['isIpPublic']
     and p.get('ip') and p.get('publicPort')]
print(f\"{p[0]['ip']}:{p[0]['publicPort']}\" if p else '')" | tr -d '\r\n') || true
  [[ "$ADDR" =~ ^[0-9.]+:[0-9]+$ ]] && break
done
[[ "$ADDR" =~ ^[0-9.]+:[0-9]+$ ]] || { echo "pod never exposed SSH (last: '$ADDR')"; exit 1; }
IP=${ADDR%:*} PORT=${ADDR#*:}
echo "ssh at $IP:$PORT"
SSH=(ssh -i "$TMP/key" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o LogLevel=ERROR -o ServerAliveInterval=30 "root@$IP")
for _ in $(seq 60); do "${SSH[@]}" true 2>/dev/null && break; sleep 5; done
"${SSH[@]}" true || { echo "ssh never answered"; exit 1; }

uv run python -c "from pathlib import Path; from slim.eval.harness_job import ctx_labels
ctx_labels(Path('$PROC'), Path('$PROC/page_labels_ctx.csv'))"  # Windows python: no /tmp
EMB="$PROC/search_test/bgem3/ids.json $PROC/search_test/bgem3/pages_ctx.npy"
[ "$SEARCH" = r3 ] && EMB="$PROC/embed_model/ft-b/model $PROC/search_test/embed_out/ft-b/dev"
ADAPTER_PATH="$PROC/rerank_adapter/$ADAPTER/adapter"
[ "$ADAPTER" = none ] && ADAPTER_PATH=""  # untrained 0.6B, pulled from Hugging Face on the pod
echo "shipping code and data"
# shellcheck disable=SC2086  # EMB is a list of paths
tar czf - src/slim tests/test_jail.py tests/test_sandbox.py data/dev_questions.csv \
  data/dev_cross_company.csv $PROC/context_lines.jsonl $EMB $PROC/vision/md $PROC/pages \
  $PROC/cell_edit $ADAPTER_PATH "$PROC/page_labels_ctx.csv" |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app && mv /app/$PROC/page_labels_ctx.csv /app/$PROC/page_labels.csv"
"${SSH[@]}" bash -s -- "$JAIL" "$PROC/rerank_adapter/$ADAPTER" "$TAG" "$VARIANTS" --search "$SEARCH" "$@" <<'EOF'
set -e
JAIL=$1 ADIR=$2 TAG=$3; shift 3
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export DEBIAN_FRONTEND=noninteractive
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=/root/.local/bin:$PATH
cd /app && uv venv -q -p 3.12
uv pip install -q vllm==0.34.0 bm25s sentence-transformers peft numpy pytest
.venv/bin/python -c "import torch, vllm; assert torch.cuda.is_available()
print('torch', torch.__version__, 'vllm', vllm.__version__, torch.cuda.get_device_name())"
if [ "$JAIL" = 1 ]; then  # the outer wall (D57); the run is refused if it does not hold
  apt-get update -qq >/dev/null
  apt-get install -y -qq autoconf bison flex gcc g++ git libprotobuf-dev libnl-route-3-dev \
    libtool make pkg-config protobuf-compiler >/dev/null
  git clone -q --depth 1 --branch 3.4 https://github.com/google/nsjail /opt/nsjail
  make -s -C /opt/nsjail -j8 >/dev/null 2>&1 && cp /opt/nsjail/nsjail /usr/bin/nsjail
  SLIM_NSJAIL=/usr/bin/nsjail PYTHONPATH=/app/src .venv/bin/python -m pytest -q -p no:cacheprovider \
    tests/test_jail.py tests/test_sandbox.py > /app/jail_tests.log 2>&1 \
    || { tail -30 /app/jail_tests.log; echo "JAIL FAILED"; exit 3; }
  tail -1 /app/jail_tests.log
  echo "export SLIM_NSJAIL=/usr/bin/nsjail" > /app/env.sh
else
  : > /app/env.sh
fi
. /app/env.sh
export PATH=/app/.venv/bin:$PATH  # vllm serve
case " $* " in  # vectors for pages the embedder has not seen yet (D69's new dev filings)
  *" --search r3 "*) EMBED=ft-b ;;
  *) EMBED=bgem3 ;;
esac
PYTHONPATH=/app/src .venv/bin/python -m slim.eval.embed_pages $EMBED 2>&1 | grep -vE "Warning|warn"
PYTHONPATH=/app/src nohup .venv/bin/python -m slim.eval.harness_job "$ADIR" \
  "/app/out/r2-$TAG.jsonl" "$@" > /app/run.log 2>&1 &
EOF
echo "running $VARIANTS ($*); polling the log every 2 min"
until "${SSH[@]}" "grep -q '^wrote ' /app/run.log || ! pgrep -f '[s]lim.eval.harness_job' >/dev/null"; do
  sleep 120
  "${SSH[@]}" "grep -E ' correct, | failed ' /app/run.log | tail -2" || true
done
"${SSH[@]}" "grep -vE 'INFO|WARNING' /app/run.log | tail -15"
if ! "${SSH[@]}" "grep -q '^wrote ' /app/run.log"; then  # job died or hung (the watchdog's stacks are in the log)
  mkdir -p "$PROC/harness/r2-$TAG.failed"
  "${SSH[@]}" "tar czf - -C /app out run.log" | tar xzf - -C "$PROC/harness/r2-$TAG.failed" || true
  echo "job ended without records; partial output and log in $PROC/harness/r2-$TAG.failed"; exit 1
fi
mkdir -p "$PROC/harness"
for try in 1 2 3 4 5; do  # the records exist only on the pod: never terminate before they land
  "${SSH[@]}" "tar czf - -C /app/out ." > "$TMP/out.tgz" && tar xzf "$TMP/out.tgz" -C "$PROC/harness"     && [ -s "$PROC/harness/r2-$TAG.jsonl" ] && break
  echo "copy attempt $try failed"; sleep 30
done
[ -s "$PROC/harness/r2-$TAG.jsonl" ] || { echo "records never copied: pod $POD stays up until $DEADLINE"; POD=""; exit 1; }
"${SSH[@]}" "cat /app/jail_tests.log 2>/dev/null | tail -1" > "$PROC/harness/r2-$TAG.jail.txt" || true
VDIR=$PROC/search_test/bgem3
[ "$SEARCH" = r3 ] && VDIR=$PROC/search_test/embed_out/ft-b/dev
"${SSH[@]}" "tar czf - -C /app $VDIR" | tar xzf - -C . || true  # vectors added on the pod, kept
ls -la "$PROC/harness" | grep "$TAG"
