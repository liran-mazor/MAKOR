#!/usr/bin/env bash
# D65 2x2: score data/processed/stage2/grid/cands.jsonl with one or more rerankers on a throwaway
# RunPod pod (one GPU), through the exact scoring code of runs/modal_jobs/eval_4b.py run via
# Modal's Function.local (no Modal account or cloud involved). A 2-question smoke run goes first.
# Each NAME=ADAPTER writes stage2/grid/scores-NAME.json; an empty ADAPTER is the untuned reranker.
# ADAPTER is a run path under data/processed/train_search/runs/ that holds adapter/.
# The pod is terminated on any exit, plus a terminateAfter deadline of MAX_H hours.
# Needs RUNPOD_API_KEY in .env. Run:
#   bash runs/runpod/score_grid.sh base= s0=20261120-1412-2568b7b/frac1.0
#   env: MAX_H (default 4), CLOUD (SECURE), GPUS (NVIDIA A40)
set -euo pipefail
cd "$(dirname "$0")/../.."
MAX_H=${MAX_H:-4}
CLOUD=${CLOUD:-SECURE}
GPUS=${GPUS:-NVIDIA A40}
IMAGE=runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04
PROC=data/processed
RUNS=$PROC/train_search/runs
GRID=$PROC/stage2/grid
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

ADAPTERS=()
for a in "$@"; do p=${a#*=}; [ -n "$p" ] && ADAPTERS+=("$RUNS/$p/adapter"); done
for d in "${ADAPTERS[@]}"; do [ -f "$d/adapter_config.json" ] || { echo "missing $d"; exit 1; }; done
[ -f "$GRID/cands.jsonl" ] || { echo "run: uv run python -m slim.eval.stage2 grid_cands"; exit 1; }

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
VARS=$(python -c "import json,sys; print(json.dumps({'i': {'name': 'makor-score-grid',
  'imageName': '$IMAGE', 'gpuTypeIdList': '$GPUS'.split(','), 'gpuCount': 1,
  'cloudType': '$CLOUD', 'containerDiskInGb': 60, 'volumeInGb': 0, 'ports': '22/tcp',
  'startSsh': True, 'supportPublicIp': True, 'terminateAfter': '$DEADLINE',
  'minCudaVersion': '12.8',
  'env': [{'key': 'PUBLIC_KEY', 'value': open(sys.argv[1]).read().strip()}]}}))" "$TMP/key.pub")
OUT=$(gql 'mutation($i: PodFindAndDeployOnDemandInput) {
  podFindAndDeployOnDemand(input: $i) { id costPerHr machine { gpuDisplayName } } }' "$VARS")
POD=$(echo "$OUT" | json "d['podFindAndDeployOnDemand']['id']" | tr -d '\r')
T0=$(date +%s)
echo "pod $POD: $(echo "$OUT" | json "d['podFindAndDeployOnDemand']")"
echo "terminates by $DEADLINE at the latest; waiting for SSH"
ADDR=""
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
SSH=(ssh -i "$TMP/key" -p "${ADDR#*:}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
  -o LogLevel=ERROR -o ServerAliveInterval=30 "root@${ADDR%:*}")
for _ in $(seq 60); do "${SSH[@]}" true 2>/dev/null && break; sleep 5; done
"${SSH[@]}" true || { echo "ssh never answered"; exit 1; }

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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
first=$1; python go.py smoke "${first#*=}" 2 > smoke.log 2>&1 || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -1 smoke.log
nohup bash -c 'for a in "$@"; do python go.py "${a%%=*}" "${a#*=}" 0 > "run-${a%%=*}.log" 2>&1 || exit 1; done' _ "$@" \
  > all.log 2>&1 &
EOF
echo "scoring $*; polling every 5 min"
# [g]o.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[g]o.py|[f]or a in' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-*.log; do echo \$f \$(grep -E 'question [0-9]+/' \$f | tail -1); done" || true
done
for a in "$@"; do
  n=${a%%=*}
  "${SSH[@]}" "tail -2 /app/run-$n.log"
  "${SSH[@]}" "cat /app/scores-$n.json" > "$GRID/scores-$n.json"
  python -c "import json,sys; print(sys.argv[1], len(json.load(open(sys.argv[1]))), 'questions')" "$GRID/scores-$n.json"
done
