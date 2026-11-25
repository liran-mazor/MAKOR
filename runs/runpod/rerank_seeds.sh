#!/usr/bin/env bash
# Seed repeats of the D52 reranker (LoRA on Qwen3-Reranker-4B, 100% of the training questions)
# for D65's 2x2, on one throwaway RunPod pod with one GPU per seed. Runs the exact training code
# of runs/modal_jobs/train_4b.py through Modal's Function.local (no Modal account or cloud
# involved), after a short smoke run on the pod. Copies back the held-out rankings, meta and
# adapters to data/processed/train_search/runs/<tag>-s<seed>/, then terminates the pod on any exit
# (plus a terminateAfter deadline of MAX_H hours in case the laptop dies).
# Needs RUNPOD_API_KEY in .env. Run: bash runs/runpod/rerank_seeds.sh 1 2
#   env: MAX_H (default 5), CLOUD (SECURE), GPUS (H100 80 GB fallbacks), MIN_CUDA (12.8)
set -euo pipefail
cd "$(dirname "$0")/../.."
SEEDS=("$@")
MAX_H=${MAX_H:-5}
CLOUD=${CLOUD:-SECURE}
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 PCIe,NVIDIA H100 NVL}
MIN_CUDA=${MIN_CUDA-12.8}  # MIN_CUDA= drops the host-driver filter; the smoke run catches a too-old driver
IMAGE=runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04
PROC=data/processed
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

TAG="$(date +%Y%m%d-%H%M)-$(git rev-parse --short HEAD)-runpod"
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
VARS=$(python -c "import json,sys; print(json.dumps({'i': {'name': 'makor-rerank-seeds',
  'imageName': '$IMAGE', 'gpuTypeIdList': '$GPUS'.split(','), 'gpuCount': ${#SEEDS[@]},
  'cloudType': '$CLOUD', 'containerDiskInGb': 80, 'volumeInGb': 0, 'ports': '22/tcp',
  'startSsh': True, 'supportPublicIp': True, 'terminateAfter': '$DEADLINE',
  'env': [{'key': 'PUBLIC_KEY', 'value': open(sys.argv[1]).read().strip()}]}
  | ({'minCudaVersion': '$MIN_CUDA'} if '$MIN_CUDA' else {})}))" "$TMP/key.pub")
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

echo "shipping code and data"
tar czf - runs/modal_jobs/train_4b.py $PROC/rerank_train_negs.jsonl $PROC/rerank_train_v2.jsonl \
  $PROC/train_search/modal/pages.json $PROC/train_search/hybrid+ctx.json |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
"${SSH[@]}" "cat > /app/go.py" <<'EOF'
# One seed of train_4b.train at 100% of the questions, run here through Function.local.
import json, sys
from pathlib import Path
sys.path.insert(0, "/app/runs/modal_jobs")
import train_4b  # noqa: E402
from train_4b import train  # noqa: E402

train_4b.runs_vol = type("NoVolume", (), {"commit": staticmethod(lambda: None)})  # off Modal

seed, tag, smoke = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
d = Path("/app/data/processed/train_search")
groups = [json.loads(x) for x in (d.parent / "rerank_train_negs.jsonl").open(encoding="utf-8")]
pages = json.loads((d / "modal" / "pages.json").read_text(encoding="utf-8"))
ranked = json.loads((d / "hybrid+ctx.json").read_text(encoding="utf-8"))
qs = [json.loads(x) for x in (d.parent / "rerank_train_v2.jsonl").open(encoding="utf-8")]
held = [{"qid": q["id"], "question": q["question"], "cands": ranked[q["id"]][:50]}
        for q in qs if q["held_out"]]
if smoke:
    groups, held = groups[: smoke * 8], held[:smoke]
res = train.local(1.0, groups, pages, held, tag, seed)
out = Path(f"/runs/{tag}")
for name, r in res["ranked"].items():
    (out / f"frac1.0-{name}.json").write_text(json.dumps(r), encoding="utf-8")
(out / "frac1.0-meta.json").write_text(json.dumps(res["meta"], indent=1))
print("wrote", out, flush=True)
EOF
"${SSH[@]}" bash -s -- "$TAG" "${SEEDS[@]}" <<'EOF'
set -e
TAG=$1; shift
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q transformers==5.23.0 peft==0.22.0 accelerate modal 2>&1 | tail -1
cd /app
python -c "import torch, transformers, peft; print('torch', torch.__version__,
  'transformers', transformers.__version__, 'peft', peft.__version__)"
CUDA_VISIBLE_DEVICES=0 python go.py "$1" "$TAG-smoke" 2 > smoke.log 2>&1 \
  || { tail -30 smoke.log; echo "SMOKE FAILED"; exit 3; }
tail -2 smoke.log
g=0
for s in "$@"; do
  CUDA_VISIBLE_DEVICES=$g nohup python go.py "$s" "$TAG-s$s" 0 > "run-s$s.log" 2>&1 &
  g=$((g + 1))
done
EOF
echo "running seeds ${SEEDS[*]}; polling every 5 min"
until "${SSH[@]}" "! pgrep -f '[g]o.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-s*.log; do echo \$f \$(grep -E 'group [0-9]+/' \$f | tail -1); done" || true
done
for s in "${SEEDS[@]}"; do
  "${SSH[@]}" "tail -3 /app/run-s$s.log"
  "${SSH[@]}" "tar czf - -C /runs $TAG-s$s" | tar xzf - -C "$PROC/train_search/runs"
done
ls "$PROC"/train_search/runs | grep "$TAG"
