# Shared RunPod helpers, sourced by the runs/runpod/*.sh jobs (rerank_seeds.sh and
# score_grid.sh still carry their own copy). Needs RUNPOD_API_KEY in .env.
#   pod_up NAME GPUS CLOUD GPU_COUNT DISK_GB MAX_H  -> sets POD, SSH (array); terminates on exit
#   env DATA_CENTER (optional) pins the data center, e.g. EUR-IS-2: without it RunPod may place
#   the pod where this machine reaches it badly (OC-AU-1: 700 ms, 25% loss, uploads stall)
export RUNPOD_API_KEY=$(grep -E '^RUNPOD_API_KEY=' .env | cut -d= -f2- | tr -d '"\r')
IMAGE=${IMAGE:-runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04}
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

POD="" T0="" TMP=$(mktemp -d)
pod_cleanup() {
  [ -n "$POD" ] && gql 'mutation($i: PodTerminateInput!) { podTerminate(input: $i) }' \
    "{\"i\": {\"podId\": \"$POD\"}}" >/dev/null && echo "pod $POD terminated"
  [ -n "$T0" ] && echo "pod lifetime $(( $(date +%s) - T0 )) s"
  rm -rf "$TMP"
}
trap pod_cleanup EXIT

pod_up() {
  local name=$1 gpus=$2 cloud=$3 count=$4 disk=$5 max_h=$6
  ssh-keygen -q -t ed25519 -N "" -f "$TMP/key"
  local deadline vars out addr=""
  deadline=$(python -c "import datetime as d; print((d.datetime.now(d.timezone.utc)
    + d.timedelta(hours=$max_h)).strftime('%Y-%m-%dT%H:%M:%SZ'))")
  vars=$(python -c "import json,sys; print(json.dumps({'i': {'name': '$name',
    'imageName': '$IMAGE', 'gpuTypeIdList': '$gpus'.split(','), 'gpuCount': $count,
    'cloudType': '$cloud', 'containerDiskInGb': $disk, 'volumeInGb': 0, 'ports': '22/tcp',
    'startSsh': True, 'supportPublicIp': True, 'terminateAfter': '$deadline',
    'minCudaVersion': '${MIN_CUDA:-12.8}',
    **({'dataCenterId': '${DATA_CENTER:-}'} if '${DATA_CENTER:-}' else {}),
    'env': [{'key': 'PUBLIC_KEY', 'value': open(sys.argv[1]).read().strip()}]}}))" "$TMP/key.pub")
  out=$(gql 'mutation($i: PodFindAndDeployOnDemandInput) {
    podFindAndDeployOnDemand(input: $i) { id costPerHr machine { gpuDisplayName } } }' "$vars")
  POD=$(echo "$out" | json "d['podFindAndDeployOnDemand']['id']" | tr -d '\r')
  T0=$(date +%s)
  echo "pod $POD: $(echo "$out" | json "d['podFindAndDeployOnDemand']")"
  echo "terminates by $deadline at the latest; waiting for SSH"
  for _ in $(seq 90); do
    sleep 10
    addr=$(gql 'query($i: PodFilter) { pod(input: $i) { runtime { ports {
      ip isIpPublic privatePort publicPort } } } }' "{\"i\": {\"podId\": \"$POD\"}}" | python -c "
import json,sys
rt = json.load(sys.stdin)['pod']['runtime'] or {}
p = [p for p in rt.get('ports') or [] if p['privatePort'] == 22 and p['isIpPublic']
     and p.get('ip') and p.get('publicPort')]
print(f\"{p[0]['ip']}:{p[0]['publicPort']}\" if p else '')" | tr -d '\r\n') || true
    [[ "$addr" =~ ^[0-9.]+:[0-9]+$ ]] && break
  done
  [[ "$addr" =~ ^[0-9.]+:[0-9]+$ ]] || { echo "pod never exposed SSH (last: '$addr')"; exit 1; }
  SSH=(ssh -i "$TMP/key" -p "${addr#*:}" -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30
    "root@${addr%:*}")
  for _ in $(seq 60); do "${SSH[@]}" true 2>/dev/null && break; sleep 5; done
  "${SSH[@]}" true || { echo "ssh never answered"; exit 1; }
}
