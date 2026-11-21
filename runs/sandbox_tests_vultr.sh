#!/usr/bin/env bash
# Sandbox escape tests with both walls (audit hook + nsjail, D57) on a throwaway Vultr VM.
# A plain Linux VM, because nsjail cannot start inside Modal's gVisor containers.
# Needs VULTR_API_KEY in .env. Creates a 2-CPU Ubuntu 24.04 VM, runs pytest, destroys it.
# Run: bash runs/sandbox_tests_vultr.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VULTR_API_KEY=$(grep -E '^VULTR_API_KEY=' .env | cut -d= -f2- | tr -d '"\r')
API=https://api.vultr.com/v2
api() { curl -s --fail-with-body -H "Authorization: Bearer $VULTR_API_KEY" -H "Content-Type: application/json" "$@"; }
TMP=$(mktemp -d)
ssh-keygen -q -t ed25519 -N "" -f "$TMP/key"
KEY_ID="" VM_ID=""
cleanup() {
  [ -n "$VM_ID" ] && api -X DELETE "$API/instances/$VM_ID" && echo "VM deleted"
  [ -n "$KEY_ID" ] && api -X DELETE "$API/ssh-keys/$KEY_ID" && echo "ssh key deleted"
  rm -rf "$TMP"
}
trap cleanup EXIT
json() { python -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

KEY_ID=$(api -X POST "$API/ssh-keys" \
  -d "{\"name\":\"slim-sbx\",\"ssh_key\":\"$(cat "$TMP/key.pub")\"}" | json "d['ssh_key']['id']")
VM_ID=$(api -X POST "$API/instances" -d "{\"region\":\"fra\",\"plan\":\"vc2-2c-2gb\",\"os_id\":2284,
  \"label\":\"slim-sandbox-tests\",\"sshkey_id\":[\"$KEY_ID\"]}" | json "d['instance']['id']")
echo "VM $VM_ID created, waiting for it to boot"
for _ in $(seq 60); do
  sleep 10  # the API can briefly 404 a new VM or rate-limit polls; treat both as "not yet"
  read -r IP STATE < <(curl -s -H "Authorization: Bearer $VULTR_API_KEY" "$API/instances/$VM_ID" |
    python -c "import json,sys
try: i = json.load(sys.stdin)['instance']; print(i['main_ip'], i['server_status'])
except Exception: print('0.0.0.0 wait')")
  [ "$STATE" = ok ] && [ "$IP" != 0.0.0.0 ] && break
done
SSH=(ssh -i "$TMP/key" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "root@$IP")
for _ in $(seq 30); do "${SSH[@]}" true 2>/dev/null && break; sleep 5; done

tar czf - src/slim/__init__.py src/slim/sandbox tests/test_sandbox.py tests/test_jail.py \
  | "${SSH[@]}" "mkdir -p /app && tar xzf - -C /app && echo SECRET_IN_FILE > /app/.env"
"${SSH[@]}" bash -s <<'EOF'
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq autoconf bison flex gcc g++ git libprotobuf-dev libnl-route-3-dev libtool \
  make pkg-config protobuf-compiler python3-pytest >/dev/null
# not packaged in Ubuntu 24.04 or Debian trixie; built from a pinned release
git clone -q --depth 1 --branch 3.4 https://github.com/google/nsjail /opt/nsjail
make -s -C /opt/nsjail -j3 >/dev/null 2>&1 && cp /opt/nsjail/nsjail /usr/bin/nsjail
echo "kernel $(uname -r), $(nsjail --help 2>&1 | head -1), $(python3 --version)"
cd /app
SLIM_NSJAIL=/usr/bin/nsjail PYTHONPATH=/app/src python3 -m pytest -q -p no:cacheprovider -rA tests || true
EOF
