#!/usr/bin/env bash
# First-stage embedder comparison (D63) on a throwaway Vultr A16 slice (16 GB, T4-class), for
# when Kaggle's queue is stuck. Runs runs/kaggle/embed/slim-embed.py unchanged: the VM gets the
# same /kaggle/input and /kaggle/working layout. Copies the vectors back, then destroys the VM
# and its SSH key on any exit.
# Needs VULTR_API_KEY in .env, and the dev input from
#   uv run python -m slim.eval.embed_compare dev_corpus data/processed/search_test/embed_in
# Run: bash runs/embed_vultr.sh [model names]   (vectors land in data/processed/search_test/embed_out)
set -euo pipefail
cd "$(dirname "$0")/.."
VULTR_API_KEY=$(grep -E '^VULTR_API_KEY=' .env | cut -d= -f2- | tr -d '"\r')
API=https://api.vultr.com/v2
OUT=data/processed/search_test/embed_out
api() { curl -s --fail-with-body -H "Authorization: Bearer $VULTR_API_KEY" -H "Content-Type: application/json" "$@"; }
TMP=$(mktemp -d)
ssh-keygen -q -t ed25519 -N "" -f "$TMP/key"
KEY_ID="" VM_ID="" T0=""
cleanup() {
  [ -n "$VM_ID" ] && api -X DELETE "$API/instances/$VM_ID" && echo "VM deleted"
  [ -n "$KEY_ID" ] && api -X DELETE "$API/ssh-keys/$KEY_ID" && echo "ssh key deleted"
  [ -n "$T0" ] && echo "VM lifetime $(( $(date +%s) - T0 )) s (plan vcg-a16-6c-60g-16vram)"
  rm -rf "$TMP"
}
trap cleanup EXIT
json() { python -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

KEY_ID=$(api -X POST "$API/ssh-keys" \
  -d "{\"name\":\"slim-embed\",\"ssh_key\":\"$(cat "$TMP/key.pub")\"}" | json "d['ssh_key']['id']")
for region in fra ewr lhr ord; do
  VM_ID=$(api -X POST "$API/instances" -d "{\"region\":\"$region\",
    \"plan\":\"vcg-a16-6c-60g-16vram\",\"os_id\":2284,\"label\":\"slim-embed\",
    \"sshkey_id\":[\"$KEY_ID\"],\"backups\":\"disabled\"}" | json "d['instance']['id']") && break
  VM_ID=""
done
[ -n "$VM_ID" ] || { echo "no region could deploy the A16"; exit 1; }
T0=$(date +%s)
echo "VM $VM_ID created in $region, waiting for it to boot"
for _ in $(seq 90); do
  sleep 10  # the API can briefly 404 a new VM or rate-limit polls; treat both as "not yet"
  read -r IP STATE < <(curl -s -H "Authorization: Bearer $VULTR_API_KEY" "$API/instances/$VM_ID" |
    python -c "import json,sys
try: i = json.load(sys.stdin)['instance']; print(i['main_ip'], i['server_status'])
except Exception: print('0.0.0.0 wait')")
  [ "$STATE" = ok ] && [ "$IP" != 0.0.0.0 ] && break
done
SSH=(ssh -i "$TMP/key" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
  -o ServerAliveInterval=30 "root@$IP")
for _ in $(seq 60); do "${SSH[@]}" true 2>/dev/null && break; sleep 5; done

tar czf - -C runs/kaggle/embed slim-embed.py | "${SSH[@]}" "mkdir -p /app && tar xzf - -C /app"
tar czf - -C data/processed/search_test/embed_in corpus.jsonl questions.jsonl |
  "${SSH[@]}" "mkdir -p /kaggle/input/makor-search-corpus && tar xzf - -C /kaggle/input/makor-search-corpus"
tar czf - -C data/processed/train_search/kaggle corpus.jsonl questions.jsonl |
  "${SSH[@]}" "mkdir -p /kaggle/input/slim-train-corpus /kaggle/working && tar xzf - -C /kaggle/input/slim-train-corpus"
"${SSH[@]}" bash -s -- "$@" <<'EOF'
set -e
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=/root/.local/bin:$PATH
cd /app && uv venv -q -p 3.12
uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -q pip numpy pillow sentence-transformers
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
nohup .venv/bin/python slim-embed.py "$@" > /kaggle/working/run.log 2>&1 &
EOF
echo "running; polling the log"
until "${SSH[@]}" "grep -q 'all done' /kaggle/working/run.log || ! pgrep -f slim-embed.py >/dev/null"; do
  sleep 60
done
"${SSH[@]}" "grep -v Warning /kaggle/working/run.log | tail -20"
mkdir -p "$OUT"
"${SSH[@]}" "tar czf - -C /kaggle/working ." | tar xzf - -C "$OUT"
echo "vectors in $OUT"
