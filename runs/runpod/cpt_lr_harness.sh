#!/usr/bin/env bash
# Tool-call check of the LR sweep (D83 addendum) on one throwaway RunPod L40S (Secure): the frozen
# harness, variant b512, grep search, python tool inside nsjail, on the first N_Q dev questions,
# for each chat-vector model pushed by the sweep pods and for the instruct model (dose 0).
# Split from cpt_lr.sh, whose pods stop at the jail check: RunPod pods are unprivileged containers
# and nsjail cannot launch its child there (D57 note of 2026-11-24, seen again 2026-12-04 on
# Community A100 and Secure L40S). As D57 records for harness evals, JAIL=0 runs the python tool
# with the inner wall only (audit-hook child), like harness.sh JAIL=0; JAIL=1 builds nsjail and
# refuses to run if the jail tests fail. Records come back to data/processed/cpt/lr_sweep/harness/.
# Run: bash runs/runpod/cpt_lr_harness.sh lr5e-05 lr1e-05 [...]   (instruct is always added)
#   env: N_Q (30), MAX_H (2), GPUS (NVIDIA L40S), CLOUD (SECURE), REPO (LiranMazor/makor-cpt),
#        JAIL (1)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env; models at <REPO>/lr-sweep/<name>/chat.
set -euo pipefail
cd "$(dirname "$0")/../.."
N_Q=${N_Q:-30} REPO=${REPO:-LiranMazor/makor-cpt} JAIL=${JAIL:-1}
source runs/runpod/pod.sh
PROC=data/processed
OUT=$PROC/cpt/lr_sweep
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv tests/test_jail.py tests/test_sandbox.py"
for f in $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
pod_up "makor-cpt-lr-harness" "${GPUS:-NVIDIA L40S}" "${CLOUD:-SECURE}" 1 120 "${MAX_H:-2}"
# shellcheck disable=SC2086  # file list
tar czf - src/slim $HFILES | "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e
"${SSH[@]}" bash -s -- "$N_Q" "$REPO" "$JAIL" "$@" <<'EOF'
set -euo pipefail
N_Q=$1 REPO=$2 JAIL=$3; shift 3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /app
set -a; . ./.env; set +a
mkdir -p /out/harness
mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
export DEBIAN_FRONTEND=noninteractive
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=/root/.local/bin:$PATH
uv venv -q -p 3.12 /venv
VIRTUAL_ENV=/venv uv pip install -q vllm==0.34.0 bm25s sentence-transformers peft numpy pytest
if [ "$JAIL" = 1 ]; then
apt-get update -qq >/dev/null
apt-get install -y -qq autoconf bison flex gcc g++ git libprotobuf-dev libnl-route-3-dev \
  libtool make pkg-config protobuf-compiler >/dev/null
git clone -q --depth 1 --branch 3.4 https://github.com/google/nsjail /opt/nsjail
make -s -C /opt/nsjail -j8 >/dev/null 2>&1 && cp /opt/nsjail/nsjail /usr/bin/nsjail
SLIM_NSJAIL=/usr/bin/nsjail PYTHONPATH=/app/src /venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_jail.py tests/test_sandbox.py > /out/jail_tests-harness.log 2>&1 \
  || { tail -n 30 /out/jail_tests-harness.log; echo "JAIL FAILED"; exit 3; }
tail -n 1 /out/jail_tests-harness.log
export SLIM_NSJAIL=/usr/bin/nsjail
else
  echo "JAIL=0: inner wall only (D57)" | tee /out/jail_tests-harness.log
fi
export PATH=/venv/bin:$PATH
harness() {  # NAME WEIGHTS: harness_job with the policy weights swapped in, everything else frozen
  PYTHONPATH=/app/src /venv/bin/python -c "import sys; import slim.eval.harness_job as j
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$2" /tmp/no-adapter "/out/harness/$1.jsonl" \
    b512 --smoke "$N_Q" --search grep > "/out/harness/$1.log" 2>&1
  grep -E ' correct, |^wrote ' "/out/harness/$1.log"
}
for name in "$@"; do
  /venv/bin/python -c "import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + '/chat/*'], local_dir='/models')" \
    "$REPO" "lr-sweep/$name"
  harness "$name" "/models/lr-sweep/$name/chat"
  rm -rf "/models/lr-sweep/$name"
done
harness instruct Qwen/Qwen3.5-4B
EOF
RC=$?
echo "pod job exit code $RC"
mkdir -p "$OUT"
"${SSH[@]}" "cd /out && tar czf - ." | tar xzf - -C "$OUT"
ls -la "$OUT/harness"
exit "$RC"
