#!/usr/bin/env bash
# Peak-LR sweep, one run (D83 addendum): configs/cpt/lr_sweep.yaml (raw arm, seed 0, 2 passes +
# decay) at peak LR $1 on one throwaway RunPod A100 80 GB, then on the same pod, dev data only:
#   1. closed-book recall of Phoenix dev facts (slim.eval.cpt_lr generate) on the trained model;
#   2. chat vector (slim.train.chat_vector), then the frozen harness, variant b512, grep search,
#      python tool inside nsjail, on the first N_Q dev questions (slim.eval.harness_job);
#   BASELINE=1 also scores dose 0 on this pod: recall of the base, harness of the instruct model.
# Held-out and Phoenix-dev losses come from cpt.py itself (eval.jsonl). No weights leave the pod;
# the records come back to data/processed/cpt/lr_sweep/. Score: python -m slim.eval.cpt_lr report.
# Run: bash runs/runpod/cpt_lr.sh 2e-5
#   env: BASELINE (0), N_Q (30), MAX_H (3.25), GPUS, CLOUD (COMMUNITY: the sweep's $ cap)
# Needs RUNPOD_API_KEY and WANDB_API_KEY in .env.
# 2026-12-04: step 2's jail check fails on RunPod pods (D57: no namespaces in their containers),
# so these pods stop there; the chat models were pushed to HF by hand and scored with
# runs/runpod/cpt_lr_harness.sh JAIL=0 (inner wall only, as D57 records for harness evals).
set -euo pipefail
cd "$(dirname "$0")/../.."
LR=$1 BASELINE=${BASELINE:-0} N_Q=${N_Q:-30}
LRG=$(python -c "print(f'{float(\"$LR\"):g}')" | tr -d '\r')
CFG=configs/cpt/lr_sweep.yaml
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100-SXM4-80GB,NVIDIA A100 80GB PCIe}
PROC=data/processed
OUT=$PROC/cpt/lr_sweep
CODE="src/slim configs/cpt runs/runpod/cpt_lr.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
FILES=$(uv run python -c "
from slim.train.cpt import load_config
c = load_config('$CFG')
fs = ['$CFG'] + [s['path'] for s in c['sources'].values()]
fs += [s['path'] for s in c['eval_sets'].values()]
print(' '.join(fs))" | tr -d '\r')
# the frozen page set, as harness.sh builds it; written once (parallel sweep launches share it)
[ -s "$PROC/page_labels_ctx.csv" ] || uv run python -c "from pathlib import Path
from slim.eval.harness_job import ctx_labels
ctx_labels(Path('$PROC'), Path('$PROC/page_labels_ctx.csv'))"
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv tests/test_jail.py tests/test_sandbox.py $OUT/recall_prompts.jsonl"
for f in $FILES $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"
{ echo "# $SHA"; git status --porcelain -- $CODE; git diff HEAD -- $CODE; } > "$OUT/code-lr$LRG.diff"

pod_up "makor-cpt-lr-$LRG" "$GPUS" "${CLOUD:-COMMUNITY}" 1 120 "${MAX_H:-3.25}"
echo "shipping code and data"
# shellcheck disable=SC2086  # file lists
tar czf - src/slim $FILES $HFILES | "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
grep -E '^(WANDB_API_KEY|HF_TOKEN)=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$LR" "$LRG" "$SHA" "$BASELINE" "$N_Q" <<'EOF'
set -euo pipefail
LR=$1 LRG=$2 SHA=$3 BASELINE=$4 N_Q=$5
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /app
set -a; . ./.env; set +a
mkdir -p /out/harness /out/recall
mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
# eval env while training runs: vLLM in its own venv (harness_job's pin), nsjail, jail tests
( set -e
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
  export PATH=/root/.local/bin:$PATH
  uv venv -q -p 3.12 /venv
  VIRTUAL_ENV=/venv uv pip install -q vllm==0.34.0 bm25s sentence-transformers peft numpy pytest
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null
  apt-get install -y -qq autoconf bison flex gcc g++ git libprotobuf-dev libnl-route-3-dev \
    libtool make pkg-config protobuf-compiler >/dev/null
  git clone -q --depth 1 --branch 3.4 https://github.com/google/nsjail /opt/nsjail
  make -s -C /opt/nsjail -j8 >/dev/null 2>&1 && cp /opt/nsjail/nsjail /usr/bin/nsjail
  SLIM_NSJAIL=/usr/bin/nsjail PYTHONPATH=/app/src /venv/bin/python -m pytest -q \
    -p no:cacheprovider tests/test_jail.py tests/test_sandbox.py > "/out/jail_tests-lr$LRG.log" 2>&1
  touch "/out/JAIL_OK-lr$LRG"
) > "/out/evalenv-lr$LRG.log" 2>&1 &
EVALENV=$!
pip install -q "transformers==5.23.0" wandb pyyaml huggingface_hub safetensors bitsandbytes \
  flash-linear-attention liger-kernel "jinja2>=3.1.6" 2>&1 | tail -2
pip install -q --no-build-isolation causal-conv1d 2>&1 | tail -2
PYTHONPATH=src GIT_SHA=$SHA python -m slim.train.cpt configs/cpt/lr_sweep.yaml --seed 0 \
  --out /out --lr "$LR" 2>&1 | tee "/out/cpt-lr$LRG.log"
D=/out/raw-lrsweep-s0-lr$LRG/dose-02
P=data/processed/cpt/lr_sweep/recall_prompts.jsonl
PYTHONPATH=src python -m slim.eval.cpt_lr generate "$D" "$P" "/out/recall/lr$LRG.jsonl" "lr$LRG"
if [ "$BASELINE" = 1 ]; then
  PYTHONPATH=src python -m slim.eval.cpt_lr generate Qwen/Qwen3.5-4B-Base "$P" /out/recall/base.jsonl base
fi
PYTHONPATH=src python -m slim.train.chat_vector --cpt "$D" --out /out/chat 2>&1 | tail -3
wait "$EVALENV" || true
[ -f "/out/JAIL_OK-lr$LRG" ] || { tail -30 "/out/evalenv-lr$LRG.log" "/out/jail_tests-lr$LRG.log"; echo "JAIL FAILED"; exit 3; }
tail -1 "/out/jail_tests-lr$LRG.log"
export SLIM_NSJAIL=/usr/bin/nsjail PATH=/venv/bin:$PATH
harness() {  # NAME WEIGHTS: harness_job with the policy weights swapped in, everything else frozen
  PYTHONPATH=/app/src /venv/bin/python -c "import sys; import slim.eval.harness_job as j
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$2" /tmp/no-adapter "/out/harness/$1.jsonl" \
    b512 --smoke "$N_Q" --search grep > "/out/harness/$1.log" 2>&1
  grep -E ' correct, |^wrote ' "/out/harness/$1.log"
}
harness "lr$LRG" /out/chat
if [ "$BASELINE" = 1 ]; then
  harness instruct Qwen/Qwen3.5-4B
fi
EOF
RC=$?
echo "pod job exit code $RC"
"${SSH[@]}" "cd /out && tar czf - --exclude='chat' --exclude='*/dose-*' --exclude='state.pt*' ." |
  tar xzf - -C "$OUT"
ls -la "$OUT" "$OUT/harness" "$OUT/recall" 2>/dev/null || true
exit "$RC"
