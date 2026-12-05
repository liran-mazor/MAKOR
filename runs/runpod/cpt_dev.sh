#!/usr/bin/env bash
# Phase-4 dev check of the finished CPT runs (D83, D90), dose 16 only, dev data only, on one
# throwaway RunPod pod (Community L40S by default). The LR sweep's pieces, at full size:
#   0. dose 0: closed-book recall of the base (slim.eval.cpt_lr generate) and the frozen harness
#      (variant b512, grep search) of the instruct model on ALL dev questions;
#   per run: pull <REPO>/<run>/dose-16 from HF, recall on it, chat vector (slim.train.chat_vector),
#      the same harness on the chat model, then delete the weights.
# The python tool runs with the inner wall only (JAIL=0, as cpt_lr_harness.sh: nsjail cannot
# launch in RunPod containers, D57). The job runs detached on the pod (setsid nohup), marks each
# finished step in /out/marks/, and skips finished steps if started again. This script pulls /out
# back every POLL s into data/processed/cpt/dev16/, and terminates the pod when the job ends,
# when MAX_H passes, or on exit. Backstops on the pod: a watchdog that removes the pod after
# MAX_H + 0.25 h, and a self-remove 30 min after the job ends (both via the pod's runpodctl, when
# the container has it). Score afterwards: uv run --extra track python -m slim.eval.cpt_dev --wandb
# Run: bash runs/runpod/cpt_dev.sh
#   env: RUNS (the 7 runs), MAX_H (6), GPUS (NVIDIA L40S), CLOUD (COMMUNITY), POLL (300),
#        REPO (LiranMazor/makor-cpt)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-raw-s0 raw-s1 raw-s2 synthetic-s0 synthetic-s1 synthetic-s2 placebo-s0}
MAX_H=${MAX_H:-6} POLL=${POLL:-300} REPO=${REPO:-LiranMazor/makor-cpt}
source runs/runpod/pod.sh
PROC=data/processed
OUT=$PROC/cpt/dev16
P=$PROC/cpt/lr_sweep/recall_prompts.jsonl
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv $P"
for f in $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"
CODE="src/slim runs/runpod/cpt_dev.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
{ echo "# $SHA"; git status --porcelain -- $CODE; git diff HEAD -- $CODE; } > "$OUT/code.diff"

pod_up "makor-cpt-dev-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA L40S}" "${CLOUD:-COMMUNITY}" 1 150 "$MAX_H"
echo "$POD" > "$OUT/pod_id"
# shellcheck disable=SC2086  # file list
tar czf - src/slim $HFILES | "${SSH[@]}" "mkdir -p /app /out && tar xzf - --no-same-owner -C /app"
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" "cat > /app/job.sh" <<'EOF'
#!/usr/bin/env bash
# on the pod: bash /app/job.sh "RUNS" REPO MAX_H
set -uo pipefail
RUNS=$1 REPO=$2 MAX_H=$3
step() { echo "[$(date -u +%FT%TZ)] $*"; }
cd /app
set -a; . ./.env; set +a
# the container's own pod id and pod-scoped key, for the backstops below (never printed)
while IFS= read -r kv; do export "$kv"; done < <(tr '\0' '\n' < /proc/1/environ |
  grep -E '^RUNPOD_(POD_ID|API_KEY)=' || true)
selfremove() { runpodctl remove pod "$RUNPOD_POD_ID"; }
if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  step "backstop armed: pod removes itself after ${MAX_H}h + 15 min"
  setsid nohup bash -c "sleep $(python3 -c "print(int(($MAX_H + 0.25) * 3600))");
    runpodctl remove pod $RUNPOD_POD_ID" > /out/watchdog.log 2>&1 < /dev/null &
else
  step "no runpodctl or pod id: only the laptop terminates this pod"
  selfremove() { :; }
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p /out/harness /out/recall /out/chat /out/marks
[ -f data/processed/page_labels.csv ] || mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
if [ ! -f /out/marks/env ]; then
  step "envs: vLLM venv (harness_job's pin) and HF generate deps (the sweep's pins)"
  ( set -e
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=/root/.local/bin:$PATH
    uv venv -q -p 3.12 /venv
    VIRTUAL_ENV=/venv uv pip install -q vllm==0.34.0 bm25s sentence-transformers peft numpy pytest
  ) > /out/env-vllm.log 2>&1 &
  V=$!
  pip install -q "transformers==5.23.0" pyyaml huggingface_hub safetensors \
    flash-linear-attention "jinja2>=3.1.6" > /out/env-hf.log 2>&1
  pip install -q --no-build-isolation causal-conv1d >> /out/env-hf.log 2>&1 \
    || step "causal-conv1d build failed: HF uses its torch fallback for the conv"
  wait "$V" || { step "vLLM env failed"; tail -20 /out/env-vllm.log; touch /out/JOB_FAILED; exit 1; }
  touch /out/marks/env
fi
P=data/processed/cpt/lr_sweep/recall_prompts.jsonl
harness() {  # NAME WEIGHTS: harness_job with the policy weights swapped in, everything else frozen
  PYTHONPATH=/app/src PATH=/venv/bin:$PATH /venv/bin/python -c "import sys
import slim.eval.harness_job as j
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$2" /tmp/no-adapter "/out/harness/$1.jsonl" \
    b512 --search grep > "/out/harness/$1.log" 2>&1
  grep -E ' correct, |^wrote ' "/out/harness/$1.log"
}
recall() {  # NAME MODEL
  PYTHONPATH=src python -m slim.eval.cpt_lr generate "$2" "$P" "/out/recall/$1.jsonl" "$1" \
    > "/out/recall/$1.log" 2>&1 && tail -1 "/out/recall/$1.log"
}
if [ ! -f /out/marks/base ]; then
  step "recall: base"; recall base Qwen/Qwen3.5-4B-Base && touch /out/marks/base
fi
if [ ! -f /out/marks/instruct ]; then
  step "harness: instruct"; harness instruct Qwen/Qwen3.5-4B && touch /out/marks/instruct
fi
for run in $RUNS; do
  [ -f "/out/marks/$run" ] && continue
  step "$run: download"
  if ( set -e
    /venv/bin/python -c "import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + '/dose-16/*'], local_dir='/models')" \
      "$REPO" "$run"
    D=/models/$run/dose-16
    step "$run: recall"; recall "$run" "$D"
    step "$run: chat vector"
    PYTHONPATH=src python -m slim.train.chat_vector --cpt "$D" --out /models/chat \
      > "/out/chat/$run.log" 2>&1
    cp /models/chat/chat_vector.json "/out/chat/$run.json"
    cp "$D/cpt_meta.json" "/out/chat/$run-cpt_meta.json" 2>/dev/null || true
    step "$run: harness"; harness "$run" /models/chat
  ); then touch "/out/marks/$run"; step "$run: done"; else step "$run: FAILED"; fi
  rm -rf /models
done
step "all done"
touch /out/JOB_DONE
sleep 1800  # the laptop pulls and terminates first; this is the backstop
selfremove
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$RUNS' '$REPO' '$MAX_H' > /out/job.log 2>&1 < /dev/null &"
echo "job started detached on pod $POD; pulling /out every ${POLL}s"

pull() { "${SSH[@]}" "cd /out && tar czf - ." 2>/dev/null | tar xzf - -C "$OUT" 2>/dev/null; }
miss=0
while :; do
  sleep "$POLL"
  if pull; then miss=0; else miss=$((miss + 1)); echo "pull failed ($miss)"; fi
  tail -n 3 "$OUT/job.log" 2>/dev/null || true
  [ -e "$OUT/JOB_DONE" ] && { echo "job done"; break; }
  [ -e "$OUT/JOB_FAILED" ] && { echo "job failed"; break; }
  [ "$miss" -ge 6 ] && { echo "pod unreachable for 6 polls"; break; }
  [ $(( $(date +%s) - T0 )) -ge $(( MAX_H * 3600 )) ] && { echo "MAX_H reached"; break; }
done
pull || true
ls -la "$OUT" "$OUT/harness" "$OUT/recall" "$OUT/marks" 2>/dev/null || true
# the EXIT trap (pod.sh) terminates the pod
