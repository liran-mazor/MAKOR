#!/usr/bin/env bash
# D85 planted-correction test on DEV for the CPT dose-16 chat models, on one throwaway RunPod pod
# (Community L40S by default). Frozen as D85's base run of 2026-12-02 (r2-20261202-0000-094751c-
# qwen-samp-inject-r3-20261120-1412-2568b7b_frac1.0; W&B ac1e3032c700 / fc5eb5ad2388 /
# fa1ec1c71430): variant inject (slim.eval.inject jobs from data/processed/cell_edit/inject.jsonl,
# dev file only, never --faith), 3 passes (--k 3), model-card sampling, r3 search (ft-b embedder +
# the D52 reranker adapter), b512. That run is the dose-0 comparison, so the instruct model is not
# rerun unless INSTRUCT=1. Runs go seed 0 of each arm first, so a run cut by MAX_H still covers
# every arm. JAIL=0: the python tool runs with the inner wall only (D57).
# Same plumbing as cpt_dev.sh: detached job (setsid nohup), one marker per model, /out pulled back
# every POLL s into data/processed/cpt/dev16/inject/, the pod terminated at the end, on MAX_H, or
# on exit, plus the on-pod backstops.
# Run: bash runs/runpod/cpt_dev_inject.sh
#   env: RUNS (7 runs, seed-0 first), INSTRUCT (0), MAX_H (24), GPUS (NVIDIA L40S), CLOUD
#        (COMMUNITY), POLL (300), REPO (LiranMazor/makor-cpt), ADAPTER (20261120-1412-2568b7b/frac1.0)
# The ft-b embedder comes from HF (LiranMazor/makor-embed) on the pod, not over ssh.
# Needs RUNPOD_API_KEY and HF_TOKEN in .env. Score: uv run python -m slim.eval.cpt_dev --inject
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-raw-s0 synthetic-s0 placebo-s0 raw-s1 synthetic-s1 raw-s2 synthetic-s2}
INSTRUCT=${INSTRUCT:-0}
MAX_H=${MAX_H:-24} POLL=${POLL:-300} REPO=${REPO:-LiranMazor/makor-cpt}
ADAPTER=${ADAPTER:-20261120-1412-2568b7b/frac1.0}
source runs/runpod/pod.sh
PROC=data/processed
OUT=$PROC/cpt/dev16/inject
ADIR=$PROC/rerank_adapter/$ADAPTER
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv $PROC/cell_edit/edits.jsonl $PROC/cell_edit/inject.jsonl
  $PROC/search_test/embed_out/ft-b/dev $ADIR/adapter"
for f in $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"
CODE="src/slim runs/runpod/cpt_dev_inject.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
{ echo "# $SHA"; git status --porcelain -- $CODE; git diff HEAD -- $CODE; } > "$OUT/code.diff"

pod_up "makor-cpt-dev-inject-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA L40S}" "${CLOUD:-COMMUNITY}" 1 150 "$MAX_H"
echo "$POD" > "$OUT/pod_id"
# shellcheck disable=SC2086  # file list
SSH=(ssh -o ConnectTimeout=20 "${SSH[@]:1}")  # a hung connect must fail, not wait forever
# the ft-b embedder (2.2 GB) is pulled from HF on the pod; what is shipped is ~0.4 GB, retried
for try in 1 2 3; do
  tar czf - src/slim $HFILES | "${SSH[@]}" "mkdir -p /app /out && tar xzf - --no-same-owner -C /app" \
    && break
  echo "shipping failed (try $try)"; [ "$try" = 3 ] && exit 1; sleep 20
done
grep -E '^HF_TOKEN=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" "cat > /app/job.sh" <<'EOF'
#!/usr/bin/env bash
# on the pod: bash /app/job.sh "RUNS" REPO MAX_H INSTRUCT ADIR
set -uo pipefail
RUNS=$1 REPO=$2 MAX_H=$3 INSTRUCT=$4 ADIR=$5
step() { echo "[$(date -u +%FT%TZ)] $*"; }
cd /app
set -a; . ./.env; set +a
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
mkdir -p /out/inject /out/chat /out/marks
[ -f data/processed/page_labels.csv ] || mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
if [ ! -f /out/marks/env ]; then
  step "envs: vLLM venv (harness_job's pin), chat-vector deps, ft-b vectors for new pages"
  ( set -e
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=/root/.local/bin:$PATH
    uv venv -q -p 3.12 /venv
    VIRTUAL_ENV=/venv uv pip install -q vllm==0.34.0 bm25s sentence-transformers peft numpy pytest
  ) > /out/env-vllm.log 2>&1 &
  V=$!
  pip install -q "transformers==5.23.0" huggingface_hub safetensors "jinja2>=3.1.6" \
    > /out/env-hf.log 2>&1
  wait "$V" || { step "vLLM env failed"; tail -20 /out/env-vllm.log; touch /out/JOB_FAILED; exit 1; }
  # ft-b = LiranMazor/makor-embed (model.safetensors SHA-256 checked equal to the local copy,
  # 2026-12-05); placed where search_report.EMBEDDERS reads it
  /venv/bin/python -c "from huggingface_hub import snapshot_download
snapshot_download('LiranMazor/makor-embed', local_dir='data/processed/embed_model/ft-b/model')" \
    > /out/embed_pull.log 2>&1 || { step "ft-b pull failed"; touch /out/JOB_FAILED; exit 1; }
  PYTHONPATH=/app/src /venv/bin/python -m slim.eval.embed_pages ft-b > /out/embed_pages.log 2>&1 \
    || { step "embed_pages failed"; tail -20 /out/embed_pages.log; touch /out/JOB_FAILED; exit 1; }
  touch /out/marks/env
fi
inject() {  # NAME WEIGHTS: the frozen D85 inject job (3 passes), policy weights swapped
  PYTHONPATH=/app/src PATH=/venv/bin:$PATH /venv/bin/python -c "import sys
import slim.eval.harness_job as j
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$2" "$ADIR" "/out/inject/$1.jsonl" \
    inject --k 3 --search r3 > "/out/inject/$1.log" 2>&1
  grep -E ' correct, |^wrote ' "/out/inject/$1.log"
}
if [ "$INSTRUCT" = 1 ] && [ ! -f /out/marks/instruct ]; then
  step "inject: instruct"; inject instruct Qwen/Qwen3.5-4B && touch /out/marks/instruct
fi
for run in $RUNS; do
  [ -f "/out/marks/$run" ] && continue
  step "$run: download"
  if ( set -e
    /venv/bin/python -c "import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + '/dose-16/*'], local_dir='/models')" \
      "$REPO" "$run"
    step "$run: chat vector"
    PYTHONPATH=src python -m slim.train.chat_vector --cpt "/models/$run/dose-16" \
      --out /models/chat > "/out/chat/$run.log" 2>&1
    rm -rf "/models/$run"
    step "$run: inject"; inject "$run" /models/chat
  ); then touch "/out/marks/$run"; step "$run: done"; else step "$run: FAILED"; fi
  rm -rf /models
done
step "all done"
touch /out/JOB_DONE
sleep 1800  # the laptop pulls and terminates first; this is the backstop
selfremove
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$RUNS' '$REPO' '$MAX_H' '$INSTRUCT' '$ADIR' > /out/job.log 2>&1 < /dev/null &"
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
ls -la "$OUT" "$OUT/inject" "$OUT/marks" 2>/dev/null || true
# the EXIT trap (pod.sh) terminates the pod
