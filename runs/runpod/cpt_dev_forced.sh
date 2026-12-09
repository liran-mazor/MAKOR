#!/usr/bin/env bash
# Forced tool calls (exploratory, EVAL_PROTOCOL "Forced tool calls", Liran approved 2026-12-06): the
# phase-4 main dev check of cpt_dev.sh (harness_job variant b512, grep search, all dev questions,
# JAIL=0, model-card sampling, one pass) rerun with tool_choice="required" on every policy call.
# That is the ONLY change: the harness already ends with the `answer` tool, so no finish tool is
# added; the wrapper below patches harness.openai_chat to send tool_choice="required". Question:
# is the rewrite (synthetic) arm's accuracy drop a habit (prose instead of tool calls) or a lost
# skill? Models: instruct (dose 0) and the chat-vector model of each synthetic dose-16 run.
# Safety as the reruns: detached job, per-model HF push (private HF_DATASET), on-pod backstop,
# orphan-vLLM cleanup after every run, the laptop poll loop terminates the pod at the end.
# Rerun 2 (Liran approved 2026-12-06): run 1 lost 43% of synthetic episodes to HTTP 400s, so
# MAX_LEN raises the policy --max-model-len (CFG max_len, 65536 in run 1) and every failed
# policy call writes its HTTP status and response body to /out/TAG/NAME.errors.jsonl.
# Run: bash runs/runpod/cpt_dev_forced.sh
#   env: RUNS (synthetic-s0 synthetic-s1 synthetic-s2), MAX_H (4),
#        TAG (forced2: output and HF folder), MAX_LEN (131072),
#        GPUS (NVIDIA L40S), CLOUD (COMMUNITY), POLL (300), REPO (LiranMazor/makor-cpt),
#        INSTRUCT (1: also run the instruct model), OUT (local pull dir),
#        HF_DATASET (LiranMazor/makor-cpt-dev16, private: each model's records are pushed there as
#        soon as it finishes)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env. Score: uv run python -m slim.eval.cpt_dev --forced
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-synthetic-s0 synthetic-s1 synthetic-s2}
TAG=${TAG:-forced2} MAX_LEN=${MAX_LEN:-131072}
KEEP=$TAG
MAX_H=${MAX_H:-4} POLL=${POLL:-300} REPO=${REPO:-LiranMazor/makor-cpt}
INSTRUCT=${INSTRUCT:-1} HF_DATASET=${HF_DATASET:-LiranMazor/makor-cpt-dev16}
source runs/runpod/pod.sh
PROC=data/processed
OUT=${OUT:-$PROC/cpt/dev16/$TAG}
ADIR=/tmp/no-adapter  # grep search: no reranker
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv"
for f in $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"
CODE="src/slim runs/runpod/cpt_dev_forced.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
{ echo "# $SHA"; git status --porcelain -- $CODE; git diff HEAD -- $CODE; } > "$OUT/code.diff"

pod_up "makor-cpt-dev-forced-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA L40S}" "${CLOUD:-COMMUNITY}" 1 150 "$MAX_H"
echo "$POD" > "$OUT/pod_id"
# shellcheck disable=SC2086  # file list
SSH=(ssh -o ConnectTimeout=20 "${SSH[@]:1}")  # a hung connect must fail, not wait forever
for try in 1 2 3; do
  tar czf - src/slim $HFILES | "${SSH[@]}" "mkdir -p /app /out && tar xzf - --no-same-owner -C /app" \
    && break
  echo "shipping failed (try $try)"; [ "$try" = 3 ] && exit 1; sleep 20
done
{ grep -E '^HF_TOKEN=' .env | tr -d '\r'; echo "HF_DATASET=$HF_DATASET"; } | "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" "cat > /app/job.sh" <<'EOF'
#!/usr/bin/env bash
# on the pod: bash /app/job.sh "RUNS" REPO MAX_H TAG ADIR INSTRUCT MAX_LEN
set -uo pipefail
RUNS=$1 REPO=$2 MAX_H=$3 TAG=$4 ADIR=$5 INSTRUCT=$6 MAX_LEN=$7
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
mkdir -p /out/$TAG /out/chat /out/marks
[ -f data/processed/page_labels.csv ] || mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
if [ ! -f /out/marks/env ]; then
  step "envs: vLLM venv (harness_job's pin), chat-vector deps"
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
  touch /out/marks/env
fi
cleanup() {  # a HANG_S exit leaves both vLLM servers up (inject pod, 2026-12-05 12:01Z)
  pkill -f '[v]llm serve' || true
  for _ in $(seq 30); do pgrep -f '[v]llm serve' >/dev/null || break; sleep 2; done
  pkill -9 -f '[v]llm serve' || true; sleep 5
}
once() {  # NAME WEIGHTS: the frozen main-check harness, policy weights swapped, tool_choice forced
  cleanup
  PYTHONPATH=/app/src PATH=/venv/bin:$PATH OPENBLAS_NUM_THREADS=1 /venv/bin/python -c "import sys
import slim.eval.harness as h
import slim.eval.harness_job as j, json, threading, urllib.error
chat, lock = h.openai_chat, threading.Lock()
err = open(sys.argv.pop(1), 'a', encoding='utf-8')
def logged(url, model, **kw):
    f = chat(url, model, tool_choice='required', **kw)
    def call(msgs, tools):
        try:
            return f(msgs, tools)
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf-8', 'replace')[:4000]
            with lock:
                err.write(json.dumps({'code': e.code, 'turns': len(msgs), 'chars': len(json.dumps(msgs, ensure_ascii=False)), 'body': body}, ensure_ascii=False) + '\n'); err.flush()
            raise
    return call
h.openai_chat = logged
j.CFG['max_len'] = int(sys.argv.pop(1))
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "/out/$TAG/$1.errors.jsonl" "$MAX_LEN" "$2" /tmp/no-adapter "/out/$TAG/$1.jsonl" b512 --search grep > "/out/$TAG/$1.log" 2>&1
  cleanup
  grep -E ' correct, |^wrote |^Timeout' "/out/$TAG/$1.log"
  grep -qE '^b512 s0: ' "/out/$TAG/$1.log"
}
forced() {  # one retry; a failed try is kept as NAME.tryN
  for t in 1 2; do
    once "$@" && return 0
    step "$1: try $t did not finish"
    mv "/out/$TAG/$1" "/out/$TAG/$1.try$t"
    mv "/out/$TAG/$1.log" "/out/$TAG/$1.try$t.log"
  done
  return 1
}
push() {  # NAME: this model's records to the private HF dataset as soon as it finishes
  for t in 1 2 3; do
    /venv/bin/python -c "import sys
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id=sys.argv[1], repo_type='dataset', folder_path='/out/$TAG',
    path_in_repo=sys.argv[3], allow_patterns=[sys.argv[2] + '/*', sys.argv[2] + '.log', sys.argv[2] + '.errors.jsonl'],
    commit_message='dev16 forced ' + sys.argv[2])" "$HF_DATASET" "$1" "$TAG" > /out/push.log 2>&1 \
      && { step "$1: pushed to $HF_DATASET"; return 0; }
    sleep 30
  done
  step "$1: HF push FAILED"; tail -5 /out/push.log
}
if [ "$INSTRUCT" = 1 ] && [ ! -f /out/marks/instruct ]; then
  step "forced: instruct"
  forced instruct Qwen/Qwen3.5-4B && touch /out/marks/instruct && push instruct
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
    step "$run: forced"; forced "$run" /models/chat
  ); then touch "/out/marks/$run"; step "$run: done"; push "$run"; else step "$run: FAILED"; fi
  rm -rf /models
done
cleanup
step "all done"
touch /out/JOB_DONE
sleep 1800  # the laptop pulls and terminates first; this is the backstop
selfremove
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$RUNS' '$REPO' '$MAX_H' '$KEEP' '$ADIR' '$INSTRUCT' '$MAX_LEN' > /out/job.log 2>&1 < /dev/null &"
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
ls -la "$OUT" "$OUT/$TAG" "$OUT/marks" 2>/dev/null || true
# the EXIT trap (pod.sh) terminates the pod
