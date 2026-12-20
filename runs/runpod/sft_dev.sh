#!/usr/bin/env bash
# Phase-5 dev check of the SFT runs (D27, D33), dev data only (never the sealed sets), on one
# throwaway RunPod pod (Community L40S by default). Per model: the frozen harness (b512, r3 search:
# ft-b embedder + the D70 0.6B reranker 06b-s0) on all single-report dev questions (accuracy,
# right-and-cited), then the frozen celledit run (D60 edit test, D62 cite gap). Models: the
# instruct model (the SFT start, dose 0 of this stage) and each SFT run, its LoRA adapter
# (<REPO>/<run>/adapter) merged into its own start on the pod (slim.train.sft_merge): the instruct
# model, or a CPT checkpoint + chat vector rebuilt as in sft.sh (start: in configs/sft/*.yaml,
# matched by name). Plumbing as cpt_dev_celledit.sh:
# detached job, one done-marker per model and test, records pushed to a private HF dataset as
# each finishes, /out pulled every POLL s into data/processed/sft/dev/, pod terminated at the end,
# on MAX_H, or on exit, plus the on-pod backstops. JAIL=0 (D57).
# Run: bash runs/runpod/sft_dev.sh
#   env: RUNS (sft-main), MAX_H (6), GPUS (NVIDIA L40S),
#        CLOUD (COMMUNITY), POLL (300), REPO (LiranMazor/makor-sft), ADAPTER (06b-s0, D70),
#        INSTRUCT (1), OUT, HF_DATASET (LiranMazor/makor-sft-dev, private)
# Needs RUNPOD_API_KEY and HF_TOKEN in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-sft-main}
KEEP=${KEEP:-base,closed_book,small-consistent,small-isolated,large-consistent,removed,control}
MAX_H=${MAX_H:-6} POLL=${POLL:-300} REPO=${REPO:-LiranMazor/makor-sft}
ADAPTER=${ADAPTER:-06b-s0}  # D70: the 0.6B seed-0 reranker
INSTRUCT=${INSTRUCT:-1} HF_DATASET=${HF_DATASET:-LiranMazor/makor-sft-dev}
source runs/runpod/pod.sh
PROC=data/processed
OUT=${OUT:-$PROC/sft/dev}
ADIR=$PROC/rerank_adapter/$ADAPTER
HFILES="data/dev_questions.csv data/dev_cross_company.csv $PROC/context_lines.jsonl $PROC/vision/md
  $PROC/pages $PROC/page_labels_ctx.csv $PROC/cell_edit/edits.jsonl
  $PROC/search_test/embed_out/ft-b/dev $ADIR/adapter"
for f in $HFILES; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"
rm -f "$OUT/JOB_DONE" "$OUT/JOB_FAILED"  # a stale marker from an earlier launch ends the poll at once
# run=start for each run in RUNS, from its config (a run with no config is an error)
STARTS=$(uv run python -c "import sys, glob
from slim.train.sft import load_config
cs = [load_config(f) for f in glob.glob('configs/sft/*.yaml') if not f.endswith('teacher.yaml')]
cfgs = {c['name']: c['start'] for c in cs}
print(' '.join(r + '=' + cfgs[r] for r in sys.argv[1].split()))" "$RUNS" | tr -d '\r')
echo "starts: $STARTS"
CODE="src/slim runs/runpod/sft_dev.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
{ echo "# $SHA"; git status --porcelain -- $CODE; git diff HEAD -- $CODE; } > "$OUT/code.diff"

pod_up "makor-sft-dev-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA L40S}" "${CLOUD:-COMMUNITY}" 1 150 "$MAX_H"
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
# on the pod: bash /app/job.sh "RUNS" REPO MAX_H KEEP ADIR INSTRUCT "STARTS"
set -uo pipefail
RUNS=$1 REPO=$2 MAX_H=$3 KEEP=$4 ADIR=$5 INSTRUCT=$6 STARTS=$7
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
mkdir -p /out/celledit /out/harness /out/merge /out/marks
[ -f data/processed/page_labels.csv ] || mv data/processed/page_labels_ctx.csv data/processed/page_labels.csv
if [ ! -f /out/marks/env ]; then
  step "envs: vLLM venv (harness_job's pin), merge deps, ft-b vectors for new pages"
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
cleanup() {  # a HANG_S exit leaves both vLLM servers up (inject pod, 2026-12-05 12:01Z)
  pkill -f '[v]llm serve' || true
  for _ in $(seq 30); do pgrep -f '[v]llm serve' >/dev/null || break; sleep 2; done
  pkill -9 -f '[v]llm serve' || true; sleep 5
}
once() {  # NAME WEIGHTS: the frozen celledit job, policy weights swapped, conditions in KEEP
  cleanup  # OPENBLAS_NUM_THREADS=1: the hang sat in a numpy matmul in Search.dense
  PYTHONPATH=/app/src PATH=/venv/bin:$PATH OPENBLAS_NUM_THREADS=1 /venv/bin/python -c "import sys
import slim.eval.cell_edit_run as ce
import slim.eval.harness_job as j
keep, all_jobs = set(sys.argv.pop(1).split(',')), ce.jobs
ce.jobs = lambda qs: [x for x in all_jobs(qs) if x['condition'] in keep]
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$KEEP" "$2" "$ADIR" "/out/celledit/$1.jsonl" \
    celledit --search r3 > "/out/celledit/$1.log" 2>&1
  cleanup
  grep -E ' correct, |^wrote |^Timeout' "/out/celledit/$1.log"
  grep -qE '^celledit s0: ' "/out/celledit/$1.log"
}
celledit() {  # one retry; a failed try is kept as NAME.tryN
  for t in 1 2; do
    once "$@" && return 0
    step "$1: try $t did not finish"
    mv "/out/celledit/$1" "/out/celledit/$1.try$t"
    mv "/out/celledit/$1.log" "/out/celledit/$1.try$t.log"
  done
  return 1
}
push() {  # DIR NAME: this model's records to the private HF dataset as soon as they finish
  for t in 1 2 3; do
    /venv/bin/python -c "import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[1], repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id=sys.argv[1], repo_type='dataset', folder_path='/out/' + sys.argv[2],
    path_in_repo=sys.argv[2], allow_patterns=[sys.argv[3] + '/*', sys.argv[3] + '.jsonl', sys.argv[3] + '.log'],
    commit_message='sft dev ' + sys.argv[2] + ' ' + sys.argv[3])" "$HF_DATASET" "$1" "$2" > /out/push.log 2>&1 \
      && { step "$1 $2: pushed to $HF_DATASET"; return 0; }
    sleep 30
  done
  step "$1 $2: HF push FAILED"; tail -5 /out/push.log
}
harness() {  # NAME WEIGHTS: frozen harness, b512, r3, all single-report dev questions
  cleanup
  PYTHONPATH=/app/src PATH=/venv/bin:$PATH OPENBLAS_NUM_THREADS=1 /venv/bin/python -c "import sys
import slim.eval.harness_job as j
j.MODELS['qwen'][0] = sys.argv.pop(1); j.main()" "$2" "$ADIR" "/out/harness/$1.jsonl" \
    b512 --search r3 > "/out/harness/$1.log" 2>&1
  cleanup
  grep -E ' correct, |^wrote |^Timeout' "/out/harness/$1.log"
  grep -qE '^wrote ' "/out/harness/$1.log"
}
model() {  # NAME WEIGHTS: both tests, each skipped if already marked done
  if [ ! -f "/out/marks/$1.harness" ]; then
    step "$1: harness"
    harness "$1" "$2" && { touch "/out/marks/$1.harness"; push harness "$1"; } || step "$1: harness FAILED"
  fi
  if [ ! -f "/out/marks/$1.celledit" ]; then
    step "$1: celledit"
    celledit "$1" "$2" && { touch "/out/marks/$1.celledit"; push celledit "$1"; } || step "$1: celledit FAILED"
  fi
}
[ "$INSTRUCT" = 1 ] && model instruct Qwen/Qwen3.5-4B
for run in $RUNS; do
  [ -f "/out/marks/$run.harness" ] && [ -f "/out/marks/$run.celledit" ] && continue
  step "$run: download and merge the adapter"
  if ( set -e
    /venv/bin/python -c "import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + '/adapter/*'], local_dir='/models')" \
      "$REPO" "$run"
    START=$(tr ' ' '\n' <<< "$STARTS" | sed -n "s|^$run=||p")
    step "$run: start $START"
    if [ "$START" = instruct ]; then
      /venv/bin/python -c "from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    local_dir='/models/start')"  # configs/sft/main.yaml
    else  # as sft.sh: the CPT checkpoint + chat vector
      for t in 1 2 3; do  # xet downloads of the CPT shards failed once mid-file (2026-12-20)
        HF_HUB_DISABLE_XET=1 /venv/bin/python -c "import sys; from huggingface_hub import snapshot_download
snapshot_download('LiranMazor/makor-cpt', allow_patterns=[sys.argv[1] + '/*'], local_dir='/models')" \
          "$START" && break
        [ "$t" = 3 ] && exit 1; sleep 30
      done
      PYTHONPATH=src /venv/bin/python -m slim.train.chat_vector --cpt "/models/$START" \
        --out /models/start > "/out/merge/$run.start.log" 2>&1
    fi
    PYTHONPATH=src /venv/bin/python -m slim.train.sft_merge /models/start \
      "/models/$run/adapter" /models/merged > "/out/merge/$run.log" 2>&1
  ); then model "$run" /models/merged; else step "$run: merge FAILED"; tail -5 "/out/merge/$run.log"; fi
  rm -rf /models
done
cleanup
step "all done"
touch /out/JOB_DONE
sleep 1800  # the laptop pulls and terminates first; this is the backstop
selfremove
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$RUNS' '$REPO' '$MAX_H' '$KEEP' '$ADIR' '$INSTRUCT' '$STARTS' > /out/job.log 2>&1 < /dev/null &"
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
ls -la "$OUT" "$OUT/harness" "$OUT/celledit" "$OUT/marks" 2>/dev/null || true
# the EXIT trap (pod.sh) terminates the pod
