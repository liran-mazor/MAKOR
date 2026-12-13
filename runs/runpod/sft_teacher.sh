#!/usr/bin/env bash
# SFT teacher data (D27, phase 5 step 4; slim.train.sft_teacher, plan docs/notes/sft_teacher_run.md)
# on one throwaway RunPod GPU: Qwen3.6-27B (bf16, vLLM 0.34.0) runs the frozen harness (b512, paper
# 1's frozen search: D67 embedder, D70 0.6B reranker) on the SFT practice pool, the correct episodes are kept, and the kept turns are re-scored
# in the student's template with top-k teacher logprobs.
# Safety (COST_MODEL lessons): the job runs detached on the pod (setsid nohup); every closed shard
# goes to the private HF dataset at once; a rerun of this script on a new pod pulls the shards
# back and skips what is done; the pod removes itself when the job ends, and an on-pod backstop
# removes it after MAX_H + 15 min (terminateAfter is not a cost cap). The generate step stops
# itself if, after `gate_after` episodes, the whole run projects past the config's max_hours.
# The python tool runs in slim.sandbox without the nsjail outer wall, as the CPT dev checks (a
# throwaway pod, no secrets on it but HF_TOKEN).
# Before: uv run python -m slim.train.sft_teacher stage CONFIG   (pool reports' pages only)
#         uv run python -m slim.train.sft_teacher check CONFIG   (everything short of a GPU)
#         commit the code and the config (a run is config + commit)
# Run: bash runs/runpod/sft_teacher.sh [CONFIG]
#   env: GPUS (NVIDIA H100 80GB HBM3; no Community H200 on 2026-12-10), CLOUD (COMMUNITY), MAX_H (24), STEPS (generate filter score),
#        HF_DATASET (LiranMazor/makor-sft-teacher, private), POLL (600),
#        DETACH (0; 1 = leave right after the start, the pod ends itself),
#        LIMIT (0; N = a short test on the first N questions, under the name <name>-smokeN)
# After: pull from HF, then  uv run --extra track python -m slim.train.sft_teacher report CONFIG --wandb
# Needs RUNPOD_API_KEY and HF_TOKEN in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
CFG=${1:-configs/sft/teacher.yaml}
MAX_H=${MAX_H:-24} POLL=${POLL:-600} DETACH=${DETACH:-0}
STEPS=${STEPS:-generate filter score} LIMIT=${LIMIT:-0}
HF_DATASET=${HF_DATASET:-LiranMazor/makor-sft-teacher}
export MIN_CUDA=${MIN_CUDA:-13.0}  # vLLM 0.34 wheels need a CUDA 13 driver
source runs/runpod/pod.sh
NAME=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CFG" | tr -d '\r')
[ "$LIMIT" = 0 ] || NAME=$NAME-smoke$LIMIT  # as slim.train.sft_teacher --limit
POOL=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['pool'])" "$CFG" | tr -d '\r')
STAGE=data/processed/sft_teacher/stage
ADAPTER=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['generate'].get('reranker_adapter', ''))" "$CFG" | tr -d '\r')
SEARCH_FILES=""  # paper 1's frozen search: the trained embedder and the reranker adapter
[ -n "$ADAPTER" ] && SEARCH_FILES="data/processed/embed_model/ft-b/model data/processed/rerank_adapter/$ADAPTER/adapter"
for f in "$CFG" "$POOL" "$STAGE/page_labels.csv" "$STAGE/context_lines.jsonl" \
  ${ADAPTER:+data/processed/embed_model/ft-b/model/model.safetensors data/processed/rerank_adapter/$ADAPTER/adapter/adapter_model.safetensors}; do
  [ -s "$f" ] || { echo "missing $f (see the header)"; exit 1; }; done
CODE="src/slim :!src/slim/serve $CFG runs/runpod/sft_teacher.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[[ "$SHA" != *-dirty ]] || { echo "commit first: $CODE"; exit 1; }
OUT=data/processed/sft_teacher/$NAME
mkdir -p "$OUT"

pod_up "makor-sft-teacher-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA H100 80GB HBM3}" "${CLOUD:-COMMUNITY}" 1 200 "$MAX_H"
echo "$POD" >> "$OUT/pod_ids"
SSH=(ssh -o ConnectTimeout=20 "${SSH[@]:1}")  # a hung connect must fail, not wait forever
for try in 1 2 3; do
  # shellcheck disable=SC2086  # SEARCH_FILES is a list of paths
  tar czf - --exclude=src/slim/serve src/slim "$CFG" "$POOL" "$STAGE" $SEARCH_FILES | "${SSH[@]}" "mkdir -p /app /out && tar xzf - --no-same-owner -C /app" \
    && break
  echo "shipping failed (try $try)"; [ "$try" = 3 ] && exit 1; sleep 20
done
{ grep -E '^HF_TOKEN=' .env | tr -d '\r'; echo "HF_DATASET=$HF_DATASET"; echo "GIT_SHA=$SHA"; } |
  "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" "cat > /app/job.sh" <<'EOF'
#!/usr/bin/env bash
# on the pod: bash /app/job.sh CFG NAME MAX_H "STEPS" LIMIT
set -uo pipefail
CFG=$1 NAME=$2 MAX_H=$3 STEPS=$4 LIMIT=$5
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
finish() {  # $1 = DONE or FAILED: every log (job, env, steps with their vLLM output) goes to HF, then the pod goes
  touch "/out/JOB_$1"
  /venv/bin/python -c "import glob, os, sys
from huggingface_hub import HfApi
pod = os.environ.get('RUNPOD_POD_ID', 'pod')
for f in glob.glob('/out/*.log'):
    HfApi().upload_file(path_or_fileobj=f, repo_id=os.environ['HF_DATASET'], repo_type='dataset',
        path_in_repo=sys.argv[1] + '/logs/' + pod + '/' + os.path.basename(f))" \
    "$NAME" || true
  sleep 120  # a laptop poll can still pull /out
  selfremove
  exit 0
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
step "env: vLLM venv (harness_job's pin)"
( set -e
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=/root/.local/bin:$PATH
  uv venv -q -p 3.12 /venv
  VIRTUAL_ENV=/venv uv pip install -q vllm==0.34.0 huggingface_hub pyyaml numpy \
    bm25s sentence-transformers peft  # the frozen search, as runs/runpod/harness.sh
) > /out/env.log 2>&1 || { tail -20 /out/env.log; step "env failed"; finish FAILED; }
/venv/bin/python -c "import torch, vllm; assert torch.cuda.is_available()
print('torch', torch.__version__, 'vllm', vllm.__version__, torch.cuda.get_device_name())"
read -r MODEL REV <<<"$(/venv/bin/python -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1]))
print(c['teacher'], c['teacher_revision'])" "$CFG")"
step "weights: $MODEL@$REV"
for t in 1 2 3; do
  timeout 3600 /venv/bin/hf download "$MODEL" --revision "$REV" > /out/download.log 2>&1 && break
  step "weight download try $t failed"; [ "$t" = 3 ] && finish FAILED
done
export PYTHONPATH=/app/src PATH=/venv/bin:$PATH OPENBLAS_NUM_THREADS=1
# flashinfer JIT-builds its sampler and fails on this image (CUDA 12.8 toolkit, torch cu130):
# the PyTorch sampler, as runs/runpod/serve_bench.sh
export VLLM_USE_FLASHINFER_SAMPLER=0
for s in $STEPS; do
  step "$s"
  python -m slim.train.sft_teacher "$s" "$CFG" --out "/out/$NAME" --limit "$LIMIT" > "/out/$s.log" 2>&1
  rc=$?
  pkill -f '[v]llm serve' || true
  tail -n 40 "/out/$s.log"
  [ "$rc" = 2 ] && { step "$s: stopped by the budget gate (shards kept on HF)"; finish FAILED; }
  [ "$rc" = 0 ] || { step "$s: FAILED ($rc)"; finish FAILED; }
done
step "all done"
finish DONE
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$CFG' '$NAME' '$MAX_H' '$STEPS' '$LIMIT' > /out/job.log 2>&1 < /dev/null &"
echo "job started detached on pod $POD (records go to $HF_DATASET/$NAME)"
if [ "$DETACH" = 1 ]; then
  POD=""  # the pod ends itself; the EXIT trap must not terminate it
  exit 0
fi
pull() { "${SSH[@]}" "cd /out && tar czf - --exclude='$NAME/episodes' --exclude='$NAME/scores' ." 2>/dev/null |
  tar xzf - -C "$OUT" 2>/dev/null; }
miss=0
while :; do
  sleep "$POLL"
  if pull; then miss=0; else miss=$((miss + 1)); echo "pull failed ($miss)"; fi
  tail -n 2 "$OUT/job.log" "$OUT/generate.log" "$OUT/score.log" 2>/dev/null | grep -v '^$' || true
  [ -e "$OUT/JOB_DONE" ] && { echo "job done"; break; }
  [ -e "$OUT/JOB_FAILED" ] && { echo "job failed (see $OUT/*.log)"; break; }
  [ "$miss" -ge 6 ] && { echo "pod unreachable for 6 polls"; break; }
  [ $(( $(date +%s) - T0 )) -ge $(( MAX_H * 3600 )) ] && { echo "MAX_H reached"; break; }
done
pull || true
# the EXIT trap (pod.sh) terminates the pod; the records are on HF
