#!/usr/bin/env bash
# Paper 3 near-miss mining for sets B and C (D92; slim.data.p3_sets), the GPU steps, each on one
# throwaway pod:
#   embed                      BGE-M3 vectors of every page (the 27B's context line) and question,
#                              with set A's kernel script unchanged (runs/kaggle/bgem3-train)
#                              -> data/processed/p3_sets/bgem3_out/
#   score CFG DIR [ADAPTER]    every (question, candidate page) pair of DIR/cands.jsonl through
#                              the arm of CFG (slim.eval.p3_heldout pairs) -> DIR/scores_<i>.jsonl,
#                              or DIR/teacher/scores_<i>.jsonl with an ADAPTER (the embedder's
#                              teacher); <i> is this pod's shard
# Mining only reads models and is not one side of a comparison, so it runs on the cheapest card
# that fits (D89 cheaper-GPU check). A rerun of `score` continues where its file stops.
# Run: bash runs/runpod/p3_mine.sh score configs/p3/rerank-qwen3-reranker-4b.yaml data/processed/p3_sets/B/search/modal
#   env: GPUS, CLOUD (SECURE), MAX_H (6), SHARD=i/n (score: every n-th question from the i-th),
#        LIMIT=n (score: the first n questions only, out smoke_scores.jsonl)
# Needs RUNPOD_API_KEY in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
STEP=$1
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA GeForce RTX 5090}
P=data/processed/p3_sets
KERNEL=runs/kaggle/bgem3-train/slim-bgem3-train.py
CODE="src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py"
if [ "$STEP" = embed ]; then
  OUT=$P/bgem3_out RES=vectors
  FILES="$KERNEL $P/bgem3_in/corpus.jsonl $P/bgem3_in/questions.jsonl"
  NAME=makor-p3-mine-embed
else
  CFG=$2 DIR=$3 ADAPTER=${4:-} SHARD=${SHARD:-0/1}
  OUT=$DIR${ADAPTER:+/teacher}
  RES=scores_${SHARD%/*}
  [ -z "${LIMIT:-}" ] || RES=smoke_scores
  META=$(uv run python -c "
import sys, yaml
c = yaml.safe_load(open(sys.argv[1], encoding='utf-8'))
print(c['model'], c['revision'])" "$CFG" | tr -d '\r')
  read -r MODEL REV <<<"$META"
  FILES="$CODE $CFG $DIR/pages.json $DIR/cands.jsonl"
  [ -z "$ADAPTER" ] || FILES="$FILES $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors"
  [ ! -s "$OUT/$RES.jsonl" ] || FILES="$FILES $OUT/$RES.jsonl"  # a rerun continues the file
  NAME=$(echo "makor-p3-mine-${DIR#"$P"/}-${SHARD%/*}" | tr '/_' '--')
fi
for f in $FILES; do [ -d "$f" ] || [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE runs/runpod/p3_mine.sh runs/runpod/pod.sh $KERNEL)" ] || echo -dirty)
mkdir -p "$OUT"

pod_up "$NAME" "$GPUS" "${CLOUD:-SECURE}" 1 60 "${MAX_H:-6}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-6} * 3600))")
echo "shipping $FILES"
tar czf - $FILES | "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
if [ "$STEP" = embed ]; then
  "${SSH[@]}" bash -s -- "$KERNEL" "$P/bgem3_in" <<'EOF'
set -euo pipefail
KERNEL=$1 IN=$2
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /kaggle/input/p3 /kaggle/working /out   # the kernel's own paths
cp "$IN/corpus.jsonl" "$IN/questions.jsonl" /kaggle/input/p3/
CMD="python $KERNEL && cp /kaggle/working/*.npy /kaggle/working/ids.json /out/ && pip freeze | grep -iE '^(torch|transformers|sentence-transformers)=' > /out/versions.txt"
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/run.log 2>&1 < /dev/null &
EOF
else
  "${SSH[@]}" bash -s -- "$CFG" "$DIR" "$OUT/$RES.jsonl" "$MODEL" "$REV" "$SHA" "$SHARD" \
    "${LIMIT:-0}" "${ADAPTER:--}" <<'EOF'
set -euo pipefail
CFG=$1 DIR=$2 RES=$3 MODEL=$4 REV=$5 SHA=$6 SHARD=$7 LIMIT=$8 ADAPTER=$9
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /out
[ ! -s "$RES" ] || cp "$RES" /out/scores.jsonl
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the training runs' set (runs/runpod/p3_train.sh): the kernels the adapters were trained on
uv pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.23.0" "peft==0.22.0" \
  accelerate pillow pyyaml numpy flash-linear-attention \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" 2>&1 | tail -2
python -c "
import fla.ops.gated_delta_rule, causal_conv1d, torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
export HF_HUB_DISABLE_XET=1  # weights first, anonymous, with a time limit and retries
for t in 1 2 3; do timeout 1800 hf download "$MODEL" --revision "$REV" >/dev/null && break
  echo "weight download try $t failed"; [ "$t" = 3 ] && exit 1; done
CMD="python -m slim.eval.p3_heldout pairs $CFG --data $DIR --out /out/scores.jsonl --shard $SHARD --limit $LIMIT"
[ "$ADAPTER" = - ] || CMD="$CMD --adapter $ADAPTER"
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/run.log 2>&1 < /dev/null &
EOF
fi
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "running; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" "tail -n 1 /out/run.log" || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" "tail -n 5 /out/run.log"
fi
RC=${RC:-1}
mkdir -p "$TMP/out"
for try in 1 2 3; do
  "${SSH[@]}" "cd /out && tar czf - --exclude=rc ." | tar xzf - -C "$TMP/out" && break
  echo "copy attempt $try failed"; sleep 30
done
if [ "$STEP" = embed ]; then
  cp "$TMP"/out/*.npy "$TMP/out/ids.json" "$TMP/out/versions.txt" "$OUT"/ || RC=1
else  # whatever was scored comes back, also from a pod that failed half-way
  [ ! -s "$TMP/out/scores.jsonl" ] || cp "$TMP/out/scores.jsonl" "$OUT/$RES.jsonl"
fi
cp "$TMP/out/run.log" "$OUT/$RES.log" || true
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python - <<PY
import json, pathlib

job = {"step": "$STEP", "args": "${2:-} ${3:-} ${4:-}".strip(), "shard": "${SHARD:-}",
       "commit": "$SHA", "gpu_type": "$GPUS", "usd_per_hr": $RATE, "gpu_hours": $HOURS,
       "usd": round($RATE * $HOURS, 2), "exit_code": $RC}
with (pathlib.Path("$OUT") / "job_$RES.jsonl").open("a") as f:  # one line per pod
    f.write(json.dumps(job) + "\n")
print(job)
PY
exit "$RC"
