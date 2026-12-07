#!/usr/bin/env bash
# Teacher check (D89 plan step 1; slim.eval.teacher_check), one throwaway RunPod GPU: MAKOR-Rerank
# (D52's 4B adapter, page text, `p3_heldout pairs`) and Qwen3-VL-Reranker-8B (page image, zero-shot)
# score the same 2,300 dev pairs, one after the other, the text side with the training runs' pinned
# libraries, the vision side with its model card's (transformers 4.57, torch 2.8).
# Scores come back to data/processed/p3_eval/teacher_check/{text,vision}/; then locally:
#   uv run --extra track python -m slim.eval.teacher_check report --wandb
# Run: bash runs/runpod/teacher_check.sh
#   env: GPUS, CLOUD (SECURE), MAX_H (2), SMOKE=1 (3 questions each, out smoke_scores.jsonl).
#        A full run needs its code committed: a run is config + commit.
# Needs RUNPOD_API_KEY in .env, and the inputs from `python -m slim.eval.teacher_check inputs`.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA GeForce RTX 5090}
D=data/processed/p3_eval/teacher_check
CFG=configs/p3/rerank-qwen3-reranker-4b.yaml
ADAPTER=data/processed/rerank_4b_lora/adapter
RES=scores LIMIT=0
[ -z "${SMOKE:-}" ] || { RES=smoke_scores; LIMIT=3; }
CODE="src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py"
CODE="$CODE src/slim/eval/teacher_check.py $CFG runs/runpod/teacher_check.sh runs/runpod/pod.sh"
PDFS=$(sed 's|.*|data/raw/&.pdf|' "$D/filings.txt" | tr -d '\r' | tr '\n' ' ')
FILES="$D/cands.jsonl $D/pages.json $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors"
for f in $FILES $PDFS; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[ -n "${SMOKE:-}" ] || [[ "$SHA" != *-dirty ]] || { echo "commit first ($CODE)"; exit 1; }
[ -n "${SMOKE:-}" ] || [ ! -s "$D/vision/$RES.jsonl" ] || echo "continuing $D/*/$RES.jsonl"
mkdir -p "$D/text" "$D/vision"
SHIP="$FILES $PDFS"
for s in text vision; do [ ! -s "$D/$s/$RES.jsonl" ] || SHIP="$SHIP $D/$s/$RES.jsonl"; done

pod_up makor-p3-teacher-check "$GPUS" "${CLOUD:-SECURE}" 1 80 "${MAX_H:-2}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-2} * 3600))")
echo "shipping code, inputs, adapter and $(echo $PDFS | wc -w) PDFs"
tar czf - src/slim/__init__.py src/slim/train src/slim/eval/__init__.py \
  src/slim/eval/p3_heldout.py src/slim/eval/teacher_check.py $CFG $SHIP |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$CFG" "$D" "$ADAPTER" "$RES" "$LIMIT" "$SHA" <<'EOF'
set -euo pipefail
CFG=$1 D=$2 ADAPTER=$3 RES=$4 LIMIT=$5 SHA=$6
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /out/text /out/vision
for s in text vision; do [ ! -s "$D/$s/$RES.jsonl" ] || cp "$D/$s/$RES.jsonl" /out/$s/scores.jsonl; done
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the training runs' set (runs/runpod/p3_train.sh), plus the reranker card script's own needs
uv pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.23.0" "peft==0.22.0" \
  accelerate "pymupdf==1.28.2" pillow pyyaml numpy scipy "qwen-vl-utils>=0.0.14" 2>&1 | tail -2
python -c "
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
# the vision reranker in its card's own stack (transformers 4.57, torch 2.8): its script breaks
# on transformers 5 (list-typed processor outputs reach get_rope_index)
uv venv -q -p 3.12 /venv2
VIRTUAL_ENV=/venv2 uv pip install -q "torch==2.8.0" "torchvision==0.23.0" "transformers==4.57.6"   accelerate "pymupdf==1.28.2" pillow pyyaml numpy scipy "qwen-vl-utils>=0.0.14" 2>&1 | tail -2
/venv2/bin/python -c "
import torch, transformers, qwen_vl_utils
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())"
read -r MODEL REV <<<"$(python -c "
import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(c['model'], c['revision'])" "$CFG")"
VREV=$(python -c "import sys; sys.path.insert(0, 'src'); from slim.eval.teacher_check import REV; print(REV)")
export HF_HUB_DISABLE_XET=1  # weights first, anonymous, with a time limit and retries
for m in "$MODEL@$REV" "Qwen/Qwen3-VL-Reranker-8B@$VREV"; do
  for t in 1 2 3; do timeout 1800 hf download "${m%@*}" --revision "${m#*@}" >/dev/null && break
    echo "weight download try $t failed ($m)"; [ "$t" = 3 ] && exit 1; done
done
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CMD="python -m slim.eval.p3_heldout pairs $CFG --data $D --out /out/text/scores.jsonl --limit $LIMIT --adapter $ADAPTER > /out/text/run.log 2>&1"
CMD="$CMD && /venv2/bin/python -m slim.eval.teacher_check vision --data $D --pdfs data/raw --out /out/vision/scores.jsonl --limit $LIMIT > /out/vision/run.log 2>&1"
CMD="$CMD && { uv pip freeze; VIRTUAL_ENV=/venv2 uv pip freeze; } | grep -iE '^(torch|transformers|peft|qwen-vl-utils|pymupdf)=' > /out/versions.txt"
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/run.log 2>&1 < /dev/null &
EOF
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "scoring; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" "tail -qn 1 /out/text/run.log /out/vision/run.log 2>/dev/null" || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" "tail -n 5 /out/run.log /out/text/run.log /out/vision/run.log 2>/dev/null"
fi
RC=${RC:-1}
mkdir -p "$TMP/out"
for try in 1 2 3; do
  "${SSH[@]}" "cd /out && tar czf - --exclude=rc ." | tar xzf - -C "$TMP/out" && break
  echo "copy attempt $try failed"; sleep 30
done
for s in text vision; do  # whatever was scored comes back, also from a pod that failed half-way
  [ ! -s "$TMP/out/$s/scores.jsonl" ] || cp "$TMP/out/$s/scores.jsonl" "$D/$s/$RES.jsonl"
  cp "$TMP/out/$s/run.log" "$D/$s/$RES.log" 2>/dev/null || true
done
cp "$TMP/out/versions.txt" "$D/versions_$RES.txt" 2>/dev/null || true
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python - <<PY
import json, pathlib

job = {"step": "teacher-check", "smoke": bool("${SMOKE:-}"), "commit": "$SHA",
       "gpu_type": "$GPUS", "usd_per_hr": $RATE, "gpu_hours": $HOURS,
       "usd": round($RATE * $HOURS, 2), "exit_code": $RC}
with (pathlib.Path("$D") / "job_$RES.jsonl").open("a") as f:  # one line per pod
    f.write(json.dumps(job) + "\n")
print(job)
PY
exit "$RC"
