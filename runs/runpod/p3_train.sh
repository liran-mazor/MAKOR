#!/usr/bin/env bash
# Paper 3 training (D89 step 3), one run on one throwaway RunPod H100: a LoRA on the one
# Qwen3.5-4B base or its same-size specialist, picked by the config's `kind`:
#   embed | rerank  slim.train.text_lora (streams to W&B from the pod) -> data/processed/p3/<name>/
#   image           slim.train.vision_lora (ranks the held-out reports before and after)
#                   -> data/processed/vision_pilot/<name>/, then scored and logged to W&B here
# The two arms of a pair read the same files with the same seed, so they get the same batches;
# every run uses the vision pilot's pinned libraries. Each out dir gets job.json (commit, $,
# and the sha256 of every data file, so a pair can be shown to have read the same bytes).
# Run: bash runs/runpod/p3_train.sh configs/p3/text-search-4b.yaml
#   env: GPUS, CLOUD (SECURE), MAX_H (6), SMOKE=1 (6 steps and, for image, a small eval; out
#        <name>-smoke). A full run needs its code committed: a run is config + commit.
# A config with `set: DIR` trains on another question set's files (slim.data.p3_sets train)
# instead of set A's; an image config with `score_adapter: DIR` trains nothing and ranks the
# held-out rows with that saved adapter.
# Needs RUNPOD_API_KEY and WANDB_API_KEY in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
CFG=$1
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H100 PCIe}
P=data/processed
META=$(uv run python -c "
import sys, yaml
c = yaml.safe_load(open(sys.argv[1], encoding='utf-8'))
print(c['name'], c['kind'], c['model'], c['revision'], c.get('set', '-'),
      c.get('score_adapter', '-'), (c.get('distill') or {}).get('teacher', '-'))" "$CFG" |
  tr -d '\r')
read -r NAME KIND MODEL REV SET ADAPTER TEACHER <<<"$META"
if [ "$SET" = - ]; then  # set A
  ROWS=$P/rerank_train_v2.jsonl NEGS=$P/rerank_train_negs.jsonl
  RPAGES=$P/train_search/modal/pages.json GRP=$P/embed_train/groups.jsonl EPAGES=$P/embed_train/pages.json
else
  ROWS=$SET/rows.jsonl NEGS=$SET/negs.jsonl
  RPAGES=$SET/rerank_pages.json GRP=$SET/groups.jsonl EPAGES=$SET/embed_pages.json
fi
case "$KIND" in  # the run's two data files (F1, F2) and every file it reads
  embed)  F1=$GRP F2=$EPAGES FILES="$F1 $F2"; OUT=$P/p3/$NAME ;;
  rerank) F1=$NEGS F2=$RPAGES FILES="$F1 $F2"; OUT=$P/p3/$NAME ;;
  image)  F1=$ROWS F2=$NEGS FILES="$F1 $F2 $(python -c "
import json
rows = [json.loads(x) for x in open('$ROWS', encoding='utf-8')]
print(' '.join(sorted({'data/raw/' + r['filing'] + '.pdf' for r in rows})))" | tr -d '\r')"
          OUT=$P/vision_pilot/$NAME ;;
  *) echo "unknown kind '$KIND' in $CFG"; exit 1 ;;
esac
[ "$ADAPTER" = - ] ||  # an image config that only scores a trained adapter (`score_adapter`)
  FILES="$FILES $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors"
[ "$TEACHER" = - ] || FILES="$FILES $TEACHER"  # an image config with `distill`: the teacher's scores
OUT=$OUT${SMOKE:+-smoke}
for f in $FILES; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
[ ! -e "$OUT/meta.json" ] || { echo "$OUT already holds a run: move it first"; exit 1; }
grep -q '^WANDB_API_KEY=' .env || { echo "WANDB_API_KEY missing in .env"; exit 1; }
DATA=$(sha256sum $FILES | python -c "
import json, sys
print(json.dumps({x.split()[1].lstrip('*'): x.split()[0] for x in sys.stdin}))")
# dirty if any file the run uses is changed or untracked (git diff alone misses untracked files)
CODE="src/slim/__init__.py src/slim/train $CFG runs/runpod/p3_train.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[ -n "${SMOKE:-}" ] || [[ "$SHA" != *-dirty ]] || { echo "commit first ($CODE)"; exit 1; }
mkdir -p "$OUT"

pod_up "makor-p3-$NAME" "$GPUS" "${CLOUD:-SECURE}" 1 100 "${MAX_H:-6}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-6} * 3600))")
echo "shipping code, config and data ($FILES)"
tar czf - src/slim/__init__.py src/slim/train "$CFG" $FILES |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
[ "$KIND" = image ] ||  # only text_lora logs from the pod
  grep -E '^WANDB_API_KEY=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$CFG" "$KIND" "$MODEL" "$REV" "$SHA" "$F1" "$F2" "$TEACHER" \
  "${SMOKE:+smoke}" <<'EOF'
set -euo pipefail
CFG=$1 KIND=$2 MODEL=$3 REV=$4 SHA=$5 F1=$6 F2=$7 TEACHER=$8
SMOKE=${9:-}  # last: ssh drops an empty argument
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /data /out
case "$KIND" in  # the directory layout each trainer reads
  embed)  cp "$F1" /data/groups.jsonl; cp "$F2" /data/pages.json ;;
  rerank) cp "$F1" /data/rerank_train_negs.jsonl; cp "$F2" /data/pages.json ;;
  image)  cp "$F1" /data/rows.jsonl; cp "$F2" /data/negs.jsonl
          [ "$TEACHER" = - ] || cp "$TEACHER" /data/teacher.jsonl
          mkdir -p /data/pdfs && mv data/raw/*.pdf /data/pdfs/ ;;
esac
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the vision pilot's set (runs/modal_jobs/vision_pilot.py); fla + causal-conv1d give Qwen3.5's
# Gated DeltaNet kernels (else the slow torch fallback)
uv pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.23.0" "peft==0.22.0" \
  accelerate "pymupdf==1.28.2" pillow pyyaml numpy wandb flash-linear-attention \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" 2>&1 | tail -2
python -c "
import fla.ops.gated_delta_rule, causal_conv1d, torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
# weights first, anonymous, with a time limit and retries (D89: a stalled download hung a run)
export HF_HUB_DISABLE_XET=1
for t in 1 2 3; do timeout 1800 hf download "$MODEL" --revision "$REV" >/dev/null && break
  echo "weight download try $t failed"; [ "$t" = 3 ] && exit 1; done
if [ "$KIND" = image ]; then
  CMD="python -m slim.train.vision_lora run $CFG --data /data --out /out ${SMOKE:+--smoke}"
else
  CMD="python -m slim.train.text_lora $CFG --data /data --out /out ${SMOKE:+--max-steps 6}"
fi
[ ! -f .env ] || { set -a; . ./.env; set +a; }
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/train.log 2>&1 < /dev/null &
EOF
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "training; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" "tail -n 1 /out/train.log" || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" "tail -n 5 /out/train.log"
fi
RC=${RC:-1}
for try in 1 2 3; do
  "${SSH[@]}" "cd /out && tar czf - --exclude=ckpt --exclude=rc ." | tar xzf - -C "$OUT" && break
  echo "copy attempt $try failed"; sleep 30
done
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
# a full run must have done every step (a skipped or cut step breaks the budget match); image
# runs get what `vision_lora wandb` reads (commit, the pod's GPU-hours); then job.json
python - <<PY
import json, pathlib, sys

out, rc = pathlib.Path("$OUT"), $RC
if (out / "meta.json").exists():
    m = json.loads((out / "meta.json").read_text())
    print("steps", m["steps_done"], "/", m["steps_total"], "skipped", m.get("skipped_steps", 0))
    if "$KIND" == "image":
        m |= {"commit": "$SHA".removesuffix("-dirty"), "dirty": "$SHA".endswith("-dirty"),
              "where": "runpod", "gpu_hours": $HOURS}
        (out / "meta.json").write_text(json.dumps(m, indent=1))
    full = m["steps_done"] == m["steps_total"] and not m.get("skipped_steps")
    if not (m.get("finite", True) and (full or m["smoke"])):
        rc = rc or 2  # the run ended but is not the run the config describes
else:
    rc = rc or 1
job = {"config": "$CFG", "commit": "$SHA", "gpu_type": "$GPUS", "usd_per_hr": $RATE,
       "gpu_hours": $HOURS, "usd": round($RATE * $HOURS, 2), "exit_code": rc,
       "data_sha256": $DATA}
(out / "job.json").write_text(json.dumps(job, indent=1))
print(job)
sys.exit(rc)
PY
RC=$?
[ "$RC" -eq 0 ] || exit "$RC"
set -e
if [ "$KIND" = image ] && [ -z "${SMOKE:-}" ]; then
  pod_cleanup; POD="" T0=""  # the pod is done: scoring and W&B run here
  uv run python -m slim.train.vision_lora report "$NAME"
  uv run --extra track python -m slim.train.vision_lora wandb "$NAME"
fi
