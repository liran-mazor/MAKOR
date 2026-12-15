#!/usr/bin/env bash
# Early-exit rerank, dev check (D89 rerank-cost test 3; slim.eval.exit_check), one throwaway
# RunPod GPU: every arm of the job file scores the teacher check's 2,300 dev pairs through
# `p3_heldout pairs` (an arm's exit_layer reads the score after that many layers), one arm after
# the other on the same GPU, with the training runs' pinned libraries. Scores come back to
# data/processed/p3_eval/<job>/<arm>.jsonl; then locally:
#   uv run --extra track python -m slim.eval.exit_check JOB --wandb
# Run: bash runs/runpod/exit_check.sh configs/p3/exit-check.yaml
#   env: GPUS, CLOUD (SECURE), MAX_H (2), SMOKE=1 (3 questions per arm; out <job>-smoke).
#        A full run needs its code committed: a run is config + commit. A rerun after a crash
#        continues: scored questions are shipped back and skipped.
# Needs RUNPOD_API_KEY in .env, and the inputs from `python -m slim.eval.teacher_check inputs`.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB=$1
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3}
META=$(uv run python -c "
import sys, yaml
j = yaml.safe_load(open(sys.argv[1], encoding='utf-8'))
cfgs = sorted({a['config'] for a in j['arms']})
models = sorted({(c['model'], c['revision']) for c in
                 (yaml.safe_load(open(f, encoding='utf-8')) for f in cfgs)})
print(j['name'])
print(j['data'])
print(' '.join(cfgs))
print(' '.join(sorted({a['adapter'] for a in j['arms']})))
print(','.join(f'{m}@{r}' for m, r in models))
print(','.join(f\"{a['name']}:{a['config']}:{a['adapter']}:{a.get('exit_layer', 0)}\" for a in j['arms']))
" "$JOB" | tr -d '\r')  # ARMS and MODELS: no spaces or shell characters, ssh re-splits its arguments
{ read -r NAME; read -r D; read -r CFGS; read -r ADAPTERS; read -r MODELS; read -r ARMS; } <<<"$META"
OUT=data/processed/p3_eval/$NAME${SMOKE:+-smoke}
LIMIT=0
[ -z "${SMOKE:-}" ] || LIMIT=3
FILES="$D/cands.jsonl $D/pages.json"
for a in $ADAPTERS; do FILES="$FILES $a/adapter_config.json $a/adapter_model.safetensors"; done
for f in $FILES; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
DATA=$(sha256sum $FILES | python -c "
import json, sys
print(json.dumps({x.split()[1].lstrip('*'): x.split()[0] for x in sys.stdin}))")
CODE="src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py"
CODE="$CODE $JOB $CFGS runs/runpod/exit_check.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[ -n "${SMOKE:-}" ] || [[ "$SHA" != *-dirty ]] || { echo "commit first ($CODE)"; exit 1; }
mkdir -p "$OUT"
DONE=$(ls "$OUT"/*.jsonl 2>/dev/null | grep -v '/job\.jsonl$' || true)
[ -z "$DONE" ] || echo "continuing:" $DONE

pod_up "makor-p3-$NAME" "$GPUS" "${CLOUD:-SECURE}" 1 80 "${MAX_H:-2}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-2} * 3600))")
echo "shipping code, configs, pairs and adapters ($ADAPTERS)"
# one ssh stream per adapter (one stream has crawled at <1 MB/s); a stalled upload must not keep
# a paid pod idle
"${SSH[@]}" "mkdir -p /app"
ship() { tar cf - "$@" | timeout 1500 "${SSH[@]}" "tar xf - --no-same-owner -C /app"; }
ship src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py \
  "$JOB" $CFGS "$D/cands.jsonl" "$D/pages.json" $DONE
SHIPS=""
for a in $ADAPTERS; do ship "$a/adapter_config.json" "$a/adapter_model.safetensors" &
  SHIPS="$SHIPS $!"; done
for p in $SHIPS; do wait "$p"; done
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$D" "$OUT" "$LIMIT" "$SHA" "$MODELS" "$ARMS" <<'EOF'
set -euo pipefail
D=$1 OUT=$2 LIMIT=$3 SHA=$4 MODELS=$5 ARMS=$6
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /out
cp "$OUT"/*.jsonl /out/ 2>/dev/null || true  # an earlier pod's scores: `pairs` skips them
pip install -q uv 2>&1 | tail -1
uv venv -q -p 3.12 /venv && . /venv/bin/activate
# the training runs' set (runs/runpod/p3_train.sh), so an adapter is scored on the kernels it
# was trained on
uv pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.23.0" "peft==0.22.0" \
  accelerate pillow pyyaml numpy flash-linear-attention \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" 2>&1 | tail -2
python -c "
import fla.ops.gated_delta_rule, causal_conv1d, torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())" |
  tee /out/versions.txt
export HF_HUB_DISABLE_XET=1  # weights first, anonymous, with a time limit and retries
for m in ${MODELS//,/ }; do
  for t in 1 2 3; do timeout 1800 hf download "${m%@*}" --revision "${m#*@}" >/dev/null && break
    echo "weight download try $t failed ($m)"; [ "$t" = 3 ] && exit 1; done
done
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CMD=true
for a in ${ARMS//,/ }; do
  IFS=: read -r name cfg adapter layer <<<"$a"
  CMD="$CMD && python -m slim.eval.p3_heldout pairs $cfg --data $D --out /out/$name.jsonl --adapter $adapter --exit-layer $layer --limit $LIMIT > /out/$name.log 2>&1"
done
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/run.log 2>&1 < /dev/null &
EOF
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "scoring; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" 'f=$(ls -t /out/*.log | head -1); echo "$f: $(tail -n 1 "$f")"' || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" 'tail -n 3 /out/*.log'
fi
RC=${RC:-1}
for try in 1 2 3; do  # whatever was scored comes back, also from a pod that failed half-way
  "${SSH[@]}" "cd /out && tar czf - --exclude=rc ." | tar xzf - -C "$OUT" && break
  echo "copy attempt $try failed"; sleep 30
done
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python - <<PY
import json, pathlib

job = {"job": "$JOB", "smoke": bool("${SMOKE:-}"), "commit": "$SHA", "gpu_type": "$GPUS",
       "usd_per_hr": $RATE, "gpu_hours": $HOURS, "usd": round($RATE * $HOURS, 2),
       "exit_code": $RC, "data_sha256": $DATA}
with (pathlib.Path("$OUT") / "job.jsonl").open("a") as f:  # one line per pod
    f.write(json.dumps(job) + "\n")
print({k: v for k, v in job.items() if k != "data_sha256"})
PY
exit "$RC"
