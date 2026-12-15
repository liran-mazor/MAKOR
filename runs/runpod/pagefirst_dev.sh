#!/usr/bin/env bash
# Page-first rerank test, dev quality (D89 exploratory test; slim.eval.pagefirst), one throwaway
# RunPod GPU: every arm of slim.eval.pagefirst.ARMS (the current rerank LoRA, its seed-1 run and
# the page-first LoRA) scores the teacher check's 2,300 dev pairs
# (p3_eval/teacher_check/{cands.jsonl,pages.json}) through `p3_heldout pairs`, each in its own
# prompt order, one after the other, with the training runs' pinned libraries.
# Scores come back to data/processed/p3_eval/pagefirst/<arm>/; then locally:
#   uv run --extra track python -m slim.eval.pagefirst dev --wandb
# Run: bash runs/runpod/pagefirst_dev.sh
#   env: GPUS (NVIDIA L40S), CLOUD (COMMUNITY), MAX_H (1), SMOKE=1 (3 questions per arm, out
#        smoke_scores.jsonl). A full run needs its code committed: a run is config + commit.
# Needs RUNPOD_API_KEY in .env, and the inputs from `python -m slim.eval.teacher_check inputs`.
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA L40S}
IN=data/processed/p3_eval/teacher_check
D=data/processed/p3_eval/pagefirst
RES=scores LIMIT=0
[ -z "${SMOKE:-}" ] || { RES=smoke_scores; LIMIT=3; }
META=$(uv run python -c "
import yaml
from slim.eval.pagefirst import ARMS
cfgs = {a: yaml.safe_load(open(c, encoding='utf-8')) for a, (c, _) in ARMS.items()}
assert all(cfgs[a]['name'] == a for a in ARMS)
print(' '.join(ARMS))
print(' '.join(c for c, _ in ARMS.values()))
print(' '.join(p for _, p in ARMS.values()))
print(','.join(sorted({c['model'] + '@' + c['revision'] for c in cfgs.values()})))" | tr -d '\r')
{ read -r ARMS; read -r CFGS; read -r ADAPTERS; read -r MODELS; } <<<"$META"
FILES="$IN/cands.jsonl $IN/pages.json"
for a in $ADAPTERS; do FILES="$FILES $a/adapter_config.json $a/adapter_model.safetensors"; done
for f in $FILES; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
for a in $ARMS; do
  [ ! -s "$D/$a/$RES.jsonl" ] || { echo "$D/$a/$RES.jsonl exists: move it first"; exit 1; }
done
DATA=$(sha256sum $FILES | python -c "
import json, sys
print(json.dumps({x.split()[1].lstrip('*'): x.split()[0] for x in sys.stdin}))")
CODE="src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py"
CODE="$CODE src/slim/eval/pagefirst.py $CFGS runs/runpod/pagefirst_dev.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[ -n "${SMOKE:-}" ] || [[ "$SHA" != *-dirty ]] || { echo "commit first ($CODE)"; exit 1; }
for a in $ARMS; do mkdir -p "$D/$a"; done

pod_up makor-p3-pagefirst-dev "$GPUS" "${CLOUD:-COMMUNITY}" 1 80 "${MAX_H:-1}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-1} * 3600))")
echo "shipping code, configs, dev pairs and adapters ($ARMS)"
# one ssh stream per adapter, each with a time limit (as serve_bench.sh: one stream has crawled)
"${SSH[@]}" "mkdir -p /app"
ship() { tar cf - "$@" | timeout 1500 "${SSH[@]}" "tar xf - --no-same-owner -C /app"; }
ship src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py \
  $CFGS "$IN/cands.jsonl" "$IN/pages.json"
SHIPS=""
for a in $ADAPTERS; do ship "$a/adapter_config.json" "$a/adapter_model.safetensors" &
  SHIPS="$SHIPS $!"; done
for p in $SHIPS; do wait "$p"; done
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
# ssh joins arguments with spaces: lists travel comma-separated
"${SSH[@]}" bash -s -- "$IN" "$LIMIT" "$SHA" "$MODELS" "${ARMS// /,}" "${CFGS// /,}" \
  "${ADAPTERS// /,}" <<'EOF'
set -euo pipefail
IN=$1 LIMIT=$2 SHA=$3 MODELS=$4
read -ra ARMS <<<"${5//,/ }"; read -ra CFGS <<<"${6//,/ }"; read -ra ADAPTERS <<<"${7//,/ }"
cd /app
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
mkdir -p /out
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
CMD=true
for i in "${!ARMS[@]}"; do
  mkdir -p "/out/${ARMS[$i]}"
  CMD="$CMD && python -m slim.eval.p3_heldout pairs ${CFGS[$i]} --data $IN --limit $LIMIT"
  CMD="$CMD --out /out/${ARMS[$i]}/scores.jsonl --adapter ${ADAPTERS[$i]} > /out/${ARMS[$i]}/run.log 2>&1"
done
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/run.log 2>&1 < /dev/null &
EOF
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "scoring; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" "tail -qn 1 /out/*/run.log 2>/dev/null | tail -n 1" || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" "tail -n 3 /out/run.log /out/*/run.log 2>/dev/null"
fi
RC=${RC:-1}
mkdir -p "$TMP/out"
for try in 1 2 3; do
  "${SSH[@]}" "cd /out && tar czf - --exclude=rc ." | tar xzf - -C "$TMP/out" && break
  echo "copy attempt $try failed"; sleep 30
done
for a in $ARMS; do  # whatever was scored comes back, also from a pod that failed half-way
  [ ! -s "$TMP/out/$a/scores.jsonl" ] || cp "$TMP/out/$a/scores.jsonl" "$D/$a/$RES.jsonl"
  cp "$TMP/out/$a/run.log" "$D/$a/$RES.log" 2>/dev/null || true
done
cp "$TMP/out/versions.txt" "$D/versions_$RES.txt" 2>/dev/null || true
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python - <<PY
import json, pathlib

job = {"step": "pagefirst-dev", "smoke": bool("${SMOKE:-}"), "commit": "$SHA", "arms": "$ARMS".split(),
       "pod": "$POD", "gpu_type": "$GPUS", "usd_per_hr": $RATE, "gpu_hours": $HOURS,
       "usd": round($RATE * $HOURS, 2), "exit_code": $RC, "data_sha256": $DATA}
with (pathlib.Path("$D") / "jobs.jsonl").open("a") as f:  # one line per pod
    f.write(json.dumps(job) + "\n")
print({k: v for k, v in job.items() if k != "data_sha256"})
PY
exit "$RC"
