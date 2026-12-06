#!/usr/bin/env bash
# Paper 3 held-out scoring (D89), one throwaway RunPod GPU: every arm of a job file (a trained
# text-search or rerank adapter, or the same model untrained) ranks the held-out reports through
# slim.eval.p3_heldout, with the training runs' pinned libraries. Rankings come back to
# data/processed/p3_eval/<job>/<arm>/; scoring and W&B then run locally:
#   uv run python -m slim.eval.p3_heldout report JOB && uv run --extra track python -m slim.eval.p3_heldout wandb JOB
# Run: bash runs/runpod/p3_eval.sh configs/p3/eval-heldout-a.yaml
#   env: GPUS, CLOUD (SECURE), MAX_H (4), SMOKE=1 (a few questions per arm; out <job>-smoke).
#        A full run needs its code committed: a run is config + commit.
# Needs RUNPOD_API_KEY in .env, and the inputs from `python -m slim.eval.p3_heldout inputs`.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB=$1
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H100 PCIe}
P=data/processed
IN=$P/p3_eval/inputs
META=$(uv run python -c "
import sys, yaml
j = yaml.safe_load(open(sys.argv[1], encoding='utf-8'))
cfgs = sorted({a['config'] for a in j['arms']})
models = sorted({(c['model'], c['revision']) for c in
                 (yaml.safe_load(open(f, encoding='utf-8')) for f in cfgs)})
print(j['name'])
print(' '.join(cfgs))
print(' '.join(sorted({a['adapter'] for a in j['arms'] if a.get('adapter')})))
print(','.join(f'{m}@{r}' for m, r in models))" "$JOB" | tr -d '\r')  # no spaces: ssh re-splits
{ read -r NAME; read -r CFGS; read -r ADAPTERS; read -r MODELS; } <<<"$META"
OUT=$P/p3_eval/$NAME${SMOKE:+-smoke}
FILES="$IN/pages.json $IN/questions.jsonl $IN/cands.json"
WEIGHTS=""
for a in $ADAPTERS; do WEIGHTS="$WEIGHTS $a/adapter_config.json $a/adapter_model.safetensors"; done
for f in $FILES $WEIGHTS; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
[ ! -e "$OUT/job.json" ] || { echo "$OUT already holds a run: move it first"; exit 1; }
DATA=$(sha256sum $FILES $WEIGHTS | python -c "
import json, sys
print(json.dumps({x.split()[1].lstrip('*'): x.split()[0] for x in sys.stdin}))")
CODE="src/slim/__init__.py src/slim/train src/slim/eval/__init__.py src/slim/eval/p3_heldout.py"
CODE="$CODE $JOB $CFGS runs/runpod/p3_eval.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[ -n "${SMOKE:-}" ] || [[ "$SHA" != *-dirty ]] || { echo "commit first ($CODE)"; exit 1; }
mkdir -p "$OUT"

pod_up "makor-p3-eval-$NAME" "$GPUS" "${CLOUD:-SECURE}" 1 100 "${MAX_H:-4}"
RATE=$(gql 'query($i: PodFilter) { pod(input: $i) { costPerHr } }' "{\"i\": {\"podId\": \"$POD\"}}" |
  json "d['pod']['costPerHr']" | tr -d '\r')
END=$(python -c "print(int($T0 + ${MAX_H:-4} * 3600))")
echo "shipping code, configs, inputs and adapters ($ADAPTERS)"
tar czf - src/slim/__init__.py src/slim/train src/slim/eval/__init__.py \
  src/slim/eval/p3_heldout.py "$JOB" $CFGS $FILES $WEIGHTS |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$JOB" "$IN" "$SHA" "$MODELS" "${SMOKE:+smoke}" <<'EOF'
set -euo pipefail
JOB=$1 IN=$2 SHA=$3 MODELS=$4 SMOKE=${5:-}  # last: ssh drops an empty argument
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
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
export HF_HUB_DISABLE_XET=1  # weights first, anonymous, with a time limit and retries
for m in ${MODELS//,/ }; do
  for t in 1 2 3; do timeout 1800 hf download "${m%@*}" --revision "${m#*@}" >/dev/null && break
    echo "weight download try $t failed ($m)"; [ "$t" = 3 ] && exit 1; done
done
CMD="python -m slim.eval.p3_heldout rank $JOB --data $IN --out /out ${SMOKE:+--smoke}"
export PYTHONPATH=src GIT_SHA=$SHA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# detached, so a dropped SSH session does not kill the run; /out/rc marks the end
setsid nohup bash -c "$CMD; echo \$? > /out/rc" > /out/rank.log 2>&1 < /dev/null &
EOF
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "ranking; polling every minute"
  until "${SSH[@]}" "[ -f /out/rc ]"; do
    [ "$(date +%s)" -lt "$END" ] || { echo "pod deadline passed"; break; }
    sleep 60
    "${SSH[@]}" "tail -n 1 /out/rank.log" || true
  done
  RC=$("${SSH[@]}" "cat /out/rc" | tr -d '\r')
  "${SSH[@]}" "tail -n 5 /out/rank.log"
fi
RC=${RC:-1}
for try in 1 2 3; do
  "${SSH[@]}" "cd /out && tar czf - --exclude=rc ." | tar xzf - -C "$OUT" && break
  echo "copy attempt $try failed"; sleep 30
done
HOURS=$(python -c "print(round(($(date +%s) - $T0) / 3600, 3))")
python - <<PY
import json, pathlib, sys, yaml

out, rc = pathlib.Path("$OUT"), $RC
arms = [a["name"] for a in yaml.safe_load(open("$JOB", encoding="utf-8"))["arms"]]
missing = [a for a in arms if not (out / a / "ranked.json.gz").exists()]
if missing:
    print("no ranking for", missing)
    rc = rc or 2
elif any(json.loads((out / a / "meta.json").read_text())["smoke"] != bool("${SMOKE:-}") for a in arms):
    print("the pod ran in the other mode (smoke / full) than this launch asked for")
    rc = rc or 3
job = {"job": "$JOB", "commit": "$SHA", "gpu_type": "$GPUS", "usd_per_hr": $RATE,
       "gpu_hours": $HOURS, "usd": round($RATE * $HOURS, 2), "exit_code": rc,
       "data_sha256": $DATA}
(out / "job.json").write_text(json.dumps(job, indent=1))
print({k: v for k, v in job.items() if k != "data_sha256"})
sys.exit(rc)
PY
