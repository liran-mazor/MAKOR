#!/usr/bin/env bash
# LoRA SFT of the student on the kept teacher episodes, logit distillation (D27; slim.train.sft),
# one config on one throwaway RunPod GPU. The teacher data (episodes + top-64 scores of run
# sft-teacher-v3) comes from the private HF dataset; the id lists go from this machine (the HF
# copies predate the 2026-12-16 refusal drop). raw / rewrite starts: the CPT dose is pulled from
# LiranMazor/makor-cpt and the chat vector is applied on the pod (D83), as cpt_dev.sh does.
# Safety (COST_MODEL lessons): the job runs detached on the pod (setsid nohup); each epoch's
# adapter goes to the config's private HF repo as it is saved; the logs and meta.json go there at
# the end; the pod removes itself when the job ends, and an on-pod backstop removes it after
# MAX_H + 15 min (terminateAfter is not a cost cap).
# Before: commit the code and the configs (a run is config + commit).
# Run: bash runs/runpod/sft.sh configs/sft/main.yaml
#   env: GPUS (NVIDIA H100 80GB HBM3), CLOUD (COMMUNITY), MAX_H (12), POLL (600),
#        DETACH (0; 1 = leave right after the start, the pod ends itself),
#        MAX_STEPS (smoke: stop after N steps, no adapter push; W&B name <name>-smoke)
# After: data/processed/sft/<name>/ holds meta.json and the logs; the adapter is on HF.
# Needs RUNPOD_API_KEY, WANDB_API_KEY and HF_TOKEN in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
CFG=$1
MAX_H=${MAX_H:-12} POLL=${POLL:-600} DETACH=${DETACH:-0} MAX_STEPS=${MAX_STEPS:-}
source runs/runpod/pod.sh
read -r NAME START TEACHER REPO <<<"$(uv run python -c "import sys
from slim.train.sft import load_config
c = load_config(sys.argv[1]); print(c['name'], c['start'], c['teacher_run'], c['hf_repo'])" "$CFG" | tr -d '\r')"
IDS="data/processed/sft_teacher/$TEACHER/train_ids.txt data/processed/sft_teacher/$TEACHER/kept_ids.txt"
for f in $CFG $IDS; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
CODE="src/slim :!src/slim/serve configs/sft runs/runpod/sft.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
[[ "$SHA" != *-dirty ]] || [ -n "$MAX_STEPS" ] || { echo "commit first: $CODE"; exit 1; }
OUT=data/processed/sft/$NAME
mkdir -p "$OUT"

pod_up "makor-sft-$NAME-$(date +%m%d-%H%M)" "${GPUS:-NVIDIA H100 80GB HBM3}" "${CLOUD:-COMMUNITY}" 1 150 "$MAX_H"
echo "$POD" >> "$OUT/pod_ids"
SSH=(ssh -o ConnectTimeout=20 "${SSH[@]:1}")  # a hung connect must fail, not wait forever
for try in 1 2 3; do
  # shellcheck disable=SC2086  # IDS is a list of paths
  tar czf - --exclude=src/slim/serve src/slim configs/sft $IDS |
    "${SSH[@]}" "mkdir -p /app /out && tar xzf - --no-same-owner -C /app" && break
  echo "shipping failed (try $try)"; [ "$try" = 3 ] && exit 1; sleep 20
done
{ grep -E '^(HF_TOKEN|WANDB_API_KEY)=' .env | tr -d '\r'; echo "GIT_SHA=$SHA"; echo "HF_REPO=$REPO"; } |
  "${SSH[@]}" "cat > /app/.env"
"${SSH[@]}" "cat > /app/job.sh" <<'EOF'
#!/usr/bin/env bash
# on the pod: bash /app/job.sh CFG NAME START TEACHER MAX_H MAX_STEPS
set -uo pipefail
CFG=$1 NAME=$2 START=$3 TEACHER=$4 MAX_H=$5 MAX_STEPS=${6:-}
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
finish() {  # $1 = DONE or FAILED: logs and meta.json go to the HF repo, then the pod goes
  touch "/out/JOB_$1"
  python -c "import glob, os, sys
from huggingface_hub import HfApi, create_repo
create_repo(os.environ['HF_REPO'], private=True, exist_ok=True)
pod = os.environ.get('RUNPOD_POD_ID', 'pod')
for f in glob.glob('/out/*.log') + glob.glob('/out/' + sys.argv[1] + '*/meta.json'):
    HfApi().upload_file(path_or_fileobj=f, repo_id=os.environ['HF_REPO'],
        path_in_repo=sys.argv[1] + '/logs/' + pod + '/' + os.path.basename(f))" "$NAME" || true
  sleep 120  # a laptop poll can still pull /out
  selfremove
  exit 0
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
step "env"
# p3_train.sh's venv: the image's torch 2.8 dev build ships Triton 3.3, on which fla's Gated
# DeltaNet kernels fail to compile on Hopper (2026-12-16 smoke); torch 2.9.1 brings a newer Triton
( set -e
  pip install -q uv
  uv venv -q -p 3.12 /venv
  VIRTUAL_ENV=/venv uv pip install -q "torch==2.9.1" "transformers==5.23.0" "peft==0.22.0" wandb \
    pyyaml huggingface_hub safetensors numpy bm25s flash-linear-attention "jinja2>=3.1.6" \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
) > /out/env.log 2>&1 || { tail -20 /out/env.log; step "env failed"; finish FAILED; }
. /venv/bin/activate
python -c "import torch, transformers, peft, fla, causal_conv1d; assert torch.cuda.is_available()
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
export PYTHONPATH=/app/src HF_HUB_DISABLE_XET=1
step "teacher data: $TEACHER"
for t in 1 2 3; do
  timeout 3600 hf download LiranMazor/makor-sft-teacher --repo-type dataset --local-dir /data \
    --include "$TEACHER/episodes/*" --include "$TEACHER/scores/*" > /out/data.log 2>&1 && break
  step "data download try $t failed"; [ "$t" = 3 ] && finish FAILED
done
cp "/app/data/processed/sft_teacher/$TEACHER/"*_ids.txt "/data/$TEACHER/"
START_ARG=""
if [ "$START" != instruct ]; then
  step "start: $START + chat vector"
  ( set -e
    timeout 3600 hf download LiranMazor/makor-cpt --local-dir /models --include "$START/*"
    python -m slim.train.chat_vector --cpt "/models/$START" --out /models/start
  ) > /out/start.log 2>&1 || { tail -20 /out/start.log; step "start failed"; finish FAILED; }
  rm -rf "/models/${START%%/*}"
  START_ARG="--start /models/start"
fi
step "train"
# shellcheck disable=SC2086  # START_ARG is empty or two words
python -m slim.train.sft "$CFG" --data "/data/$TEACHER" --out /out $START_ARG \
  ${MAX_STEPS:+--max-steps "$MAX_STEPS"} > /out/train.log 2>&1
rc=$?
tail -n 20 /out/train.log
[ "$rc" = 0 ] || { step "train FAILED ($rc)"; finish FAILED; }
step "all done"
finish DONE
EOF
"${SSH[@]}" "setsid nohup bash /app/job.sh '$CFG' '$NAME' '$START' '$TEACHER' '$MAX_H' '$MAX_STEPS' > /out/job.log 2>&1 < /dev/null &"
echo "job started detached on pod $POD (adapter and logs go to $REPO/$NAME)"
if [ "$DETACH" = 1 ]; then
  POD=""  # the pod ends itself; the EXIT trap must not terminate it
  exit 0
fi
pull() { "${SSH[@]}" "cd /out && tar czf - --exclude='*/adapter*' ." 2>/dev/null | tar xzf - -C "$OUT" 2>/dev/null; }
miss=0
while :; do
  sleep "$POLL"
  if pull; then miss=0; else miss=$((miss + 1)); echo "pull failed ($miss)"; fi
  tail -n 2 "$OUT/job.log" "$OUT/train.log" 2>/dev/null | grep -v '^$' || true
  [ -e "$OUT/JOB_DONE" ] && { echo "job done"; break; }
  [ -e "$OUT/JOB_FAILED" ] && { echo "job failed (see $OUT/*.log)"; break; }
  [ "$miss" -ge 6 ] && { echo "pod unreachable for 6 polls"; break; }
  [ $(( $(date +%s) - T0 )) -ge $(( MAX_H * 3600 )) ] && { echo "MAX_H reached"; break; }
done
pull || true
# the EXIT trap (pod.sh) terminates the pod; the adapter and logs are on HF
