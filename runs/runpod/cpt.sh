#!/usr/bin/env bash
# Continued pretraining, one arm x one seed, on one throwaway RunPod H100 (D26, D82, D83).
# Trains Qwen3.5-4B-Base with src/slim/train/cpt.py, streams to W&B (makor-cpt), and pushes each
# exported dose (bf16) to the private HF repo in the config. The pod's disk is lost at exit:
# weights live on HF, the run record (meta.json, log) comes back to data/processed/cpt/runs/.
# Then, per dose: uv run python -m slim.train.chat_vector --cpt DIR --out DIR (D83 step 5).
# Run: bash runs/runpod/cpt.sh configs/cpt/raw.yaml 0
#   env: GPUS, CLOUD (SECURE), MAX_H (14: a run trains ~10.8 h on an A100, +1.5 h of branches
#        on raw seed 0, + ~25 min setup and saves), MAX_STEPS (smoke: stop early, save+reload, export on
#        the pod, chat vector + one reply on it, only small json pushed to HF under smoke/)
# Needs RUNPOD_API_KEY, WANDB_API_KEY and HF_TOKEN in .env.
set -euo pipefail
cd "$(dirname "$0")/../.."
CFG=$1 SEED=$2
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA H100 80GB HBM3,NVIDIA H100 NVL,NVIDIA H100 PCIe}
# dirty if any file the run uses is changed or untracked (git diff alone misses untracked files)
CODE="src/slim/__init__.py src/slim/train/__init__.py src/slim/train/cpt.py src/slim/train/chat_vector.py configs/cpt runs/runpod/cpt.sh runs/runpod/pod.sh"
SHA=$(git rev-parse HEAD)$([ -z "$(git status --porcelain -- $CODE)" ] || echo -dirty)
ARM=$(uv run python -c "from slim.train.cpt import load_config; print(load_config('$CFG')['arm'])" | tr -d '\r')
# every data file the run reads (the placebo also reads the matched arm's report file to count)
FILES=$(uv run python -c "
from slim.train.cpt import load_config
c = load_config('$CFG'); fs = ['$CFG'] + [s['path'] for s in c['sources'].values()]
fs += [s['path'] for s in (c.get('eval_sets') or {}).values()]  # held-out + dev loss sets
if c.get('match_tokens_of'):
    m = load_config(c['match_tokens_of']); fs.append(c['match_tokens_of'].replace('\\\\', '/'))
    fs += [s['path'] for s in m['sources'].values() if s.get('kind') == 'report']
print(' '.join(dict.fromkeys(fs)))" | tr -d '\r')
for f in $FILES; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
OUT=data/processed/cpt/runs
mkdir -p "$OUT"

pod_up "makor-cpt-$ARM-s$SEED" "$GPUS" "${CLOUD:-SECURE}" 1 300 "${MAX_H:-14}"
echo "shipping code, config and data ($FILES)"
tar czf - src/slim/__init__.py src/slim/train $FILES |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
grep -E '^(WANDB_API_KEY|HF_TOKEN)=' .env | tr -d '\r' | "${SSH[@]}" "cat > /app/.env"
set +e  # from here: keep the exit code, bring back what the pod holds, then fail loudly
"${SSH[@]}" bash -s -- "$CFG" "$SEED" "$SHA" "${MAX_STEPS:-}" <<'EOF'
set -euo pipefail
CFG=$1 SEED=$2 SHA=$3 MAX_STEPS=${4:-}  # ssh drops an empty argument
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /app
set -a; . ./.env; set +a
# same transformers as the dev machine; fla + causal-conv1d give the Gated DeltaNet kernels;
# bitsandbytes for optim: adamw_8bit; liger-kernel for `liger: true`
pip install -q "transformers==5.23.0" wandb pyyaml huggingface_hub safetensors bitsandbytes \
  flash-linear-attention liger-kernel "jinja2>=3.1.6" 2>&1 | tail -2
# causal-conv1d's setup imports torch (to fetch its prebuilt wheel): no build isolation
pip install -q --no-build-isolation causal-conv1d 2>&1 | tail -2
python -c "import torch, transformers, fla, bitsandbytes, liger_kernel; print(torch.__version__, transformers.__version__)"
mkdir -p /out
# each exported dose is pushed to HF from inside the job, right after export
PYTHONPATH=src GIT_SHA=$SHA python -m slim.train.cpt "$CFG" --seed "$SEED" --out /out \
  ${MAX_STEPS:+--max-steps "$MAX_STEPS"} 2>&1 | tee /out/cpt.log
if [ -n "$MAX_STEPS" ]; then  # smoke: the chat-vector step on the smoke export, then one reply
  D=$(ls -d /out/*/dose-* | head -1)
  PYTHONPATH=src python -m slim.train.chat_vector --cpt "$D" --out /out/chat 2>&1 | tail -5 | tee -a /out/cpt.log
  PYTHONPATH=src python - <<'PY' 2>&1 | tee -a /out/cpt.log
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("/out/chat")
m = AutoModelForCausalLM.from_pretrained("/out/chat", dtype=torch.bfloat16).to("cuda")
msgs = [{"role": "user", "content": "מה זה דוח רבעוני? ענה במשפט אחד."}]
x = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                            return_tensors="pt", return_dict=True).to("cuda")
y = m.generate(**x, max_new_tokens=60, do_sample=False)
print("chat check:", tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
PY
  rm -rf /out/chat
fi
EOF
RC=$?
echo "training exit code $RC"
"${SSH[@]}" "cd /out && tar czf - --exclude='state.pt*' --exclude='*/dose-*' ." | tar xzf - -C "$OUT"
if [ "$RC" -ne 0 ]; then
  # the HF push may not have happened: copy every exported dose back before the pod is torn down
  echo "FAILED: copying exported doses back to $OUT before teardown"
  "${SSH[@]}" "cd /out && tar cf - */dose-* 2>/dev/null" | tar xf - -C "$OUT" || true
  ls -la "$OUT"
  exit "$RC"
fi
set -e
ls -la "$OUT"
