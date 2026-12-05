#!/usr/bin/env bash
# Writer bake-off, open writers (runs/runpod/rewrite_bakeoff.py): Qwen3.5-9B then Qwen3.5-27B,
# bf16, in-process vLLM on one A100 80GB, every technique on the 50 bake-off pages, then a
# throughput probe per model. Copies outputs back to data/processed/rewrite/bakeoff/<writer>/.
# Run: bash runs/runpod/rewrite_bakeoff.sh     env: GPUS, CLOUD (COMMUNITY), MAX_H (2.5), WRITERS
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB}
WRITERS=${WRITERS:-qwen9 qwen27}
B=data/processed/rewrite/bakeoff
test -f $B/pages.json || { echo "run: python runs/runpod/rewrite_bakeoff.py sample"; exit 1; }

pod_up makor-rewrite-bakeoff "$GPUS" "${CLOUD:-COMMUNITY}" 1 200 "${MAX_H:-2.5}"
echo "shipping code and pages"
"${SSH[@]}" "mkdir -p /app/$B"
tar czf - src/slim/__init__.py src/slim/data/__init__.py src/slim/data/rewrite.py \
  src/slim/data/numcheck.py configs/rewrite runs/runpod/rewrite_bakeoff.py $B/pages.json \
  $B/sample.json data/manifest.csv | "${SSH[@]}" "tar xzf - --no-same-owner -C /app"
"${SSH[@]}" bash -s <<'EOF'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q "vllm==0.34.0" pyyaml 2>&1 | tail -2
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
EOF
for w in $WRITERS; do
  echo "== $w"
  "${SSH[@]}" "cd /app && python runs/runpod/rewrite_bakeoff.py runprobe --writer $w > $B/$w.log 2>&1; \
    grep -E 'kept, drop|PROBE|Traceback|Error' $B/$w.log | tail -8" || echo "FAILED $w"
  mkdir -p $B
  "${SSH[@]}" "cd /app/$B && tar czf - $w $w.log" | tar xzf - -C $B || echo "no output for $w"
done
echo "BAKEOFF POD DONE"
