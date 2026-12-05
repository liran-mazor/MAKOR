#!/usr/bin/env bash
# D65 step 10: the embedder data curve. Run b's recipe on 25% and 50% of the training questions
# (EMB_FRAC in runs/kaggle/embed-train/slim-embed-train.py, nested per seed), seeds 13 14 15,
# one RunPod pod, one run per GPU in turn. Each run encodes dev and held-out pages as the Modal
# runs did. Copies back to data/processed/search_test/embed_out/ft-b-f<pct>[.<seed>]/ (vectors,
# train_log.jsonl, stats.json; no model).
# Run: bash runs/runpod/embed_curve.sh     env: NGPU (3), GPUS, CLOUD (SECURE), MAX_H (5)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100-SXM4-80GB,NVIDIA A100 80GB PCIe}
NGPU=${NGPU:-3}
PROC=data/processed
OUT=$PROC/search_test/embed_out

pod_up makor-embed-curve "$GPUS" "${CLOUD:-SECURE}" "$NGPU" 80 "${MAX_H:-5}"
echo "shipping code and data"
"${SSH[@]}" "mkdir -p /app/in /app/corpus/search /app/corpus/train"
tar czf - -C runs/kaggle/embed-train slim-embed-train.py | "${SSH[@]}" "tar xzf - --no-same-owner -C /app"
tar czf - -C $PROC/embed_train groups.jsonl pages.json | "${SSH[@]}" "tar xzf - --no-same-owner -C /app/in"
tar czf - -C configs/bge-m3 ft_b.yaml | "${SSH[@]}" "tar xzf - --no-same-owner -C /app/in"
tar czf - -C $PROC/search_test/embed_in corpus.jsonl questions.jsonl |
  "${SSH[@]}" "tar xzf - --no-same-owner -C /app/corpus/search"
tar czf - -C $PROC/train_search/kaggle corpus.jsonl questions.jsonl |
  "${SSH[@]}" "tar xzf - --no-same-owner -C /app/corpus/train"

"${SSH[@]}" bash -s -- "$NGPU" <<'EOF'
set -e
N=$1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q sentence-transformers pyyaml 2>&1 | tail -1
python -c "import sentence_transformers, torch; print('st', sentence_transformers.__version__, 'torch', torch.__version__)"
cd /app
JOBS=(0.25:b 0.5:b 0.25:b.14 0.5:b.14 0.25:b.15 0.5:b.15)
for g in $(seq 0 $((N - 1))); do
  cmd=""
  for ((j = g; j < ${#JOBS[@]}; j += N)); do f=${JOBS[$j]%%:*}; r=${JOBS[$j]##*:}; p=f$(python -c "print(round($f*100))")
    mkdir -p /app/out/$p
    cmd+="KERNEL_T0=\$(date +%s) EMB_FRAC=$f EMB_IN=/app/in EMB_CORPUS=/app/corpus EMB_OUT=/app/out/$p "
    cmd+="python slim-embed-train.py $r 0 > run-$p-$r.log 2>&1; "; done
  CUDA_VISIBLE_DEVICES=$g nohup bash -c "$cmd" > /dev/null 2>&1 &
done
EOF
echo "training; polling every 5 min"
# [t]rain.py: the pattern must not match this check's own shell, whose command line holds it
until "${SSH[@]}" "! pgrep -f '[t]rain.py' >/dev/null"; do
  sleep 300
  "${SSH[@]}" "for f in /app/run-*.log; do echo \$f \$(grep -E 'step|done|frac|Error' \$f | tail -1); done" || true
done
"${SSH[@]}" "tail -n 3 /app/run-*.log"
for p in f25 f50; do
  for r in b b.14 b.15; do
    s=${r#b}
    mkdir -p "$OUT/ft-b-$p$s"
    "${SSH[@]}" "cd /app/out/$p/ft-$r && tar czf - held dev train_log.jsonl stats.json" |
      tar xzf - -C "$OUT/ft-b-$p$s" || echo "MISSING $p $r"
  done
done
echo "CURVE DONE"
