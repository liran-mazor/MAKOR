#!/usr/bin/env bash
# D65 industry benchmark, open models: 5 embedders and 3 rerankers on the 504 held-out questions,
# one RunPod GPU, one model at a time (runs/runpod/industry_open.py). Copies vectors back to
# data/processed/search_test/embed_out/<name>/held/ and reranker scores to
# data/processed/stage2/grid/scores-<name>.json. A model that fails is reported and skipped.
# Run: bash runs/runpod/industry_open.sh     env: GPUS, CLOUD (SECURE), MAX_H (6), MODELS
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100-SXM4-80GB,NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA H100 80GB HBM3}
MODELS=${MODELS:-embed:harrier-0.6b embed:dicta-neodictabert-embed embed:qwen3-emb-8b embed:nemotron-3-embed-8b embed:harrier-27b rerank:bge-reranker-v2-m3 rerank:zerank-2 rerank:qwen3-reranker-8b}
PROC=data/processed

pod_up makor-industry "$GPUS" "${CLOUD:-SECURE}" 1 150 "${MAX_H:-6}"
echo "shipping code and data"
"${SSH[@]}" "mkdir -p /app/data /out"
tar czf - -C runs/runpod industry_open.py -C ../modal_jobs train_4b.py |
  "${SSH[@]}" "tar xzf - --no-same-owner -C /app"
tar czf - -C $PROC rerank_train_v2.jsonl -C train_search/kaggle corpus.jsonl \
  -C ../modal pages.json -C ../../stage2/grid union_cands.json union_pages.json |
  "${SSH[@]}" "tar xzf - --no-same-owner -C /app/data"
"${SSH[@]}" bash -s <<'EOF'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q "transformers==5.23.0" "sentence-transformers>=5.4.1" peft accelerate modal 2>&1 | tail -1
python -c "import sentence_transformers as s, transformers as t; print('st', s.__version__, 'tf', t.__version__)"
EOF
for job in $MODELS; do
  kind=${job%%:*}; name=${job##*:}
  echo "== $kind $name"
  "${SSH[@]}" "cd /app && python industry_open.py $kind $name > $name.log 2>&1 && tail -2 $name.log" ||
    echo "FAILED $name"
done
mkdir -p "$PROC/search_test/embed_out" "$PROC/stage2/grid"
"${SSH[@]}" "cd /out/emb && tar czf - ." | tar xzf - -C "$PROC/search_test/embed_out" || echo "no embeddings"
"${SSH[@]}" "cd /out/rr && tar czf - ." | tar xzf - -C "$PROC/stage2/grid" || echo "no reranker scores"
echo "INDUSTRY DONE"
