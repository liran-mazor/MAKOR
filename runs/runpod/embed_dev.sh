#!/usr/bin/env bash
# D65 extension check on DEV only (45 questions, 5,116 pages): encode the dev pages with
# Qwen3-Embedding-4B (runs/kaggle/embed/slim-embed.py) and rank them with BGE-M3's dense,
# sparse and multi-vector modes (runs/runpod/bgem3_multivec.py), on one throwaway RunPod pod.
# Held-out is never encoded here. Results land in data/processed/search_test/embed_out/.
# Then: uv run python -m slim.eval.embed_compare dev_sweep
# Run: bash runs/runpod/embed_dev.sh    env: GPUS, CLOUD (SECURE), MAX_H (2), ONLY (all | m3)
set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/runpod/pod.sh
GPUS=${GPUS:-NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-80GB,NVIDIA A40,NVIDIA L40S}
IN=data/processed/search_test/embed_in
OUT=data/processed/search_test/embed_out
uv run python -c "
import json; from slim.eval.embed_compare import dev_questions
json.dump([{'question': q['question'], 'filing': q['filing']} for q in dev_questions()],
          open('$IN/dev_qs.json', 'w', encoding='utf-8'), ensure_ascii=False)"

pod_up makor-embed-dev "$GPUS" "${CLOUD:-SECURE}" 1 60 "${MAX_H:-2}"
echo "shipping code and dev data"
tar czf - runs/kaggle/embed/slim-embed.py runs/runpod/bgem3_multivec.py "$IN" \
  data/processed/train_search/kaggle/corpus.jsonl data/processed/train_search/kaggle/questions.jsonl |
  "${SSH[@]}" "mkdir -p /app && tar xzf - --no-same-owner -C /app"
"${SSH[@]}" bash -s -- "${ONLY:-all}" <<'EOF'
set -e
ONLY=$1  # all | m3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /app
mkdir -p /in/search /in/train /out
cp data/processed/search_test/embed_in/{corpus,questions}.jsonl /in/search/
cp data/processed/train_search/kaggle/{corpus,questions}.jsonl /in/train/
if [ "$ONLY" != m3 ]; then
  EMB_IN=/in EMB_OUT=/out EMB_SPLITS=dev python runs/kaggle/embed/slim-embed.py qwen3-emb-4b \
    > qwen.log 2>&1 || true
  tail -3 qwen.log
fi
pip install -q FlagEmbedding "transformers>=4.44,<5" 2>&1 | tail -1; pip show FlagEmbedding | head -2
python runs/runpod/bgem3_multivec.py data/processed/search_test/embed_in/corpus.jsonl \
  data/processed/search_test/embed_in/dev_qs.json /out > m3.log 2>&1 || true
tail -3 m3.log
EOF
"${SSH[@]}" "tar czf - -C /out ." | tar xzf - -C "$OUT"
ls -la "$OUT/qwen3-emb-4b/dev" "$OUT/bgem3-mv" || true
