#!/usr/bin/env bash
# Retry a pod launch until its GPU is in stock: a launch refused with SUPPLY_CONSTRAINT costs
# nothing; any other failure stops the loop. The command should be detached (DETACH=1), so it
# returns once the job starts on the pod.
# Run: CLOUDS="COMMUNITY SECURE" EVERY=5 TRIES=288 bash runs/runpod/wait_gpu.sh CMD...
#   e.g. GPUS="NVIDIA L40S" MAX_H=36 DETACH=1 bash runs/runpod/wait_gpu.sh bash runs/runpod/sft.sh configs/sft/main.yaml
set -uo pipefail
EVERY=${EVERY:-5} TRIES=${TRIES:-288} CLOUDS=${CLOUDS:-COMMUNITY SECURE}
for i in $(seq "$TRIES"); do
  for c in $CLOUDS; do
    out=$(CLOUD=$c "$@" 2>&1)
    rc=$?
    if [ "$rc" = 0 ]; then
      echo "$out" | grep -v '^tar:' | tail -5
      echo "[$(date '+%m-%d %H:%M')] launched on $c (round $i)"
      exit 0
    fi
    echo "$out" | grep -q SUPPLY_CONSTRAINT || {
      echo "$out" | tail -10
      echo "failed for a reason other than stock: stopping"
      exit "$rc"
    }
  done
  echo "[$(date '+%m-%d %H:%M')] no GPU in $CLOUDS, retry in $EVERY min"
  sleep $((EVERY * 60))
done
echo "gave up after $TRIES rounds"
exit 1
