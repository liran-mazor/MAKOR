#!/usr/bin/env bash
# Retries cpt.sh while RunPod has no GPU of the asked type (SUPPLY_CONSTRAINT: no pod was made,
# so a retry spends nothing). Any other failure stops at once.
# Run: bash runs/runpod/cpt_retry.sh configs/cpt/raw.yaml 0   (env as cpt.sh; WAIT seconds, 120)
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=$(mktemp)
for i in $(seq 1 "${TRIES:-180}"); do
  bash runs/runpod/cpt.sh "$@" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && exit 0
  grep -q SUPPLY_CONSTRAINT "$LOG" || exit "$rc"
  echo "no GPU free (try $i); retrying in ${WAIT:-120}s"
  sleep "${WAIT:-120}"
done
exit 1
