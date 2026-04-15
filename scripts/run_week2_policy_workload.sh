#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <policy:none|prev_active|hotk> <limit> <max_new_tokens> <out_dir>"
  exit 1
fi

POLICY="$1"
LIMIT="$2"
MAX_NEW="$3"
OUT_DIR="$4"
BUDGET="${PREFETCH_BUDGET:-2}"
ROOT="/hy-tmp/mixtral-offloading"

mkdir -p "$OUT_DIR"

run_one () {
  local split="$1"
  python3 "$ROOT/scripts/run_week1_workload.py" \
    --input-jsonl "$ROOT/data/workloads/public_week1/prompts_${split}.jsonl" \
    --output-jsonl "$OUT_DIR/outputs_${split}_${LIMIT}_${POLICY}.jsonl" \
    --limit "$LIMIT" \
    --max-new-tokens "$MAX_NEW" \
    --prefetch-policy "$POLICY" \
    --prefetch-budget "$BUDGET" \
    --moe-log-path "$OUT_DIR/moe_${split}_${LIMIT}_${POLICY}.jsonl" \
    --moe-routing-event-mode expanded \
    --moe-max-tokens-per-layer-log 100000 \
    --overwrite
}

echo "[$(date '+%F %T')] policy=$POLICY limit=$LIMIT max_new=$MAX_NEW budget=$BUDGET"
echo "[$(date '+%F %T')] start short"
run_one short
echo "[$(date '+%F %T')] start mid"
run_one mid
echo "[$(date '+%F %T')] start long"
run_one long
echo "[$(date '+%F %T')] done policy=$POLICY"
