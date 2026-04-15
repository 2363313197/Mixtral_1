#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <limit> <max_new_tokens> <out_dir> [layer_csv]"
  exit 1
fi

LIMIT="$1"
MAX_NEW="$2"
OUT_DIR="$3"
LAYER_CSV="${4:-${PREFETCH_LAYERS:-7,8,9,12,16,18}}"
POLICY="prev_active"
BUDGET="${PREFETCH_BUDGET:-1}"
ROOT="/hy-tmp/mixtral-offloading"

mkdir -p "$OUT_DIR"

run_one () {
  local split="$1"
  python3 "$ROOT/scripts/run_week1_workload.py"     --input-jsonl "$ROOT/data/workloads/public_week1/prompts_${split}.jsonl"     --output-jsonl "$OUT_DIR/outputs_${split}_${LIMIT}_${POLICY}_evictaware.jsonl"     --limit "$LIMIT"     --max-new-tokens "$MAX_NEW"     --prefetch-policy "$POLICY"     --prefetch-budget "$BUDGET"     --prefetch-layers "$LAYER_CSV"     --prefetch-eviction-aware     --moe-log-path "$OUT_DIR/moe_${split}_${LIMIT}_${POLICY}_evictaware.jsonl"     --moe-routing-event-mode expanded     --moe-max-tokens-per-layer-log 100000     --overwrite
}

echo "[$(date '+%F %T')] week4 policy=$POLICY budget=$BUDGET layers=$LAYER_CSV eviction_aware=1 limit=$LIMIT max_new=$MAX_NEW"
echo "[$(date '+%F %T')] start short"
run_one short
echo "[$(date '+%F %T')] start mid"
run_one mid
echo "[$(date '+%F %T')] start long"
run_one long
echo "[$(date '+%F %T')] done week4 eviction-aware policy=$POLICY"
