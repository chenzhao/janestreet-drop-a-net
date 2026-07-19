#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-runs/recovery_$(date +%Y%m%d_%H%M%S)}"
LOG_PATH="${LOG_PATH:-logs/recovery.log}"
EPOCHS="${EPOCHS:-900}"
DEVICE="${DEVICE:-cuda}"
TARGET_COLUMN="${TARGET_COLUMN:-pred}"
CANDIDATE_BATCH_SIZE="${CANDIDATE_BATCH_SIZE:-4096}"
ROW_BATCH_SIZE="${ROW_BATCH_SIZE:-2048}"
POLICY_BATCH_SIZE="${POLICY_BATCH_SIZE:-256}"
POLICY_EVAL_SAMPLES="${POLICY_EVAL_SAMPLES:-512}"
RESUME="${RESUME:-0}"

mkdir -p "$(dirname "$LOG_PATH")" "$OUTPUT_DIR"

{
  echo "[recover] started_at=$(date -Is)"
  echo "[recover] host=$(hostname) pwd=$(pwd)"
  echo "[recover] output_dir=$OUTPUT_DIR target=$TARGET_COLUMN epochs=$EPOCHS device=$DEVICE"
  command -v nvidia-smi >/dev/null && nvidia-smi || true
  python pipeline.py \
    --pieces-dir pieces \
    --csv-path historical_data.csv \
    --target-column "$TARGET_COLUMN" \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --policy-batch-size "$POLICY_BATCH_SIZE" \
    --policy-eval-samples "$POLICY_EVAL_SAMPLES" \
    --candidate-batch-size "$CANDIDATE_BATCH_SIZE" \
    --row-batch-size "$ROW_BATCH_SIZE" \
    $(if [[ "$RESUME" == "1" ]]; then echo "--resume"; fi)
  echo "[recover] finished_at=$(date -Is)"
} 2>&1 | tee -a "$LOG_PATH"
