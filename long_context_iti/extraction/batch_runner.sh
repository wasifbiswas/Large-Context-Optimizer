#!/usr/bin/env bash
set -euo pipefail

# Sequential overnight extraction: kvpairs first, then mdqa.
# Logs GPU usage every 60s while each extraction process runs.

MODEL_ALIAS="${1:-mistral}"
MAX_INPUT_TOKENS="${2:-512}"
EXTRACT_BATCH_SIZE="${3:-1}"
LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/logs"
mkdir -p "$LOG_DIR"

run_with_gpu_logging() {
  local task="$1"
  local run_log="$LOG_DIR/${MODEL_ALIAS}_${task}_run.log"
  local gpu_log="$LOG_DIR/${MODEL_ALIAS}_${task}_gpu.log"

  echo "[$(date)] Starting task=${task} model=${MODEL_ALIAS}" | tee -a "$run_log"

  python extraction/extract_embeddings.py --task "$task" --model "$MODEL_ALIAS" --batch-size "$EXTRACT_BATCH_SIZE" --max-input-tokens "$MAX_INPUT_TOKENS" \
    > "$run_log" 2>&1 &
  local pid=$!

  while kill -0 "$pid" 2>/dev/null; do
    nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu \
      --format=csv,noheader,nounits >> "$gpu_log" || true
    sleep 60
  done

  wait "$pid"
  local exit_code=$?

  echo "[$(date)] Finished task=${task} exit_code=${exit_code}" | tee -a "$run_log"
  return "$exit_code"
}

run_with_gpu_logging kvpairs
run_with_gpu_logging mdqa

echo "All extraction tasks completed for model=${MODEL_ALIAS} (max_input_tokens=${MAX_INPUT_TOKENS}, batch_size=${EXTRACT_BATCH_SIZE})."
