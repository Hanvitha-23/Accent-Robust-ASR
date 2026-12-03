#!/bin/bash
# Train and evaluate a single accent.
#
# Usage: bash scripts/run_single_accent.sh <accent> <config> [extra_args...]
# Example: bash scripts/run_single_accent.sh scottish config/vctk_config.yaml

set -euo pipefail

ACCENT=$1
CONFIG=$2
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

echo "=============================="
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training: accent=${ACCENT}, config=${CONFIG}"
echo "=============================="

START_TIME=$(date +%s)

python train.py \
    --config "$CONFIG" \
    --accent "$ACCENT" \
    "$@"

TRAIN_EXIT=$?
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training finished (${ELAPSED}s, exit=${TRAIN_EXIT})"

if [ $TRAIN_EXIT -ne 0 ]; then
    echo "Training failed for accent=${ACCENT}, skipping evaluation."
    exit $TRAIN_EXIT
fi

OUTPUT_DIR=$(python -c "
import yaml
with open('$CONFIG') as f: cfg = yaml.safe_load(f)
name = cfg.get('experiment', {}).get('name', 'default')
base_dir = cfg.get('output', {}).get('base_dir', '../experiment_outcome/finetune')
print(f'{base_dir}/{name}/${ACCENT}')
" 2>/dev/null || echo "")

if [ -n "$OUTPUT_DIR" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Evaluating on test set..."
    python evaluate.py \
        --config "$CONFIG" \
        --accent "$ACCENT" \
        --adapter_path "$OUTPUT_DIR"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Evaluation complete."
fi
