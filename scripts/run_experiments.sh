#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${1:-$ROOT/data/raw_nyu}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-4}"
HEIGHT="${HEIGHT:-240}"
WIDTH="${WIDTH:-320}"
WORKERS="${WORKERS:-4}"
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"

if [[ ! -f "$DATA_ROOT/splits.json" ]]; then
  SPLIT_FILE="$(find "$DATA_ROOT" -name splits.json -print -quit 2>/dev/null || true)"
  if [[ -z "$SPLIT_FILE" ]]; then
    echo "splits.json not found. First run: bash scripts/download_nyu.sh" >&2
    exit 1
  fi
  DATA_ROOT="$(dirname "$SPLIT_FILE")"
fi

cd "$ROOT"
run_one() {
  local name="$1" model="$2" loss="$3"
  echo "========== Training $name =========="
  python scripts/train.py --data "$DATA_ROOT" --out "runs/$name" \
    --model "$model" --loss "$loss" --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" --height "$HEIGHT" --width "$WIDTH" --workers "$WORKERS"
  echo "========== Testing $name =========="
  python scripts/evaluate.py --data "$DATA_ROOT" \
    --checkpoint "runs/$name/best.pt" --out "outputs/$name" \
    --batch-size "$BATCH_SIZE" --workers "$WORKERS"
}

run_one A_unet_silog unet silog
run_one B_resunet_silog resunet silog
run_one C_resunet_full resunet full

echo "All experiments finished. Metrics are in outputs/*/metrics.json"
