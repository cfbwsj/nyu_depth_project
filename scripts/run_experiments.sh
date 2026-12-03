#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_ROOT="${1:-$ROOT/data/raw_nyu/nyu-depth-png}"
MODEL_DIR="${MODEL_DIR:-$ROOT/checkpoints/dav2-indoor-large}"
RUN_DIR="${RUN_DIR:-artifacts/dav2_head}"
# Configuration selection uses validation only. Evaluate test explicitly after choosing a model.
python scripts/evaluate.py --model-dir "$MODEL_DIR" --data "$DATA_ROOT" --split val --out "${RUN_DIR}_pretrained_val"
python scripts/train.py --model-dir "$MODEL_DIR" --data "$DATA_ROOT" --out "$RUN_DIR" --epochs "${EPOCHS:-20}" --batch-size "${BATCH_SIZE:-2}"
python scripts/evaluate.py --model-dir "$MODEL_DIR" --data "$DATA_ROOT" --checkpoint "$RUN_DIR/best.pt" --split val --out "${RUN_DIR}_best_val"
