#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-$ROOT/data/raw_nyu}"
URL="https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip"
ZIP_PATH="$ROOT/data/nyu-depth-png.zip"

mkdir -p "$(dirname "$ZIP_PATH")" "$DATA_DIR"
if [[ -f "$ZIP_PATH" ]] && unzip -tq "$ZIP_PATH" >/dev/null 2>&1; then
  echo "A valid dataset archive already exists: $ZIP_PATH"
else
  echo "Downloading NYU Depth V2 labeled PNG export..."
  # Some mirrors reject Range requests; retry a full download on resume failure.
  if ! curl -L --fail --retry 5 --continue-at - "$URL" -o "$ZIP_PATH"; then
    curl -L --fail --retry 5 "$URL" -o "$ZIP_PATH"
  fi
  if ! unzip -tq "$ZIP_PATH" >/dev/null 2>&1; then
    echo "Archive verification failed. Removing the partial archive and retrying once."
    rm -f "$ZIP_PATH"
    curl -L --fail --retry 5 "$URL" -o "$ZIP_PATH"
    unzip -tq "$ZIP_PATH" >/dev/null
  fi
fi

echo "Extracting dataset..."
unzip -oq "$ZIP_PATH" -d "$DATA_DIR"

echo "Preparing official train/test split and a validation subset..."
python "$ROOT/scripts/prepare_nyu.py" --source "$DATA_DIR"
echo "Dataset split file:"
find "$DATA_DIR" -name splits.json -print
