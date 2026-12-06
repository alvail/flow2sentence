#!/usr/bin/env bash
set -euo pipefail

# Parallel launcher for CIC preprocessing (Git Bash / MSYS2).
# Defaults are tuned for a 16-core machine.

WORKERS="${WORKERS:-4}"
ENV_NAME="${ENV_NAME:-idps}"
VALIDATE_FIRST="${VALIDATE_FIRST:-1}"
CONDA_EXE="${CONDA_EXE:-$HOME/miniconda3/Scripts/conda.exe}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

DAYS=(
  "Monday-WorkingHours"
  "Tuesday-WorkingHours"
  "Wednesday-WorkingHours"
  "Thursday-WorkingHours"
  "Friday-WorkingHours"
)

if [[ ! -x "$CONDA_EXE" ]]; then
  echo "ERROR: conda executable not found or not executable: $CONDA_EXE" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PREPROCESS_SCRIPT="$ROOT_DIR/scripts/preprocess_dataset.py"
VALIDATOR_SCRIPT="$ROOT_DIR/scripts/validate_packets_parquet.py"

if [[ "$VALIDATE_FIRST" == "1" ]]; then
  echo "[INFO] Validating packet parquet files before preprocessing..."
  "$CONDA_EXE" run -n "$ENV_NAME" --no-capture-output python "$VALIDATOR_SCRIPT"
fi

run_day() {
  local day="$1"
  local args=(--days "$day")
  if [[ "$SKIP_EXISTING" == "1" ]]; then
    args+=(--skip-existing)
  fi
  echo "[START] $day"
  "$CONDA_EXE" run -n "$ENV_NAME" --no-capture-output \
    python -u "$PREPROCESS_SCRIPT" "${args[@]}"
  echo "[DONE]  $day"
}

echo "[INFO] Running preprocessing with WORKERS=$WORKERS, ENV_NAME=$ENV_NAME, SKIP_EXISTING=$SKIP_EXISTING"

for day in "${DAYS[@]}"; do
  run_day "$day" &
  while [[ "$(jobs -pr | wc -l | tr -d ' ')" -ge "$WORKERS" ]]; do
    sleep 1
  done
done

wait
echo "[INFO] All preprocessing jobs finished."
