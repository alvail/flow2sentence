#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif [[ -x "$HOME/miniconda3/envs/idps/python.exe" ]]; then
  PYTHON_BIN="$HOME/miniconda3/envs/idps/python.exe"
else
  echo "ERROR: python not found. Activate idps or install Python." >&2
  exit 1
fi

if command -v pdflatex >/dev/null 2>&1; then
  PDFLATEX="pdflatex"
elif [[ -x "$HOME/AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe" ]]; then
  PDFLATEX="$HOME/AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
else
  echo "ERROR: pdflatex not found. Install MiKTeX first." >&2
  exit 1
fi

PROFILE="${EXPERIMENT_PROFILE:-fast}"
EXPERIMENTS_ROOT="../../data/models/experiments/$PROFILE"

echo "[INFO] Using: $PDFLATEX"
echo "[INFO] Rebuilding summary + subclass metrics from run artifacts ($EXPERIMENTS_ROOT)..."
"$PYTHON_BIN" ../../scripts/backfill_subclass_metrics.py --experiments-root "$EXPERIMENTS_ROOT"
"$PYTHON_BIN" ../../scripts/materialize_summary_from_artifacts.py --experiments-root "$EXPERIMENTS_ROOT"
echo "[INFO] Generating report assets..."
"$PYTHON_BIN" ../../scripts/generate_report_assets.py --experiments-root "$EXPERIMENTS_ROOT"
# three passes: references, longtable column widths, outline
for _pass in 1 2 3; do "$PDFLATEX" -interaction=nonstopmode -halt-on-error report.tex; done

echo "[INFO] PDF generated: $SCRIPT_DIR/report.pdf"
