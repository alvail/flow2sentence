#!/usr/bin/env bash
set -euo pipefail

# Staged experiment pipeline (Git Bash / MSYS2).
#
#   1 validate packets      2 preprocess days      3 migrate run layout / archive outdated protocol
#   4 A screening           GPU: imbalance handling of the LSTM on structured tokens (none / sampler / weighted loss /
#                           both) -> select the deep-model imbalance handling by VALIDATION macro-F1;
#                           all transcription variants for LogReg, LightGBM, LSTM (byte tokens)
#     -> select one variant per model by VALIDATION macro-F1 (scripts/select_configs.py)
#   5 B main comparison     every model x input (transcription, structured tokens, time series) with the selected
#                           variant (deep: selected imbalance handling)
#   6 C ablations           LSTM on structured tokens: token schemes (+ truncation in full)
#   7 D seeds               extra seeds (fast: 2 key configurations, full: all primary configurations)
#   8 E protocol checks     full only: time-ordered split, 25% training data, uncapped training, open-set, hierarchical
#   9 summary + subclass metrics, report assets (incl. TP/FP/FN analysis), PDF
#   Explainability (SHAP + second method + counterfactuals) runs for the stage-B primary runs only.
#
# Stages A-E run in two concurrent lanes: a CPU lane (LogReg/LightGBM) and a GPU lane (LSTM/Transformer). They only
# synchronise for the variant selection after stage A. Set PARALLEL_LANES=0 to run everything sequentially.
#
# Usage:
#   bash scripts/run_full_pipeline.sh                      # fast profile
#   EXPERIMENT_PROFILE=full bash scripts/run_full_pipeline.sh
#
# Every run directory is resumable: completed runs are skipped, runs that only lack SHAP/XAI get explanations
# from the saved model, partial runs are retrained.
#
# Optional env vars:
#   ENV_NAME=idps  CONDA_EXE=$HOME/miniconda3/Scripts/conda.exe (set automatically by an activated conda shell)
#   EXPERIMENT_PROFILE=fast|full   COPY_FAST_TO_FULL=1
#   TRAIN_CAP=250000      max training flows per class (0 = no cap; validation/test are never capped)
#   EPOCHS=25 PATIENCE=5  deep-model training budget (early stopping on validation macro-F1)
#   EXTRA_SEEDS=10,11     additional seeds of stage D
#   PARALLEL_LANES=1      run the CPU and GPU lanes concurrently
#   TABULAR_JOBS / DEEP_JOBS  CPU cores per lane (default: half of the cores each; deep data loaders use NUM_WORKERS on top)
#   WORKERS=5 GPU_ID=0 NUM_WORKERS=6 PREFETCH_FACTOR=4
#   RUN_EXPLAINABILITY=1 SEED=9 DETERMINISTIC=1 SKIP_EXISTING=1 REBUILD_PDF=1 CIC_LABEL_TIME_OFFSET_HOURS=3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

ENV_NAME="${ENV_NAME:-idps}"
CONDA_EXE="${CONDA_EXE:-$HOME/miniconda3/Scripts/conda.exe}"
WORKERS="${WORKERS:-5}"
GPU_ID="${GPU_ID:-0}"
NUM_WORKERS="${NUM_WORKERS:-6}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
EPOCHS="${EPOCHS:-25}"
PATIENCE="${PATIENCE:-5}"
TRAIN_CAP="${TRAIN_CAP:-250000}"
EXTRA_SEEDS="${EXTRA_SEEDS:-10,11}"
CIC_LABEL_TIME_OFFSET_HOURS="${CIC_LABEL_TIME_OFFSET_HOURS:-3}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
REBUILD_PDF="${REBUILD_PDF:-1}"
SEED="${SEED:-9}"
DETERMINISTIC="${DETERMINISTIC:-1}"
RUN_EXPLAINABILITY="${RUN_EXPLAINABILITY:-1}"
EXPERIMENT_PROFILE="${EXPERIMENT_PROFILE:-fast}"  # fast|full
PARALLEL_LANES="${PARALLEL_LANES:-1}"
TOTAL_CPUS="${NUMBER_OF_PROCESSORS:-$(nproc 2>/dev/null || echo 8)}"
HALF_CPUS=$(( TOTAL_CPUS / 2 > 1 ? TOTAL_CPUS / 2 : 1 ))
TABULAR_JOBS="${TABULAR_JOBS:-$HALF_CPUS}"
DEEP_JOBS="${DEEP_JOBS:-$HALF_CPUS}"
COPY_FAST_TO_FULL="${COPY_FAST_TO_FULL:-1}"
EXPERIMENTS_ROOT="$ROOT_DIR/data/models/experiments/$EXPERIMENT_PROFILE"
FAST_EXPERIMENTS_ROOT="$ROOT_DIR/data/models/experiments/fast"

if [[ "$EXPERIMENT_PROFILE" != "fast" && "$EXPERIMENT_PROFILE" != "full" ]]; then
  echo "ERROR: unsupported EXPERIMENT_PROFILE=$EXPERIMENT_PROFILE (expected fast or full)" >&2
  exit 1
fi
if [[ ! -x "$CONDA_EXE" ]]; then
  echo "ERROR: conda executable not found or not executable: $CONDA_EXE" >&2
  exit 1
fi

LOG_DIR="$ROOT_DIR/data/models/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
PIPELINE_LOG="$LOG_DIR/full-pipeline-$STAMP.log"
if [[ "$DETERMINISTIC" == "1" ]]; then
  export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
fi

run_py() {
  "$CONDA_EXE" run -n "$ENV_NAME" --no-capture-output python -u "$@"
}

log() {
  echo "[$(date +%H:%M:%S)] $*" | tee -a "$PIPELINE_LOG"
}

run_and_log() {
  local name="$1"; shift
  local run_log="$LOG_DIR/${STAMP}-${name}.log"
  log "START: $name"
  set +e
  run_py "$@" 2>&1 | tee -a "$PIPELINE_LOG" | tee -a "$run_log"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ $rc -ne 0 ]]; then
    log "FAIL:  $name (exit=$rc, log: $run_log)"
    return $rc
  fi
  log "DONE:  $name"
}

SUITE="$ROOT_DIR/scripts/run_model_suite.py"

BASE_ARGS=(
  --data-scopes union
  --train-sample-mode random
  --output-root "$EXPERIMENTS_ROOT"
  --train-cap-per-class "$TRAIN_CAP"
  --summary-from-existing
)
if [[ "$SKIP_EXISTING" == "1" ]]; then BASE_ARGS+=(--skip-existing); fi
if [[ "$DETERMINISTIC" == "1" ]]; then BASE_ARGS+=(--deterministic); else BASE_ARGS+=(--no-deterministic); fi
# Explanations (SHAP, permutation/occlusion importance, counterfactuals) are computed for the stage-B primary runs only;
# the report explains exactly those. Stage-A runs that become primaries get their explanations from the saved model.
XAI_ARGS=()
if [[ "$RUN_EXPLAINABILITY" == "1" ]]; then XAI_ARGS=(--run-explainability --run-shap); fi

# Deep models. Their imbalance handling is selected on validation in stage A (SEL_IMBALANCE_FLAGS); the baselines
# always use class_weight="balanced".
DEEP_ARGS=(
  --epochs "$EPOCHS"
  --patience "$PATIENCE"
  --gpu-id "$GPU_ID"
  --amp
  --num-workers "$NUM_WORKERS"
  --prefetch-factor "$PREFETCH_FACTOR"
)
REF=(--split-methods random --train-fractions 1.0)

deep_imb() {  # selected imbalance flags of the deep models (word-split on purpose)
  local flags=()
  read -r -a flags <<< "${SEL_IMBALANCE_FLAGS:-}"
  printf '%s\n' "${flags[@]}"
}

suite() {  # suite <log-name> <seed> <args...>
  local name="$1" seed="$2"; shift 2
  run_and_log "$name" "$SUITE" "${BASE_ARGS[@]}" --seed "$seed" "$@"
}

# Primary configurations (one per model x input, selected transcription variant) with extra arguments.
primaries_tabular() {  # primaries_tabular <tag> <seed> <extra args...>
  local tag="$1" seed="$2"; shift 2
  suite "${tag}_logreg_sentence" "$seed" --models logreg --inputs sentence --sentence-variants "$SEL_LOGREG" "$@"
  suite "${tag}_lightgbm_sentence" "$seed" --models lightgbm --inputs sentence --sentence-variants "$SEL_LIGHTGBM" "$@"
  suite "${tag}_tabular_structured_timeseries" "$seed" --models logreg,lightgbm --inputs structured,timeseries "$@"
}

primaries_deep() {  # primaries_deep <tag> <seed> <extra args...>
  local tag="$1" seed="$2"; shift 2
  suite "${tag}_lstm_sentence" "$seed" --models lstm --inputs sentence --sentence-variants "$SEL_LSTM" "${DEEP_ARGS[@]}" $(deep_imb) "$@"
  suite "${tag}_transformer_sentence" "$seed" --models transformer --inputs sentence --sentence-variants "$SEL_TRANSFORMER" "${DEEP_ARGS[@]}" $(deep_imb) "$@"
  suite "${tag}_deep_structured_timeseries" "$seed" --models lstm,transformer --inputs structured,timeseries "${DEEP_ARGS[@]}" $(deep_imb) "$@"
}

# Run a CPU-lane function and a GPU-lane function, concurrently if PARALLEL_LANES=1.
run_lanes() {  # run_lanes <cpu-lane-function> <gpu-lane-function>
  local cpu_lane="$1" gpu_lane="$2" rc=0
  if [[ "$PARALLEL_LANES" == "1" ]]; then
    log "Lanes in parallel: $cpu_lane (CPU, $TABULAR_JOBS cores) | $gpu_lane (GPU, $DEEP_JOBS cores + $NUM_WORKERS loader workers)"
    ( export IDS_N_JOBS="$TABULAR_JOBS"; "$cpu_lane" ) &
    local pid_cpu=$!
    ( export IDS_N_JOBS="$DEEP_JOBS"; "$gpu_lane" ) &
    local pid_gpu=$!
    wait "$pid_cpu" || rc=1
    wait "$pid_gpu" || rc=1
    if [[ $rc -ne 0 ]]; then
      log "FAIL: at least one lane failed ($cpu_lane / $gpu_lane); see the stage logs"
    fi
    return $rc
  fi
  "$cpu_lane"
  "$gpu_lane"
}

# ---- stage A
lane_A_cpu() {
  suite "A_tabular_sentence" "$SEED" --models logreg,lightgbm --inputs sentence --sentence-variants all "${REF[@]}"
}
lane_A_gpu() {
  # Imbalance ablation (independent of the transcription variant), then the selection used by all later deep runs.
  suite "A_imbalance" "$SEED" --models lstm --inputs structured --run-imbalance-ablation "${DEEP_ARGS[@]}" --class-weighted-loss "${REF[@]}"
  run_and_log "materialize_summary_imbalance" "$ROOT_DIR/scripts/materialize_summary_from_artifacts.py" --experiments-root "$EXPERIMENTS_ROOT"
  run_and_log "select_imbalance" "$ROOT_DIR/scripts/select_configs.py" --stage imbalance --experiments-root "$EXPERIMENTS_ROOT" --train-cap-per-class "$TRAIN_CAP"
  # shellcheck disable=SC1090
  source "$EXPERIMENTS_ROOT/selected_imbalance.env"
  log "Selected deep imbalance handling: $SEL_IMBALANCE [${SEL_IMBALANCE_FLAGS:-no flags}]"
  suite "A_lstm_sentence" "$SEED" --models lstm --inputs sentence --sentence-variants all "${DEEP_ARGS[@]}" $(deep_imb) "${REF[@]}"
}

# ---- stages B-E (after variant selection)
lane_main_cpu() {
  log "CPU lane: B main comparison"
  primaries_tabular "B" "$SEED" "${REF[@]}" "${XAI_ARGS[@]}"
  log "CPU lane: D seeds"
  local s
  for s in "${SEEDS[@]}"; do
    if [[ "$EXPERIMENT_PROFILE" == "full" ]]; then
      primaries_tabular "D_seed${s}" "$s" "${REF[@]}"
    else
      suite "D_seed${s}_lightgbm_sentence" "$s" --models lightgbm --inputs sentence --sentence-variants "$SEL_LIGHTGBM" "${REF[@]}"
    fi
  done
  if [[ "$EXPERIMENT_PROFILE" == "full" ]]; then
    log "CPU lane: E protocol checks"
    primaries_tabular "E_time_split" "$SEED" --split-methods time --train-fractions 1.0
    primaries_tabular "E_fraction25" "$SEED" --split-methods random --train-fractions 0.25
    run_and_log "E_uncapped_lightgbm_sentence" "$SUITE" "${BASE_ARGS[@]}" --seed "$SEED" --train-cap-per-class 0 \
      --models lightgbm --inputs sentence --sentence-variants "$SEL_LIGHTGBM" "${REF[@]}"
    suite "E_open_set" "$SEED" --models lightgbm --inputs sentence,timeseries --sentence-variants "$SEL_LIGHTGBM" --open-set-holdout-label "Web Attack" "${REF[@]}"
    suite "E_hierarchical" "$SEED" --models lightgbm --inputs sentence,timeseries --sentence-variants "$SEL_LIGHTGBM" --run-hierarchical-ablation "${REF[@]}"
  fi
}

lane_main_gpu() {
  log "GPU lane: B main comparison"
  primaries_deep "B" "$SEED" "${REF[@]}" "${XAI_ARGS[@]}"
  log "GPU lane: C ablations (LSTM on structured tokens, selected imbalance handling)"
  suite "C_token_schemes" "$SEED" --models lstm --inputs structured --run-structured-token-ablation "${DEEP_ARGS[@]}" $(deep_imb) "${REF[@]}"
  if [[ "$EXPERIMENT_PROFILE" == "full" ]]; then
    suite "C_truncation" "$SEED" --models lstm --inputs structured --run-truncation-ablation "${DEEP_ARGS[@]}" $(deep_imb) "${REF[@]}"
  fi
  log "GPU lane: D seeds"
  local s
  for s in "${SEEDS[@]}"; do
    if [[ "$EXPERIMENT_PROFILE" == "full" ]]; then
      primaries_deep "D_seed${s}" "$s" "${REF[@]}"
    else
      suite "D_seed${s}_lstm_structured" "$s" --models lstm --inputs structured "${DEEP_ARGS[@]}" $(deep_imb) "${REF[@]}"
    fi
  done
  if [[ "$EXPERIMENT_PROFILE" == "full" ]]; then
    log "GPU lane: E protocol checks"
    primaries_deep "E_time_split" "$SEED" --split-methods time --train-fractions 1.0
    primaries_deep "E_fraction25" "$SEED" --split-methods random --train-fractions 0.25
    run_and_log "E_uncapped_lstm_structured" "$SUITE" "${BASE_ARGS[@]}" --seed "$SEED" --train-cap-per-class 0 \
      --models lstm --inputs structured "${DEEP_ARGS[@]}" $(deep_imb) "${REF[@]}"
  fi
}

IFS=',' read -r -a SEEDS <<< "$EXTRA_SEEDS"

log "Pipeline log: $PIPELINE_LOG"
log "Profile: $EXPERIMENT_PROFILE | train cap per class: $TRAIN_CAP | epochs: $EPOCHS (patience $PATIENCE) | seeds: $SEED + $EXTRA_SEEDS | explainability: $RUN_EXPLAINABILITY"
log "Experiments root: $EXPERIMENTS_ROOT"

log "Step 1/9: Validate packet parquet inputs"
run_and_log "validate_packets_parquet" "$ROOT_DIR/scripts/validate_packets_parquet.py"

log "Step 2/9: Preprocess all days"
(
  export WORKERS ENV_NAME CONDA_EXE VALIDATE_FIRST=0 CIC_LABEL_TIME_OFFSET_HOURS SKIP_EXISTING
  bash "$ROOT_DIR/scripts/run_preprocess_parallel.sh"
) 2>&1 | tee -a "$PIPELINE_LOG"

log "Step 3/9: Migrate run layout and archive runs of older protocols"
run_and_log "migrate_layout" "$ROOT_DIR/scripts/migrate_experiment_layout.py" --experiments-root "$EXPERIMENTS_ROOT"
if [[ "$EXPERIMENT_PROFILE" == "full" && "$COPY_FAST_TO_FULL" == "1" ]]; then
  run_and_log "migrate_layout_fast" "$ROOT_DIR/scripts/migrate_experiment_layout.py" --experiments-root "$FAST_EXPERIMENTS_ROOT"
  run_and_log "sync_fast_to_full" "$ROOT_DIR/scripts/sync_experiment_runs.py" --source-root "$FAST_EXPERIMENTS_ROOT" --dest-root "$EXPERIMENTS_ROOT"
fi

log "Step 4/9: A - screening (deep imbalance handling, transcription variants)"
run_lanes lane_A_cpu lane_A_gpu
run_and_log "materialize_summary_A" "$ROOT_DIR/scripts/materialize_summary_from_artifacts.py" --experiments-root "$EXPERIMENTS_ROOT"
run_and_log "select_variants" "$ROOT_DIR/scripts/select_configs.py" --experiments-root "$EXPERIMENTS_ROOT" --train-cap-per-class "$TRAIN_CAP"
# shellcheck disable=SC1090
source "$EXPERIMENTS_ROOT/selected_variants.env"
# shellcheck disable=SC1090
source "$EXPERIMENTS_ROOT/selected_imbalance.env"
log "Selected variants: logreg=[$SEL_LOGREG] lightgbm=[$SEL_LIGHTGBM] lstm/transformer=[$SEL_LSTM]; deep imbalance: $SEL_IMBALANCE"

log "Steps 5-8/9: B main comparison, C ablations, D seeds$([[ "$EXPERIMENT_PROFILE" == "full" ]] && echo ", E protocol checks")"
run_lanes lane_main_cpu lane_main_gpu

log "Step 9/9: Summary, subclass metrics, report assets, PDF"
run_and_log "backfill_subclass_metrics" "$ROOT_DIR/scripts/backfill_subclass_metrics.py" --experiments-root "$EXPERIMENTS_ROOT"
run_and_log "materialize_summary" "$ROOT_DIR/scripts/materialize_summary_from_artifacts.py" --experiments-root "$EXPERIMENTS_ROOT"
run_and_log "generate_report_assets" "$ROOT_DIR/scripts/generate_report_assets.py" --experiments-root "$EXPERIMENTS_ROOT"
if [[ "$REBUILD_PDF" == "1" ]]; then
  (
    cd "$ROOT_DIR/docs/report"
    # three passes: references, longtable column widths, outline
    for _pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error report.tex; done
  ) 2>&1 | tee -a "$PIPELINE_LOG"
fi

log "PIPELINE COMPLETED ($EXPERIMENT_PROFILE)"
log "Log file: $PIPELINE_LOG"
