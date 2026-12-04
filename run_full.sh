#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
MAX_PARALLEL="${MAX_PARALLEL:-5}"
LOG_DIR="outputs/logs"
mkdir -p "$LOG_DIR"

echo "=== FULL START $(date) (MAX_PARALLEL=$MAX_PARALLEL) ===" | tee -a "$LOG_DIR/master.log"

# Pre-download CIFAR-10 once so parallel workers never race on download/extraction
$PYTHON -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', train=True, download=True); CIFAR10('./data', train=False, download=True); print('CIFAR-10 ready')" | tee -a "$LOG_DIR/master.log"

# Build all 15 independent jobs (3 seeds x 5 methods)
JOBS=()
for SEED in 42 123 2026; do
  JOBS+=("sup_250_s${SEED}|configs/supervised_cifar10.yaml|outputs/full_s${SEED}/sup_250_s${SEED}|seed=${SEED}")
  JOBS+=("fm_t095_250_s${SEED}|configs/fixmatch_cifar10.yaml|outputs/full_s${SEED}/fm_t095_250_s${SEED}|seed=${SEED} fixmatch.threshold=0.95")
  JOBS+=("fm_t090_250_s${SEED}|configs/fixmatch_cifar10.yaml|outputs/full_s${SEED}/fm_t090_250_s${SEED}|seed=${SEED} fixmatch.threshold=0.90")
  JOBS+=("fm_t085_250_s${SEED}|configs/fixmatch_cifar10.yaml|outputs/full_s${SEED}/fm_t085_250_s${SEED}|seed=${SEED} fixmatch.threshold=0.85")
  JOBS+=("fm_t080_250_s${SEED}|configs/fixmatch_cifar10.yaml|outputs/full_s${SEED}/fm_t080_250_s${SEED}|seed=${SEED} fixmatch.threshold=0.80")
done

run_job() {
  local spec="$1"
  IFS='|' read -r name cfg outdir overrides <<< "$spec"
  if [ -f "$outdir/done.json" ] && [ -f "$outdir/metrics.csv" ]; then
    echo "=== SKIP $name (already done) ===" >> "$LOG_DIR/master.log"
    return 0
  fi
  echo "=== START $name $(date) ===" >> "$LOG_DIR/master.log"
  # shellcheck disable=SC2086
  $PYTHON scripts/train.py --config "$cfg" --outdir "$outdir" $overrides > "$LOG_DIR/${name}.log" 2>&1
  echo "=== DONE $name $(date) ===" >> "$LOG_DIR/master.log"
}

export PYTHON LOG_DIR
export -f run_job

printf "%s\n" "${JOBS[@]}" | xargs -P "$MAX_PARALLEL" -I {} bash -c 'run_job "$@"' _ {}

echo "=== FULL ALL DONE $(date) ===" | tee -a "$LOG_DIR/master.log"
