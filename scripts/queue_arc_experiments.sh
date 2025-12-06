#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/arc-trm/TinyRecursiveModels}"
cd "${REPO_DIR}"

# List of experiments: "<preset> <run_name>"
EXPERIMENTS=(
  "trm_att_arc1         cs230_trm_att_arc1_g5"
  "direct_arc1          cs230_direct_arc1_g5"
  "trm_att_arc1_noema   cs230_trm_att_arc1_noema_g5"
  "trm_att_arc1_shallow cs230_trm_att_arc1_shallow_g5"
  # Commented out because no-halt is not wired in the codebase:
  # "trm_att_arc1_nohalt  cs230_trm_att_arc1_nohalt_g5"
  "trm_mlp_arc1         cs230_trm_mlp_arc1_g5"
  # Enable this when you want ARC-2:
  # "trm_att_arc2         cs230_trm_att_arc2_g5"
)

# Defaults for the whole schedule (can be overridden via env)
EPOCHS="${EPOCHS:-20000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-96}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2000}"
WANDB_PROJECT="${WANDB_PROJECT:-cs230-trm-arc}"

for entry in "${EXPERIMENTS[@]}"; do
  set -- ${entry}
  PRESET="$1"
  RUN_NAME="$2"

  echo "============================================================"
  echo "Starting experiment: preset=${PRESET}, run_name=${RUN_NAME}"
  echo "Time: $(date)"
  echo "============================================================"

  EPOCHS="${EPOCHS}" \
  GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE}" \
  EVAL_INTERVAL="${EVAL_INTERVAL}" \
  WANDB_PROJECT="${WANDB_PROJECT}" \
  RUN_NAME="${RUN_NAME}" \
  ./scripts/run_arc.sh --preset "${PRESET}"

  echo "------------------------------------------------------------"
  echo "Finished experiment: ${RUN_NAME} at $(date)"
  echo "------------------------------------------------------------"
done

echo "All experiments complete at $(date)."
