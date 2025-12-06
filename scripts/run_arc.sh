#!/usr/bin/env bash
set -euo pipefail

########################################
# Defaults / environment
########################################

REPO_DIR="${REPO_DIR:-$HOME/arc-trm/TinyRecursiveModels}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/trm_env}"

ARC1_DATA="${ARC1_DATA:-${REPO_DIR}/data/arc1concept-aug-1000}"
ARC2_DATA="${ARC2_DATA:-${REPO_DIR}/data/arc2concept-aug-1000}"

GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-96}"
EPOCHS="${EPOCHS:-20000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2000}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-200}"

LR="${LR:-1e-4}"
PUZZLE_EMB_LR="${PUZZLE_EMB_LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
PUZZLE_EMB_WEIGHT_DECAY="${PUZZLE_EMB_WEIGHT_DECAY:-0.1}"

# W&B project is taken from the repo config; this env is optional
WANDB_PROJECT="${WANDB_PROJECT:-cs230-trm-arc}"

# High-level knobs
DATASET="arc1"          # arc1 | arc2
ARCH="trm_att"          # trm_att | trm_mlp | direct

# Recursion schedule (only used for TRM)
H_CYCLES=3              # T
L_CYCLES=4              # n
L_LAYERS=2

PRESET=""
RUN_NAME="${RUN_NAME:-cs230_run}"

########################################
# Help
########################################

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

High-level presets (set all knobs at once):

  --preset trm_att_arc1           TRM-ATT, ARC-1, deep recursion, EMA on
  --preset direct_arc1            Direct Transformer baseline on ARC-1
  --preset trm_att_arc1_noema     TRM-ATT, ARC-1, deep recursion, NO EMA
  --preset trm_att_arc1_shallow   TRM-ATT, ARC-1, shallow recursion
  --preset trm_mlp_arc1           Mixer-style TRM (mlp_t=True) on ARC-1
  --preset trm_att_arc2           TRM-ATT, ARC-2, deep recursion, EMA on

Low-level overrides:

  --dataset arc1|arc2             Choose dataset (default: arc1)
  --arch trm_att|trm_mlp|direct   Choose model family (default: trm_att)
  --H-cycles INT                  H_cycles (T) for TRM (default: 3)
  --L-cycles INT                  L_cycles (n) for TRM (default: 4)
  --L-layers INT                  L_layers for TRM (default: 2)

Training hyperparams (override defaults):

  --epochs INT                    Total epochs (default: ${EPOCHS})
  --eval-interval INT             Eval interval (default: ${EVAL_INTERVAL})
  --batch-size INT                Global batch size (default: ${GLOBAL_BATCH_SIZE})
  --run-name STR                  W&B / checkpoint run name

Examples:

  ./scripts/run_arc.sh --preset trm_att_arc1 --run-name cs230_trm_att_arc1_g5

  EPOCHS=5000 GLOBAL_BATCH_SIZE=32 \\
    ./scripts/run_arc.sh --preset direct_arc1 --run-name cs230_direct_arc1_g5
EOF
}

########################################
# Parse CLI args
########################################

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"; shift 2;;
    --dataset)
      DATASET="$2"; shift 2;;
    --arch)
      ARCH="$2"; shift 2;;
    --H-cycles)
      H_CYCLES="$2"; shift 2;;
    --L-cycles)
      L_CYCLES="$2"; shift 2;;
    --L-layers)
      L_LAYERS="$2"; shift 2;;
    --epochs)
      EPOCHS="$2"; shift 2;;
    --eval-interval)
      EVAL_INTERVAL="$2"; shift 2;;
    --batch-size)
      GLOBAL_BATCH_SIZE="$2"; shift 2;;
    --run-name)
      RUN_NAME="$2"; shift 2;;
    --help|-h)
      usage; exit 0;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1;;
  esac
done

########################################
# Apply presets (then allow overrides)
########################################

case "${PRESET}" in
  trm_att_arc1)
    DATASET="arc1"
    ARCH="trm_att"
    H_CYCLES=3
    L_CYCLES=4
    L_LAYERS=2
    ;;
  direct_arc1)
    DATASET="arc1"
    ARCH="direct"
    ;;
  trm_att_arc1_noema)
    DATASET="arc1"
    ARCH="trm_att"
    H_CYCLES=3
    L_CYCLES=4
    L_LAYERS=2
    # EMA will be disabled later by setting ema=False
    ;;
  trm_att_arc1_shallow)
    DATASET="arc1"
    ARCH="trm_att"
    H_CYCLES=2
    L_CYCLES=2
    L_LAYERS=2
    ;;
  trm_mlp_arc1)
    DATASET="arc1"
    ARCH="trm_mlp"
    H_CYCLES=3
    L_CYCLES=4
    L_LAYERS=2
    ;;
  trm_att_arc2)
    DATASET="arc2"
    ARCH="trm_att"
    H_CYCLES=3
    L_CYCLES=4
    L_LAYERS=2
    ;;
  "" )
    ;;
  *)
    echo "Unknown preset: ${PRESET}" >&2
    usage
    exit 1;;
esac

########################################
# Resolve dataset path
########################################

case "${DATASET}" in
  arc1)
    DATA_PATH="${ARC1_DATA}"
    ;;
  arc2)
    DATA_PATH="${ARC2_DATA}"
    ;;
  *)
    echo "Unknown dataset: ${DATASET} (expected arc1|arc2)" >&2
    exit 1;;
esac

########################################
# Derive arch + flags
########################################

ARCH_HYDRA=""
EXTRA_ARCH_FLAGS=""
EMA_FLAG="True"

if [[ "${ARCH}" == "direct" ]]; then
  ARCH_HYDRA="transformers_baseline"
  # Direct baseline: no recursion flags
  EMA_FLAG="False"
elif [[ "${ARCH}" == "trm_att" || "${ARCH}" == "trm_mlp" ]]; then
  ARCH_HYDRA="trm"
  EXTRA_ARCH_FLAGS+=" arch.L_layers=${L_LAYERS}"
  EXTRA_ARCH_FLAGS+=" arch.H_cycles=${H_CYCLES}"
  EXTRA_ARCH_FLAGS+=" arch.L_cycles=${L_CYCLES}"

  if [[ "${ARCH}" == "trm_mlp" ]]; then
    EXTRA_ARCH_FLAGS+=" arch.mlp_t=True"
  else
    EXTRA_ARCH_FLAGS+=" arch.mlp_t=False"
  fi

  # If preset name contains "noema", turn EMA off
  if [[ "${PRESET}" == *"noema"* ]]; then
    EMA_FLAG="False"
  else
    EMA_FLAG="True"
  fi
else
  echo "Unknown ARCH: ${ARCH}" >&2
  exit 1
fi

# If user didn't override RUN_NAME, make it informative
if [[ "${RUN_NAME}" == "cs230_run" ]]; then
  RUN_NAME="${ARCH}_${DATASET}"
fi

########################################
# Activate env and run
########################################

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
cd "${REPO_DIR}"

export OMP_NUM_THREADS=8
export WANDB_PROJECT

DATA_FLAG="data_paths=[${DATA_PATH}]"

# shellcheck disable=SC2086
python pretrain.py \
  arch="${ARCH_HYDRA}" \
  "${DATA_FLAG}" \
  epochs="${EPOCHS}" \
  eval_interval="${EVAL_INTERVAL}" \
  eval_max_batches="${EVAL_MAX_BATCHES}" \
  lr="${LR}" \
  puzzle_emb_lr="${PUZZLE_EMB_LR}" \
  weight_decay="${WEIGHT_DECAY}" \
  puzzle_emb_weight_decay="${PUZZLE_EMB_WEIGHT_DECAY}" \
  global_batch_size="${GLOBAL_BATCH_SIZE}" \
  ${EXTRA_ARCH_FLAGS} \
  +run_name="${RUN_NAME}" \
  ema="${EMA_FLAG}"
