#!/usr/bin/env bash
# ============================================================================
# OpenVLA-OFT: LIBERO Benchmark Evaluation Script with ACE Token Selection
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash eval_libero.sh [EXTRA_ARGS...]
#
# Examples:
#   # Evaluate on LIBERO-Object
#   CUDA_VISIBLE_DEVICES=0 bash eval_libero.sh
#
#   # Evaluate on LIBERO-10 with specific task
#   CUDA_VISIBLE_DEVICES=0 TASK_SUITE=libero_10 TASK_IDS="[0,1,2]" bash eval_libero.sh
# ============================================================================

set -euo pipefail

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EXTRA_ARGS=("${@}")
PYTHON_BIN="${PYTHON_BIN:-python}"

# ── Model ────────────────────────────────────────────────────────────────────
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-}"  # Path to pretrained model

# ── Environment ──────────────────────────────────────────────────────────────
TASK_SUITE="${TASK_SUITE:-libero_object}"  # libero_spatial | libero_object | libero_goal | libero_10
TASK_IDS="${TASK_IDS:-[0]}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"

# ── ACE Token Selection ──────────────────────────────────────────────────────
ACE_ENABLED="${ACE_ENABLED:-true}"
ACE_PRUNE_ENABLED="${ACE_PRUNE_ENABLED:-true}"
ACE_DYNAMIC_PRUNE_MODE="accel"
ACE_MIN_KEPT_TOKENS=64
ACE_MAX_KEPT_TOKENS=128
ACE_EVAL_INTERVAL=2

# ── Logging ──────────────────────────────────────────────────────────────────
OUTPUT_DIR="${OUTPUT_DIR:-}"

# ── Build command ────────────────────────────────────────────────────────────
ARGS=(
  "--pretrained_checkpoint=${PRETRAINED_CHECKPOINT}"
  "--task_suite_name=${TASK_SUITE}"
  "--task_ids=${TASK_IDS}"
  "--num_trials_per_task=${NUM_TRIALS_PER_TASK}"
  # ACE settings
  "--ace_enabled=${ACE_ENABLED}"
  "--ace_prune_enabled=${ACE_PRUNE_ENABLED}"
  "--ace_dynamic_prune_mode=${ACE_DYNAMIC_PRUNE_MODE}"
  "--ace_min_kept_tokens=${ACE_MIN_KEPT_TOKENS}"
  "--ace_max_kept_tokens=${ACE_MAX_KEPT_TOKENS}"
  "--ace_eval_interval=${ACE_EVAL_INTERVAL}"
  # Disable VLA cache (mutually exclusive with ACE)
  "--use_vla_cache=False"
)

if [ -n "${OUTPUT_DIR}" ]; then
  ARGS+=("--output_dir=${OUTPUT_DIR}")
fi

# ── Environment variables ────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"

CMD=("${PYTHON_BIN}" experiments/robot/libero/run_libero_eval.py "${ARGS[@]}" "${EXTRA_ARGS[@]}")

printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
