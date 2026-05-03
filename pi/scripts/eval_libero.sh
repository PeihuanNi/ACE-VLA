#!/usr/bin/env bash
# ============================================================================
# ACE-VLA: LIBERO Benchmark Evaluation Script
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero.sh [EXTRA_ARGS...]
#
# Examples:
#   # Evaluate PI0.5 baseline (no token selection)
#   CUDA_VISIBLE_DEVICES=0 TOKEN_SELECTION_ENABLED=false bash scripts/eval_libero.sh
#
#   # Evaluate PI0.5 with ACE token selection
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_libero.sh
#
#   # Evaluate PI0 with ACE
#   CUDA_VISIBLE_DEVICES=0 POLICY_TYPE=pi0 bash scripts/eval_libero.sh
# ============================================================================

set -euo pipefail

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EXTRA_ARGS=("${@}")
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHON_EVAL_MODULE="lerobot.scripts.lerobot_eval"

# ── Policy ──────────────────────────────────────────────────────────────────
POLICY_PATH="${POLICY_PATH:-}"          # Path to pretrained model directory
POLICY_TYPE="${POLICY_TYPE:-pi05}"      # pi0 | pi05 (used when POLICY_PATH is empty)
N_ACTION_STEPS=10

# ── Environment ─────────────────────────────────────────────────────────────
ENV_TYPE="libero"
ENV_TASK="${ENV_TASK:-libero_10}"       # libero_spatial | libero_object | libero_goal | libero_10
ENV_TASK_ID="${ENV_TASK_ID:-[0]}"       # e.g. "[0,1,2,3,4,5,6,7,8,9]"
EVAL_BATCH_SIZE=1
EVAL_N_EPISODES="${EVAL_N_EPISODES:-10}"
MAX_EPISODES_RENDERED=10

# ── Inference ───────────────────────────────────────────────────────────────
USE_DIFFUSION=true
NUM_INFERENCE_STEPS=10

# ── Token Selection Enable (ACE) ───────────────────────────────────────────────────
TOKEN_SELECTION_ENABLED="${TOKEN_SELECTION_ENABLED:-true}"
TOKEN_PRUNE_ENABLED="${TOKEN_PRUNE_ENABLED:-true}"

# Scoring (ace)
ACE_DENOISE_STEP=5
ACE_ACTION_START=5
ACE_ACTION_END=9

# Pruning (accel dynamic pruning)
MIN_KEPT_TOKENS=64
MAX_KEPT_TOKENS=96
DISCARD_PREV_KEPT_RATIO=0.5
REGION_PATCH_SIZE=1
REGION_EVAL_INTERVAL=3

# ── Logging ─────────────────────────────────────────────────────────────────
SEED=7
OUTPUT_DIR="${OUTPUT_DIR:-}"

# ── Attention implementation ────────────────────────────────────────────────
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-}"
if [ -z "${ATTN_IMPLEMENTATION}" ]; then
  if [ "${TOKEN_SELECTION_ENABLED}" = "true" ]; then
    ATTN_IMPLEMENTATION="sdpa"
  else
    ATTN_IMPLEMENTATION="eager"
  fi
fi

# ── Auto-generate output dir ────────────────────────────────────────────────
if [ -z "${OUTPUT_DIR}" ]; then
  OUTPUT_DIR="./outputs/eval/${ENV_TASK}_ace"
fi

# ── Build command ───────────────────────────────────────────────────────────
ARGS=(
  "--policy.n_action_steps=${N_ACTION_STEPS}"
  "--policy.attn_implementation=${ATTN_IMPLEMENTATION}"
  "--policy.use_diffusion=${USE_DIFFUSION}"
  "--policy.num_inference_steps=${NUM_INFERENCE_STEPS}"
  "--policy.token_selection_enabled=${TOKEN_SELECTION_ENABLED}"
  # Scoring (fixed: ace)
  "--policy.ace_denoise_step=${ACE_DENOISE_STEP}"
  "--policy.ace_action_start=${ACE_ACTION_START}"
  "--policy.ace_action_end=${ACE_ACTION_END}"
  # Pruning (fixed: accel dynamic pruning)
  "--policy.min_kept_tokens=${MIN_KEPT_TOKENS}"
  "--policy.max_kept_tokens=${MAX_KEPT_TOKENS}"
  "--policy.discard_prev_kept_ratio=${DISCARD_PREV_KEPT_RATIO}"
  "--policy.region_patch_size=${REGION_PATCH_SIZE}"
  "--policy.token_prune_enabled=${TOKEN_PRUNE_ENABLED}"
  "--policy.region_eval_interval=${REGION_EVAL_INTERVAL}"
  # Env / Eval
  "--env.type=${ENV_TYPE}"
  "--env.task=${ENV_TASK}"
  "--env.task_ids=${ENV_TASK_ID}"
  "--eval.batch_size=${EVAL_BATCH_SIZE}"
  "--eval.n_episodes=${EVAL_N_EPISODES}"
  "--eval.max_episodes_rendered=${MAX_EPISODES_RENDERED}"
  "--policy.compile_model=false"
)

if [ -n "${POLICY_PATH}" ]; then
  ARGS+=("--policy.path=${POLICY_PATH}")
else
  ARGS+=("--policy.type=${POLICY_TYPE}")
fi
if [ -n "${OUTPUT_DIR}" ]; then
  ARGS+=("--output_dir=${OUTPUT_DIR}")
fi
if [ -n "${SEED}" ]; then
  ARGS+=("--seed=${SEED}")
fi

# ── Environment variables ───────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

CMD=("${PYTHON_BIN}" -m "${PYTHON_EVAL_MODULE}" "${ARGS[@]}" "${EXTRA_ARGS[@]}")

printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
