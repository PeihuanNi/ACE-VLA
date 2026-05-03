#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
OUT_DIR="${2:-./experiments/nsys}"
shift $(( $# > 0 ? 1 : 0 )) || true
shift $(( $# > 0 ? 1 : 0 )) || true

mkdir -p "${OUT_DIR}"
TS="$(date +%Y_%m_%d-%H_%M_%S)"
OUT_PREFIX="${OUT_DIR}/libero_infer_${TS}"

export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"

# Example extra args (ACE-only profiling):
#   --task_suite_name libero_object --task_ids "[0]" --num_trials_per_task 1
#   --use_vla_cache False --ace_enabled True --ace_prune_enabled True
#   --ace_eval_interval 3 --ace_dynamic_prune_mode accel
#   --cuda_profile_nvtx True --cuda_profile_stage_timing True
nsys profile \
  --trace=cuda,nvtx,osrt,cublas,cudnn \
  --cuda-memory-usage=true \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="${OUT_PREFIX}" \
  python experiments/robot/libero/run_libero_eval.py "$@"

echo "nsys report generated: ${OUT_PREFIX}.nsys-rep"
echo "sqlite export: ${OUT_PREFIX}.sqlite"
