#!/usr/bin/env bash
# Official LeRobot eval entry point for the public SmolVLA LIBERO checkpoint.
# Usage: scripts/libero_eval.sh <task_ids e.g. [0]> <n_episodes> <out_dir>
set -euo pipefail
source "$(dirname "$0")/../.venv/bin/activate"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export LIBERO_CONFIG_PATH="$(cd "$(dirname "$0")/.." && pwd)/.libero"
TASK_IDS=${1:-"[0]"}; N=${2:-1}; OUT=${3:-results/libero/smoke}
REV=1611e7bf8e0769ca05e39c7604fdee32a96dd82d   # lerobot/smolvla_libero pinned
POLICY_DIR=$(python -c "from huggingface_hub import snapshot_download as s;print(s('lerobot/smolvla_libero',revision='$REV'))")
lerobot-eval \
  --policy.path="$POLICY_DIR" \
  --policy.device=mps \
  --env.type=libero --env.task=libero_spatial --env.task_ids="$TASK_IDS" \
  --eval.batch_size=1 --eval.n_episodes="$N" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --seed=1000 --output_dir="$OUT"
