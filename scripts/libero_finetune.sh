#!/usr/bin/env bash
# Small SmolVLA fine-tune on documented lerobot/libero demos, then reload in a FRESH process and roll out.
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 LIBERO_CONFIG_PATH="$(pwd)/.libero"
REV=1611e7bf8e0769ca05e39c7604fdee32a96dd82d; DREV=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
BASE=$(python -c "from huggingface_hub import snapshot_download as s;print(s('lerobot/smolvla_libero',revision='$REV'))")
OUT=runs/libero_finetune; rm -rf $OUT
lerobot-train --policy.path="$BASE" --policy.device=mps --policy.push_to_hub=false \
  --policy.train_expert_only=true --policy.freeze_vision_encoder=true \
  --dataset.repo_id=lerobot/libero --dataset.revision=$DREV --dataset.episodes="[0,1]" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --batch_size=2 --steps=40 --save_freq=40 --log_freq=10 --eval_freq=0 --num_workers=0 --seed=1000 \
  --output_dir=$OUT --job_name=libero_ft_smoke
CK=$OUT/checkpoints/last/pretrained_model
python scripts/libero_param_diff.py "$BASE/model.safetensors" "$CK/model.safetensors" > results/libero/finetune_param_diff.json
# fresh process: reload checkpoint and drive a closed-loop rollout
lerobot-eval --policy.path="$CK" --policy.device=mps --env.type=libero --env.task=libero_spatial --env.task_ids="[0]" \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=results/libero/finetune_rollout \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
