#!/usr/bin/env bash
# Frozen vs LoRA (matched joint model, correct labels, 0 held-out demos). Reduced, matched schedule; see scripts/train_lora.py.
set -uo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate; export XEMB_RES=384
STEPS=${STEPS:-1500}
for m in frozen lora; do
  [ -f runs/lora_ablation/$m/train_log.json ] || python -W ignore scripts/train_lora.py --mode $m --steps $STEPS --out runs/lora_ablation/$m > logs/lora_$m.log 2>&1
  python -W ignore scripts/train_lora.py --mode $m --verify_reload runs/lora_ablation/$m > logs/lora_${m}_reload.log 2>&1
done
for m in frozen lora; do
  python -W ignore scripts/evaluate.py --run runs/lora_ablation/$m --split dev --n_layouts 10 --group 5 > logs/lora_${m}_eval.log 2>&1
done
echo "lora chain finished $(date +%T)" >> logs/lora_chain.log
