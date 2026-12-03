#!/usr/bin/env bash
# Priority-ordered sweep. Each stage is resumable: finished runs / evals are skipped.
#   STEPS=4000 N_LAYOUTS=50 scripts/sweep.sh [stage...]
# Stages: primary (conds 1-4 x 3 seeds, 0 demos) | controls (vision_only, matched) | budgets (5, 20)
set -uo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
export XEMB_RES=384                      # 384-px frames -> 36 visual tokens (dev-selected recipe)
STEPS=${STEPS:-8000}; ARCH="--d 384 --layers 6"; NL=${N_LAYOUTS:-50}; HO=${HO:-red,right}
STAGES=${@:-primary controls budgets}
run() { # cond seed budget
  while [ -f logs/PAUSE ]; do sleep 30; done            # other GPU jobs (LoRA ablation, world model) take priority while this flag exists
  while pgrep -f "scripts/train.py" >/dev/null; do sleep 15; done   # never overlap two GPU trainings (8 GB machine)
  local d="runs/${HO/,/-}/b$3/$1/s$2"
  [ -f "$d/train_log.json" ] || python -W ignore scripts/train.py --condition $1 --seed $2 --budget $3 --heldout $HO --steps $STEPS $ARCH >> logs/sweep_train.log 2>&1
  local tag="test_Sawyer_${d#runs/}"; tag=${tag//\//_}
  [ -f "results/rollouts/$tag.jsonl" ] || python -W ignore scripts/evaluate.py --run $d --n_layouts $NL --group 5 2>&1 | grep -v WARNING | tail -2 >> logs/sweep_eval.log
  echo "$(date +%T) done $d" >> logs/sweep_progress.log
}
for st in $STAGES; do
  case $st in
    primary)  for s in 17 29 43; do for c in sawyer_only joint_correct joint_shuffled joint_blank; do run $c $s 0; done; done ;;
    controls) for s in 17 29 43; do for c in vision_only sawyer_only_matched; do run $c $s 0; done; done ;;
    budgets)  for b in 5 20; do for s in 17 29 43; do for c in sawyer_only joint_correct; do run $c $s $b; done; done; done ;;
  esac
done
python scripts/report.py > /dev/null
