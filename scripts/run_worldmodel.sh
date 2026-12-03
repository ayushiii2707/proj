#!/usr/bin/env bash
# One-command world-model experiment (features must be cached first): train -> prediction metrics -> recovery eval -> latency.
set -uo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate; export XEMB_RES=384
RUN=${RUN:-runs/dev/D_joint_r384_d384_8k}     # the single trained Sawyer VLA used for the experiment
while pgrep -f "cache_features.py" >/dev/null; do sleep 20; done
python -W ignore scripts/worldmodel.py > logs/worldmodel_train.log 2>&1
python -W ignore scripts/worldmodel_recovery.py --run $RUN --save_frames W000,T003,T011 > logs/worldmodel_recovery.log 2>&1
python -W ignore scripts/worldmodel_recovery.py --run $RUN --bench_latency > logs/worldmodel_latency.log 2>&1
echo "worldmodel chain finished $(date +%T)" >> logs/worldmodel_chain.log
