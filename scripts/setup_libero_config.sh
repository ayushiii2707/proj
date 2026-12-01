#!/usr/bin/env bash
# Writes a project-local LIBERO config (so nothing is written to ~/.libero).
set -euo pipefail
cd "$(dirname "$0")/.."; source .venv/bin/activate
R=$(python -c "import os,libero.libero as l;print(os.path.dirname(l.__file__))" 2>/dev/null | tail -1)
mkdir -p .libero data/libero_datasets
cat > .libero/config.yaml <<CFG
benchmark_root: $R
bddl_files: $R/bddl_files
init_states: $R/init_files
datasets: $(pwd)/data/libero_datasets
assets: $R/assets
CFG
echo "wrote .libero/config.yaml"
