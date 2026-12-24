#!/usr/bin/env bash
# Inference with a presentation (EL) checkpoint.
set -euo pipefail

# Make the repository importable regardless of the caller's working
# directory or a PYTHONSAFEPATH setting on the cluster.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
python3 scripts/predict.py \
    --input      input/test.parquet \
    --output     prediction/test_predictions.parquet \
    --params_dir params \
    --gpu        False
