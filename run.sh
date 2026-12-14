#!/usr/bin/env bash
# Inference with a presentation (EL) checkpoint.
set -euo pipefail
python3 scripts/predict.py \
    --input      input/test.parquet \
    --output     prediction/test_predictions.parquet \
    --params_dir params \
    --gpu        False
