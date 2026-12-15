#!/bin/bash
#SBATCH --job-name=calfp_abl
#SBATCH --output=logs/calfp_abl_%A_%a.out
#SBATCH --error=logs/calfp_abl_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
# ---------------------------------------------------------------------------
# Ablation variants of PaperCALFP on a subset of ten to fifteen alleles.
#   array index 0 = full model
#   array index 1 = without supervised contrastive pre-training
#   array index 2 = without the sinusoidal positional encoding
# ---------------------------------------------------------------------------
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate calfp

DATA_ROOT="${DATA_ROOT:-/path/to/calfp_folds}"
OUT="params_ablation"; mkdir -p "$OUT" logs

COMMON=(--train_csv "${DATA_ROOT}/abl_train.csv"
        --val_csv   "${DATA_ROOT}/abl_val.csv"
        --output_dir "$OUT" --fold 0
        --epochs_pretrain 30 --epochs_finetune 60
        --batch_size 256 --num_workers 8 --device cuda)

case ${SLURM_ARRAY_TASK_ID} in
  0) srun python scripts/train_paper.py "${COMMON[@]}" --tag full ;;
  1) srun python scripts/train_paper.py "${COMMON[@]}" --no_supcon --tag nosupcon ;;
  2) srun python scripts/train_paper.py "${COMMON[@]}" --no_positional --tag nope ;;
esac
