#!/bin/bash
#SBATCH --job-name=calfp_paper
#SBATCH --output=logs/calfp_paper_%A_%a.out
#SBATCH --error=logs/calfp_paper_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a4000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --array=0-4
# ---------------------------------------------------------------------------
# Train PaperCALFP over five folds as a SLURM array job.
#   array index 0-4 -> fold 0-4
#
# Run preflight on each fold before submitting:
#   for f in 0 1 2 3 4; do
#     python scripts/preflight.py \
#       --train ${DATA_ROOT}/el_train_fold${f}.csv \
#       --val   ${DATA_ROOT}/el_val_fold${f}.csv \
#       --holdout ${DATA_ROOT}/tesla.csv ${DATA_ROOT}/msms_class1.csv || exit 1
#   done
#
#   mkdir -p logs && sbatch pipelines/slurm/slurm_train_paper.sh
# ---------------------------------------------------------------------------
set -euo pipefail

eval "$(micromamba shell hook --shell bash)"
micromamba activate calfp   # adjust to your environment name

PROJECT_DIR="$(pwd)"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data_real}"
HLA_LIB="${PROJECT_DIR}/resources/HLA_library.csv"
OUTPUT_DIR="${PROJECT_DIR}/params_paper"
mkdir -p "${OUTPUT_DIR}" logs

FOLD=${SLURM_ARRAY_TASK_ID}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
python -c "from calfp.encoding.fingerprint_encoder import FP_DIM,_FP_TABLE; \
           assert FP_DIM==4263 and tuple(_FP_TABLE.shape)==(21,4263); \
           print('fingerprint table OK',_FP_TABLE.shape)"

echo "=== PaperCALFP fold ${FOLD} ==="
srun python scripts/train_paper.py \
    --train_csv "${DATA_ROOT}/el_train_fold${FOLD}.csv" \
    --val_csv   "${DATA_ROOT}/el_val_fold${FOLD}.csv" \
    --hla_lib   "${HLA_LIB}" \
    --fold ${FOLD} \
    --output_dir "${OUTPUT_DIR}" \
    --core_len 9 \
    --model_dim 256 \
    --num_heads 8 \
    --mlp_hidden 800 \
    --kernel_size 9 \
    --conv_channels 0 \
    --dropout 0.2 \
    --epochs_pretrain 30 \
    --epochs_finetune 100 \
    --batch_size 256 \
    --lr_pretrain 1e-4 \
    --lr_finetune 1e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --patience 10 \
    --num_workers 8 \
    --device cuda

echo "Done fold ${FOLD}"
