#!/usr/bin/env bash
# run_ablation.sh - ablation variants of PaperCALFP.
#
# Intended for a subset of ten to fifteen alleles rather than the full dataset:
# the table reports the relative contribution of each component.
#
# Usage: bash run_ablation.sh TRAIN_CSV VAL_CSV [OUTDIR] [FOLD]
set -euo pipefail

TRAIN="${1:?training CSV required}"
VAL="${2:?validation CSV required}"
OUT="${3:-params_ablation}"
FOLD="${4:-0}"

COMMON=(--train_csv "$TRAIN" --val_csv "$VAL" --output_dir "$OUT"
        --fold "$FOLD" --epochs_pretrain 30 --epochs_finetune 60
        --batch_size 256 --lr_pretrain 1e-4 --lr_finetune 1e-4 --seed 0)

mkdir -p "$OUT"

# Full model, the reference for every comparison.
python scripts/train_paper.py "${COMMON[@]}" --tag full

# Without supervised contrastive pre-training.
python scripts/train_paper.py "${COMMON[@]}" --no_supcon --tag nosupcon

# Without the sinusoidal positional encoding of equation (1).
python scripts/train_paper.py "${COMMON[@]}" --no_positional --tag nope

echo
echo "Score every variant on the same test set and compare with DeLong:"
echo "  python scripts/evaluate.py --arch paper --test_csv TEST.csv \\"
echo "      --params_dir $OUT \\"
echo "      --variant full:paper_el_fold${FOLD}_full.params \\"
echo "      --variant nosupcon:paper_el_fold${FOLD}_nosupcon.params \\"
echo "      --variant nope:paper_el_fold${FOLD}_nope.params"
