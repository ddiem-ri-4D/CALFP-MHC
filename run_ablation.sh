#!/usr/bin/env bash
# run_ablation.sh - ablation variants of PaperCALFP.
#
# Intended for a subset of ten to fifteen alleles rather than the full dataset:
# the table reports the relative contribution of each component.
#
# Usage: bash run_ablation.sh TRAIN_CSV VAL_CSV [OUTDIR] [FOLD]
set -euo pipefail

# Make the repository importable regardless of the caller's working
# directory or a PYTHONSAFEPATH setting on the cluster.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TRAIN="${1:?training CSV required}"
VAL="${2:?validation CSV required}"
OUT="${3:-params_ablation}"
FOLD="${4:-0}"

COMMON=(--train_csv "$TRAIN" --val_csv "$VAL" --output_dir "$OUT"
        --fold "$FOLD" --epochs_pretrain 30 --epochs_finetune 60
        --batch_size 256 --lr_pretrain 1e-4 --lr_finetune 1e-4 --seed 0)

mkdir -p "$OUT"

# Five arms. Each writes paper_<head>_fold<F>_<tag>.params into $OUT.
#   full        every component, the reference for the others
#   onehot      R2 #2: learned embedding of the same width replaces the frozen
#               cheminformatics table
#   trainable   the same table, but updated during training. Against onehot this
#               is the comparison that matters: identical parameter counts and
#               identical architecture, differing only in whether the starting
#               point is chemical or random. The frozen-versus-onehot contrast
#               cannot separate chemistry from adaptability; this one can.
#   nosupcon    R1 #2: no supervised contrastive pre-training
#   nope        R1 #2: no sinusoidal positional encoding
#   nobackbone  R1 #2: no bottleneck transformer

python scripts/train_paper.py "${COMMON[@]}" --tag full
python scripts/train_paper.py "${COMMON[@]}" --encoding onehot --tag onehot
python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint --tag trainable
python scripts/train_paper.py "${COMMON[@]}" --no_supcon       --tag nosupcon
python scripts/train_paper.py "${COMMON[@]}" --no_positional   --tag nope
python scripts/train_paper.py "${COMMON[@]}" --no_backbone     --tag nobackbone

echo
echo "Score every arm on the same test set with:"
echo "  python scripts/evaluate.py --test TEST_CSV --params_dir $OUT --arch paper"
