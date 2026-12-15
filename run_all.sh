#!/usr/bin/env bash
# =============================================================================
# run_all.sh - run the whole CALFP-MHC pipeline with a single command.
#
#   bash run_all.sh demo     run on synthetic data, no input files needed
#   bash run_all.sh          run on real data, after editing the block below
# =============================================================================
#  EDIT THESE FOUR LINES
# =============================================================================
TRAIN_CSV="/path/to/el_train.csv"
VAL_CSV="/path/to/el_val.csv"
TEST_CSV="/path/to/el_test.csv"
DEVICE="cuda"       # cuda or cpu
# =============================================================================
set -euo pipefail

# Make the repository importable regardless of the caller's working
# directory or a PYTHONSAFEPATH setting on the cluster.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

EPOCHS_PRETRAIN=30
EPOCHS_FINETUNE=100
BATCH_SIZE=256
WORKDIR="run_output"

if [ "${1:-}" = "demo" ]; then
    echo "### Demo mode: synthetic data, 3 epochs, CPU."
    echo "### Metrics are meaningless; this only shows that the pipeline runs."
    echo
    python3 make_demo_data.py --n 1200
    TRAIN_CSV="demo_train.csv"; VAL_CSV="demo_val.csv"; TEST_CSV="demo_test.csv"
    DEVICE="cpu"
    EPOCHS_PRETRAIN=2; EPOCHS_FINETUNE=3; BATCH_SIZE=64
    WORKDIR="run_output_demo"
fi

mkdir -p "$WORKDIR"
echo "=============================================================="
echo " train  : $TRAIN_CSV"
echo " val    : $VAL_CSV"
echo " test   : $TEST_CSV"
echo " device : $DEVICE"
echo "=============================================================="

for f in "$TRAIN_CSV" "$VAL_CSV"; do
    [ -f "$f" ] || { echo "ERROR: $f not found. Fix the paths at the top of run_all.sh."; exit 1; }
done

# ---- Step 1: validate the data ----------------------------------------------
echo; echo "### Step 1/4: preflight checks on columns, alleles, leakage, identity"
python3 scripts/preflight.py \
    --train "$TRAIN_CSV" --val "$VAL_CSV" \
    ${TEST_CSV:+--test "$TEST_CSV"} \
    --identity 0.9

# ---- Step 2: train ----------------------------------------------------------
echo; echo "### Step 2/4: train PaperCALFP"
python3 scripts/train_paper.py \
    --train_csv "$TRAIN_CSV" --val_csv "$VAL_CSV" \
    --output_dir "$WORKDIR/params" --fold 0 --tag run \
    --core_len 9 --model_dim 256 --num_heads 8 --mlp_hidden 800 \
    --epochs_pretrain $EPOCHS_PRETRAIN --epochs_finetune $EPOCHS_FINETUNE \
    --batch_size $BATCH_SIZE --lr_pretrain 1e-4 --lr_finetune 1e-4 \
    --temperature 0.07 --patience 10 \
    --num_workers 0 --device "$DEVICE"

# ---- Step 3: inference -------------------------------------------------------
echo; echo "### Step 3/4: score the test set"
python3 -c "
import pandas as pd
df = pd.read_csv('$TEST_CSV')
df[['peptide','allele']].to_csv('$WORKDIR/predict_input.csv', index=False)
print(f'    {len(df)} pairs to score')"
python3 scripts/predict.py --arch paper \
    --input "$WORKDIR/predict_input.csv" --output "$WORKDIR/predictions.csv" \
    --params_dir "$WORKDIR/params" --tag run --folds 0 \
    --BA False --gpu $([ "$DEVICE" = "cuda" ] && echo True || echo False)

# ---- Step 4: evaluate --------------------------------------------------------
echo; echo "### Step 4/4: ROC-AUC, PR-AUC and DeLong"
cp -f calfp_stats.py "$WORKDIR/" 2>/dev/null || true
python3 scripts/evaluate.py --arch paper \
    --test_csv "$TEST_CSV" --params_dir "$WORKDIR/params" \
    --variant CALFP:paper_el_fold0_run.params \
    --out_prefix "$WORKDIR/eval"

echo
echo "=============================================================="
echo " Done. Output in $WORKDIR/:"
echo "   params/paper_el_fold0_run.params   checkpoint"
echo "   predictions.csv                 per-peptide scores"
echo "   eval_metrics.csv                ROC-AUC, PR-AUC, 95% CI"
echo "   eval_delong.csv                 pairwise DeLong"
echo "   eval_scores.csv                 labels and scores, for figures"
echo "=============================================================="
