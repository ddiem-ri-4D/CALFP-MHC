#!/bin/bash
#SBATCH --job-name=calfp_c2
#SBATCH --partition=GPU
#SBATCH --qos=gpu
#SBATCH --account=artemis_main
#SBATCH --gpus=a4000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.log
# =============================================================================
#  Class II: the same analyses run_analyses.sh performs for class I.
#
#  Outputs carry an _ii suffix so nothing from the class I run is overwritten,
#  and checkpoints go to params_ablation_ii.
#
#    sbatch pipelines/run_class2.sh            everything, resuming where it stopped
#    bash   run_class2.sh --prep     splits only, then stop (to inspect them)
#
#  Training the arms is a separate array job, submitted by this script unless
#  the checkpoints are already there. The scoring steps wait for them.
# =============================================================================
MHCII_PARQUET="${MHCII_PARQUET:-train_final.parquet}"
FOLD=0
N_MUT=300
set -euo pipefail

if [ -n "${CALFP_REPO:-}" ]; then        REPO_ROOT="${CALFP_REPO}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ]; then REPO_ROOT="${SLURM_SUBMIT_DIR}"
else REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
for d in scripts calfp; do
    [ -d "${REPO_ROOT}/${d}" ] || { echo "Not the repository: ${REPO_ROOT} has no ${d}/."; exit 1; }
done
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
mkdir -p logs

SPLIT="data_calfp/mhcii"
PARAMS="params_ablation_ii"
AS="${SPLIT}/allele_split"
TAGS=(trainable onehot nope nosupcon frozenfp nobackbone e2e)

step ()         { echo; echo "### $*"; }
done_already () { [ -s "$1" ] && { echo "  already present, skipping: $1"; return 0; }; return 1; }
need ()         { for f in "$@"; do [ -s "$f" ] || { echo "MISSING: $f"; exit 1; }; done; }

PREP_ONLY=0
[ "${1:-}" = "--prep" ] && PREP_ONLY=1

echo "=============================================================="
echo " CALFP-MHC class II analyses"
python3 - <<'PY'
import torch
print(f" torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available(): print(f" GPU   {torch.cuda.get_device_name(0)}")
PY
echo "=============================================================="

# ------------------------------------------------------------------ 1. data
step "Step 1: convert the class II parquet"
if ! done_already "data_calfp/mhcii_all.csv"; then
    need "${MHCII_PARQUET}"
    python3 scripts/convert_calfp_parquet.py --mhcii "${MHCII_PARQUET}" --outdir data_calfp
fi

step "Step 2: peptide-grouped splits"
if ! done_already "${SPLIT}/test.csv"; then
    python3 scripts/make_splits.py --input data_calfp/mhcii_all.csv --outdir "${SPLIT}"
fi

step "Step 3: identity check between the splits"
if ! done_already "identity_check_ii.csv"; then
    python3 scripts/identity_check.py --train "${SPLIT}/train_fold${FOLD}.csv" \
        --test "${SPLIT}/test.csv" --out identity_check_ii.csv
fi

step "Step 4: held-out-allele split"
if ! done_already "${AS}/test.csv"; then
    python3 scripts/make_allele_split.py --input data_calfp/mhcii_all.csv --outdir "${AS}"
fi

[ "${PREP_ONLY}" -eq 1 ] && { echo; echo "Splits are in ${SPLIT}. Rerun without --prep to train and score."; exit 0; }

# ------------------------------------------------------------------ 2. train
step "Step 5: train the class II arms"
MISSING=0
for t in "${TAGS[@]}"; do [ -s "${PARAMS}/paper_el_fold${FOLD}_${t}.params" ] || MISSING=1; done
[ -s "${PARAMS}/paper_el_fold${FOLD}_allelesplit.params" ] || MISSING=1
if [ "${MISSING}" -eq 1 ]; then
    echo "  Checkpoints are missing. Submit the arms, wait, then rerun this script:"
    echo
    echo "    sbatch --array=0-7%3 run_ablation.sh \\"
    echo "        ${SPLIT}/train_fold${FOLD}.csv ${SPLIT}/val_fold${FOLD}.csv ${PARAMS} ${FOLD}"
    echo
    echo "  Arm 8 (affinity head) is class I only: the class II file carries binary"
    echo "  labels, not IC50 measurements, so there is no continuous target to fit."
    exit 0
fi
echo "  all class II checkpoints present"

# ------------------------------------------------------------------ 3. score
step "Step 6: score the held-out set"
if ! done_already "test_scored_ii.csv"; then
    python3 scripts/predict.py --input "${SPLIT}/test.csv" --output test_scored_ii.csv \
        --params_dir "${PARAMS}" --tag trainable --arch paper --gpu auto
fi
if ! done_already "val_fold${FOLD}_scored_ii.csv"; then
    python3 scripts/predict.py --input "${SPLIT}/val_fold${FOLD}.csv" \
        --output "val_fold${FOLD}_scored_ii.csv" \
        --params_dir "${PARAMS}" --tag trainable --arch paper --gpu auto
fi

step "Step 7: ablation metrics, CIs and DeLong tests"
if ! done_already "ablation_ii_delong.csv"; then
    VARIANTS=()
    for t in "${TAGS[@]}"; do VARIANTS+=(--variant "${t}:paper_el_fold${FOLD}_${t}.params"); done
    python3 scripts/evaluate.py --test_csv "${SPLIT}/test.csv" --params_dir "${PARAMS}" \
        --arch paper --head el --reference trainable --device cuda \
        "${VARIANTS[@]}" --out_prefix ablation_ii
fi

step "Step 8: generalisation to class II alleles never seen in training"
if ! done_already "allele_generalisation_ii_metrics.csv"; then
    python3 scripts/evaluate.py --test_csv "${AS}/test.csv" --params_dir "${PARAMS}" \
        --arch paper --head el --device cuda \
        --variant "allelesplit:paper_el_fold${FOLD}_allelesplit.params" \
        --out_prefix allele_generalisation_ii
fi

# ------------------------------------------------------------------ 4. analyses
step "Step 9: calibration and the post-hoc correction"
if ! done_already "calibration_ii_summary.csv"; then
    python3 scripts/calibrate.py --truth "${SPLIT}/test.csv" --pred test_scored_ii.csv \
        --out_table reliability_table_ii.csv --out_summary calibration_ii_summary.csv
fi
if ! done_already "recalibration_ii_summary.csv"; then
    python3 scripts/recalibrate.py \
        --fit_truth "${SPLIT}/val_fold${FOLD}.csv" --fit_pred "val_fold${FOLD}_scored_ii.csv" \
        --test_truth "${SPLIT}/test.csv" --test_pred test_scored_ii.csv \
        --method platt --out_pred calibrated_predictions_ii.csv \
        --out_summary recalibration_ii_summary.csv
fi

step "Step 10: class-imbalance sweep and top-of-list retrieval"
if ! done_already "imbalance_sweep_ii.csv"; then
    python3 scripts/imbalance_sweep.py --truth "${SPLIT}/test.csv" --pred test_scored_ii.csv \
        --ratios 1 5 10 25 50 100 200 --n_draws 25 --out imbalance_sweep_ii.csv
fi
if ! done_already "toplist_metrics_ii.csv"; then
    python3 scripts/toplist_metrics.py --truth "${SPLIT}/test.csv" --pred test_scored_ii.csv \
        --label "II" --out toplist_metrics_ii.csv
fi

step "Step 11: linear baseline on the same class II split"
if ! done_already "baseline_scaling_ii.csv"; then
    python3 scripts/baseline_linear.py --train "${SPLIT}/train_fold${FOLD}.csv" \
        --test "${SPLIT}/test.csv" --out baseline_scaling_ii.csv
fi

step "Step 12: substitution scan"
echo "  Not run for class II, and this is a statement about the data, not a gap"
echo "  in the code. Class II peptides vary in length and the binding core sits"
echo "  at a different offset in each one, so there is no fixed position to"
echo "  substitute at: 'P2' is not the same residue twice. A class II scan needs"
echo "  a register assignment first, which this model does not produce."

echo
echo "=============================================================="
echo " class II done. New files:"
echo "=============================================================="
for f in identity_check_ii.csv ablation_ii_metrics.csv ablation_ii_delong.csv \
         ablation_ii_scores.csv allele_generalisation_ii_metrics.csv \
         calibration_ii_summary.csv reliability_table_ii.csv \
         recalibration_ii_summary.csv imbalance_sweep_ii.csv \
         toplist_metrics_ii.csv baseline_scaling_ii.csv; do
    [ -s "$f" ] && echo "   $f"
done
