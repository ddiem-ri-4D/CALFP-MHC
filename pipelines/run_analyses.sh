#!/usr/bin/env bash
#SBATCH --job-name=calfp_analyses
#SBATCH --partition=GPU
#SBATCH --qos=gpu
#SBATCH --account=artemis_main
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --gpus=a4000:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.log
#SBATCH --error=logs/%j.error
# ---------------------------------------------------------------------------
# The directives above are for this cluster; change partition, qos and account
# for another one. Anything given on the sbatch command line overrides them.
# Submit from the repository root so that logs/ and the relative paths below
# resolve, and create logs/ first:
#
#     mkdir -p logs && sbatch pipelines/run_analyses.sh
#
# The analysis steps use one GPU for scoring, the substitution scan and the
# attribution scan. Training is a separate array job: see step 5.
# ---------------------------------------------------------------------------
# =============================================================================
# run_analyses.sh - every analysis in this repository, in order, in one command.
#
#   bash pipelines/run_analyses.sh                 everything except training
#   bash pipelines/run_analyses.sh --skip-train    same, and do not check for checkpoints
#   bash pipelines/run_analyses.sh --train-here    train the six arms in this process too
#   bash pipelines/run_analyses.sh --class2        the class II arm as well
#
# Training is NOT run by default. The six arms take hours each on a GPU and
# days on a CPU, so this script prints the submission command and stops rather
# than starting a run that will outlive the session.
#
# Steps already done are skipped: delete the output file to force a rerun.
# Each step checks its inputs first and stops with a message naming what is
# missing, rather than producing a file that looks right and is not.
# =============================================================================
#  EDIT THESE
# =============================================================================
MHCI_PARQUET="calfp_mhci.parquet"       # class I training data
MHCII_PARQUET="train_final.parquet"     # class II training data
FOLD=0
N_MUT=300          # peptides for the substitution scan
N_ATTR=200         # peptides for the attribution scan
IG_STEPS=64
# =============================================================================
set -euo pipefail

# SLURM copies the batch script into a spool directory before running it, so
# the script's own path is NOT the repository. Use the directory the job was
# submitted from, which is also where SLURM starts the job; fall back to the
# script's own location when run interactively. CALFP_REPO overrides both.
if [ -n "${CALFP_REPO:-}" ]; then
    REPO_ROOT="${CALFP_REPO}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${REPO_ROOT}" || { echo "ERROR: cannot enter ${REPO_ROOT}"; exit 1; }

# Fail here with a clear message rather than at the first python call with a
# path that does not exist.
for d in scripts calfp; do
    [ -d "$d" ] && continue
    echo "ERROR: ${REPO_ROOT} is not the CALFP-MHC repository (${d}/ is missing)."
    echo "  Submit from the repository root:"
    echo "      cd /path/to/CALFP-MHC && sbatch pipelines/run_analyses.sh"
    echo "  or point the script at it:"
    echo "      CALFP_REPO=/path/to/CALFP-MHC sbatch pipelines/run_analyses.sh"
    exit 1
done
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Under SLURM no shell rc is read, so the environment has to be activated here.
ENV_NAME="${CONDA_ENV:-calfp}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    if command -v micromamba >/dev/null 2>&1; then
        eval "$(micromamba shell hook --shell bash)"; micromamba activate "$ENV_NAME"
    elif command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"; conda activate "$ENV_NAME"
    fi
fi
mkdir -p logs

SKIP_TRAIN=0; DO_CLASS2=0; TRAIN_HERE=0
for a in "$@"; do
    case "$a" in
        --skip-train) SKIP_TRAIN=1 ;;
        --train-here) TRAIN_HERE=1 ;;
        --class2)     DO_CLASS2=1 ;;
        *) echo "unknown option: $a"; exit 1 ;;
    esac
done

SPLIT="data_calfp/mhci"
PARAMS="params_ablation"
STEP=0
step () { STEP=$((STEP+1)); echo; echo "### Step ${STEP}: $1"; }
need () {
    for f in "$@"; do
        [ -e "$f" ] || { echo "ERROR: missing $f"; exit 1; }
        if [ -f "$f" ] && [ ! -s "$f" ]; then
            echo "ERROR: $f is empty. Delete it and rerun the step that writes it."
            exit 1
        fi
    done
}
done_already () {
    if [ -d "$1" ] || { [ -f "$1" ] && [ -s "$1" ]; }; then
        echo "  already present, skipping: $1"; return 0
    fi
    return 1
}

echo "=============================================================="
echo " CALFP-MHC analyses"
echo " fold ${FOLD}   skip-train=${SKIP_TRAIN}   class II=${DO_CLASS2}"
echo "=============================================================="
# Say up front which device torch will use. A silent fall back to CPU is the
# difference between two hours and several days.
python3 - <<'PY' || true
import torch
ok = torch.cuda.is_available()
print(f" torch {torch.__version__}, built for CUDA {torch.version.cuda}, "
      f"cuda available: {ok}")
if ok:
    print(f" GPU   {torch.cuda.get_device_name(0)}")
else:
    print(" GPU   none usable. If this node has one, the driver is probably older")
    print("       than the CUDA version this torch was built for. Check nvidia-smi")
    print("       and install a matching torch before training.")
PY

# ---------------------------------------------------------------- 1. convert
step "convert the parquet training data to CSV"
if ! done_already "data_calfp/mhci_all.csv"; then
    need "${MHCI_PARQUET}"
    python3 scripts/convert_calfp_parquet.py \
        --mhci "${MHCI_PARQUET}" \
        ${MHCII_PARQUET:+--mhcii "${MHCII_PARQUET}"} \
        --outdir data_calfp
fi

# ------------------------------------------------------------------ 2. splits
step "build peptide-grouped splits (no peptide on both sides)"
if ! done_already "${SPLIT}/test.csv"; then
    need "data_calfp/mhci_all.csv"
    python3 scripts/make_splits.py --input data_calfp/mhci_all.csv --outdir "${SPLIT}"
fi
need "${SPLIT}/train_fold${FOLD}.csv" "${SPLIT}/val_fold${FOLD}.csv" "${SPLIT}/test.csv"

# ----------------------------------------------------------------- 3. leakage
step "sequence-identity check between the splits"
done_already "identity_check.csv" || \
    python3 scripts/identity_check.py --train "${SPLIT}/train_fold${FOLD}.csv" \
        --test "${SPLIT}/test.csv" --out identity_check.csv

# -------------------------------------------------------------- 4. allele split
step "held-out-allele split (the test a pan-allelic claim needs)"
need "data_calfp/mhci_all.csv"
done_already "${SPLIT}/allele_split" || \
    python3 scripts/make_allele_split.py --input data_calfp/mhci_all.csv \
        --outdir "${SPLIT}/allele_split"

# ---------------------------------------------------------------- 5. ablation
step "train the ablation arms"
if [ "${SKIP_TRAIN}" -eq 1 ]; then
    echo "  --skip-train given"
elif done_already "${PARAMS}/paper_el_fold${FOLD}_trainable.params"; then
    :
elif [ "${TRAIN_HERE}" -eq 1 ]; then
    echo "  --train-here given: running the seven arms one after another in this"
    echo "  process. On a cluster the array job below is far faster."
    bash "${REPO_ROOT}/pipelines/run_ablation.sh" "${SPLIT}/train_fold${FOLD}.csv" \
         "${SPLIT}/val_fold${FOLD}.csv" "${PARAMS}" "${FOLD}"
else
    cat <<MSG

  No checkpoints in ${PARAMS}, and training is not run by default.
  Submit the seven arms as one array job, which runs them in parallel:

      mkdir -p logs
      CONDA_ENV=${ENV_NAME} sbatch pipelines/run_ablation.sh \\
          ${SPLIT}/train_fold${FOLD}.csv ${SPLIT}/val_fold${FOLD}.csv ${PARAMS} ${FOLD}

  Watch it with:   squeue -u \$USER
  Logs land in:    logs/calfp_abl_<jobid>_<arm>.out

  When all seven have finished, rerun this script. Everything after this step
  needs only the checkpoints, so it will carry on from here.

  To train in this process instead, pass --train-here.
MSG
    exit 0
fi
need "${PARAMS}/paper_el_fold${FOLD}_trainable.params"

# ----------------------------------------------------------------- 6. scoring
step "score the validation fold and the held-out set"
for S in "val_fold${FOLD}" test; do
    if ! done_already "${S}_scored.csv"; then
        python3 scripts/predict.py --input "${SPLIT}/${S}.csv" --output "${S}_scored.csv" \
            --params_dir "${PARAMS}" --tag trainable --arch paper --folds "${FOLD}"
    fi
done
need "val_fold${FOLD}_scored.csv" "test_scored.csv"

# ------------------------------------------------------------- 7. ablation stats
step "ablation metrics, confidence intervals and DeLong tests"
if ! done_already "ablation_delong.csv"; then
    VARIANTS=()
    for TAG in trainable onehot nope nosupcon frozenfp nobackbone e2e; do
        CKPT="paper_el_fold${FOLD}_${TAG}.params"
        [ -f "${PARAMS}/${CKPT}" ] && VARIANTS+=(--variant "${TAG}:${CKPT}")
    done
    [ ${#VARIANTS[@]} -ge 2 ] || { echo "ERROR: fewer than two ablation checkpoints in ${PARAMS}"; exit 1; }
    python3 scripts/evaluate.py --test_csv "${SPLIT}/test.csv" --params_dir "${PARAMS}" \
        --arch paper --head el --reference trainable --out_prefix ablation "${VARIANTS[@]}"
fi

# -------------------------------------------------- 7b. allele generalisation
step "generalisation to alleles never seen in training"
AS="${SPLIT}/allele_split"
AS_CKPT="${PARAMS}/paper_el_fold${FOLD}_allelesplit.params"
if [ ! -s "${AS_CKPT}" ]; then
    echo "  no allele-split checkpoint; arm 7 of run_ablation.sh trains it."
    echo "  Without it the pan-allelic claim has no test behind it."
elif done_already "allele_generalisation_metrics.csv"; then
    :
else
    # Only the allele-split model is scored here. The peptide-split model saw
    # these alleles during training, so scoring it on held-out alleles would
    # measure nothing: the comparison to make is against its own held-out
    # peptide score, which step 7 reports.
    python3 scripts/evaluate.py --test_csv "${AS}/test.csv" \
        --params_dir "${PARAMS}" --arch paper --head el \
        --variant "allelesplit:paper_el_fold${FOLD}_allelesplit.params" \
        --out_prefix allele_generalisation
    echo "  Read this against the held-out-peptide ROC-AUC in ablation_metrics.csv:"
    echo "  the gap between them is what generalising to a new allele costs."
fi

# --------------------------------------------------------------- 7c. BA head
step "affinity head"
BA_CKPT="${PARAMS}/paper_ba_fold${FOLD}_ba.params"
BA_TEST="${BA_TEST:-data_real/ba_test.csv}"
if [ ! -s "${BA_CKPT}" ]; then
    echo "  no affinity checkpoint; arm 8 of run_ablation.sh trains it, and it"
    echo "  needs continuous IC50 targets rather than the binary labels used"
    echo "  everywhere else. Every number in this run is the EL head alone."
elif [ ! -s "${BA_TEST}" ]; then
    echo "  checkpoint present but ${BA_TEST} is missing; set BA_TEST to the"
    echo "  IC50 test CSV to score it."
elif ! done_already "ba_metrics.csv"; then
    python3 scripts/evaluate.py --test_csv "${BA_TEST}" \
        --params_dir "${PARAMS}" --arch paper --head ba \
        --variant "ba:paper_ba_fold${FOLD}_ba.params" --out_prefix ba
fi

# ------------------------------------------------------------- 8. calibration
step "calibration, and the post-hoc correction"
done_already "calibration_summary.csv" || \
    python3 scripts/calibrate.py --truth "${SPLIT}/test.csv" --pred test_scored.csv \
        --out_table reliability_table.csv --out_summary calibration_summary.csv
done_already "recalibration_summary.csv" || \
    python3 scripts/recalibrate.py --method platt \
        --fit_truth  "${SPLIT}/val_fold${FOLD}.csv" --fit_pred  "val_fold${FOLD}_scored.csv" \
        --test_truth "${SPLIT}/test.csv"            --test_pred test_scored.csv \
        --out_calibrator calibrator.json

# ---------------------------------------------------------------- 9. imbalance
step "class-imbalance sweep and top-of-list retrieval"
done_already "imbalance_sweep.csv" || \
    python3 scripts/imbalance_sweep.py --truth "${SPLIT}/test.csv" --pred test_scored.csv \
        --out imbalance_sweep.csv
done_already "toplist_metrics.csv" || \
    python3 scripts/toplist_metrics.py --truth "${SPLIT}/test.csv" --pred test_scored.csv \
        --out toplist_metrics.csv

# ------------------------------------------------------------- 10. mutagenesis
step "in-silico substitution scan (does the output depend on the anchors?)"
done_already "mutagenesis_summary.csv" || \
    python3 scripts/mutagenesis.py --truth "${SPLIT}/test.csv" --params_dir "${PARAMS}" \
        --tag trainable --fold "${FOLD}" --length 9 --anchors 2,9 --n_peptides "${N_MUT}"

# ------------------------------------------------------------- 11. attribution
step "integrated gradients, zero against position-matched baseline"
done_already "attribution.csv" || \
    python3 scripts/attribution.py --input "${SPLIT}/test.csv" --params_dir "${PARAMS}" \
        --tag trainable --fold "${FOLD}" --steps "${IG_STEPS}" --n "${N_ATTR}" \
        --out attribution.csv

# ------------------------------------------------- 12. representation and cost
step "fingerprint table rank, linear baseline and inference cost"
done_already "baseline_scaling.csv" || \
    python3 scripts/baseline_linear.py --train "${SPLIT}/train_fold${FOLD}.csv" \
        --test "${SPLIT}/test.csv" --out baseline_scaling.csv
python3 scripts/fingerprint_rank.py | tee fingerprint_rank.txt
done_already "cost_benchmark.csv" || \
    python3 scripts/benchmark_cost.py --input "${SPLIT}/test.csv" --out cost_benchmark.csv

# ----------------------------------------------------------------- 13. class II
if [ "${DO_CLASS2}" -eq 1 ]; then
    step "class II arm"
    need "data_calfp/mhcii_all.csv"
    [ -d "data_calfp/mhcii" ] || \
        python3 scripts/make_splits.py --input data_calfp/mhcii_all.csv --outdir data_calfp/mhcii
    echo "  class II splits are in data_calfp/mhcii; train and score them the same way."
    echo "  The substitution scan needs a binding register and is not run here."
fi

# ------------------------------------------------------------------ 14. figures
step "regenerate every figure"
python3 scripts/make_figures.py --indir . --outdir . \
    --truth "${SPLIT}/test.csv" --pred test_scored.csv

# ------------------------------------------------------------------- summary
echo
echo "=============================================================="
echo " done. Files to send on:"
echo "=============================================================="
for f in ablation_metrics.csv ablation_delong.csv ablation_scores.csv \
         allele_generalisation_metrics.csv ba_metrics.csv \
         calibration_summary.csv reliability_table.csv recalibration_summary.csv \
         calibrator.json imbalance_sweep.csv toplist_metrics.csv \
         mutagenesis_summary.csv mutagenesis_positions.csv mutagenesis_matrix.csv \
         attribution.csv identity_check.csv baseline_scaling.csv cost_benchmark.csv \
         fingerprint_rank.txt \
         ablation_figure.png imbalance_figure.png calibration_figure.png \
         mutagenesis_figure.png ; do
    if [ -e "$f" ]; then printf "   %s\n" "$f"; else printf "   MISSING  %s\n" "$f"; fi
done
echo
echo " Peak VRAM is not measured here. On the GPU node run:"
echo "   python3 scripts/benchmark_cost.py --input ${SPLIT}/test.csv --device cuda --out cost_benchmark_gpu.csv"
