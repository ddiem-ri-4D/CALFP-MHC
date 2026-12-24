#!/usr/bin/env bash
#SBATCH --job-name=calfp_abl
#SBATCH --partition=GPU
#SBATCH --qos=gpu
#SBATCH --account=artemis_main
#SBATCH --cpus-per-task=2
# 2, not 6: the dataset pre-encodes every pair into integer index tensors in
# __init__, so __getitem__ only slices them and the fingerprint expansion runs
# on the GPU. There is no per-sample CPU work for workers to parallelise, and
# on this account the CPU quota is what keeps arms queued (MaxCpuPerAccount),
# not the GPU count. Override with CALFP_WORKERS if a measurement says otherwise.
#SBATCH --mem=100G
#SBATCH --gpus=a4000:1
#SBATCH --time=24:00:00
#SBATCH --array=0-8%3
#SBATCH --output=logs/calfp_abl_%A_%a.out
#SBATCH --error=logs/calfp_abl_%A_%a.err
# =============================================================================
# run_ablation.sh - the ablation arms of PaperCALFP.
#
#   mkdir -p logs && sbatch pipelines/run_ablation.sh        nine arms in parallel
#   bash pipelines/run_ablation.sh                           the same nine, one by one
#
# Submitted with sbatch it is an array job: each task trains one arm, three at
# a time (%3 in the array directive). Run with bash it loops over all seven in
# the current process, which is what run_analyses.sh --train-here uses.
#
# Paths default to the class I fold-0 split; override them positionally:
#   sbatch pipelines/run_ablation.sh TRAIN_CSV VAL_CSV [OUTDIR] [FOLD]
#
# Set CONDA_ENV if the environment is not named calfp:
#   CONDA_ENV=bertrand sbatch pipelines/run_ablation.sh
#
# Resubmitting is safe: an arm whose checkpoint already exists is skipped, so
# adding arms 7 and 8 later does not retrain arms 0 to 6. FORCE_RETRAIN=1
# trains every arm again.
#
# The directives above are for this cluster; change partition, qos, account
# and the GPU request for another one. Anything on the sbatch command line
# wins over them.
# =============================================================================
set -euo pipefail

# SLURM copies a batch script into a spool directory before running it, so the
# script's own path is NOT the repository. Use the submit directory, which is
# where SLURM starts the job; fall back to the script's location for bash.
if [ -n "${CALFP_REPO:-}" ]; then
    REPO_ROOT="${CALFP_REPO}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${REPO_ROOT}" || { echo "ERROR: cannot enter ${REPO_ROOT}"; exit 1; }
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
for d in scripts calfp; do
    [ -d "$d" ] && continue
    echo "ERROR: ${REPO_ROOT} is not the CALFP-MHC repository (${d}/ is missing)."
    echo "  Submit from the repository root, or set CALFP_REPO=/path/to/CALFP-MHC."
    exit 1
done
mkdir -p logs

# The affinity head needs a CONTINUOUS target. The class I eluted-ligand file
# carries binary labels, so training BA on it would regress onto {0,1} and the
# number would not mean binding affinity. Point these at the IC50 data.
BA_TRAIN="${BA_TRAIN:-data_real/ba_train_fold0.csv}"
BA_VAL="${BA_VAL:-data_real/ba_val_fold0.csv}"

TRAIN="${1:-data_calfp/mhci/train_fold0.csv}"
VAL="${2:-data_calfp/mhci/val_fold0.csv}"
OUT="${3:-params_ablation}"
FOLD="${4:-0}"
for f in "$TRAIN" "$VAL"; do
    [ -s "$f" ] || { echo "ERROR: $f is missing or empty. Build the splits first:"; \
        echo "  python3 scripts/make_splits.py --input data_calfp/mhci_all.csv \\"; \
        echo "      --outdir data_calfp/mhci"; exit 1; }
done
mkdir -p "$OUT"

# Under SLURM no shell rc is read, so activate the environment here.
ENV_NAME="${CONDA_ENV:-calfp}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    if command -v micromamba >/dev/null 2>&1; then
        eval "$(micromamba shell hook --shell bash)"; micromamba activate "$ENV_NAME"
    elif command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"; conda activate "$ENV_NAME"
    fi
fi

echo "node        : $(hostname)"
echo "environment : ${ENV_NAME}"
echo "train / val : ${TRAIN} / ${VAL}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || \
    echo "WARNING: nvidia-smi failed; this task may have no GPU"
python -c "import torch; print('torch', torch.__version__, '| cuda available',
      torch.cuda.is_available(), '|', torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else 'no device')"

# Stop rather than spend a day of wall time on the wrong hardware: training on
# the CPU is roughly two orders of magnitude slower and will not finish inside
# the time limit, so a silent fallback would waste the allocation.
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    built = torch.version.cuda
    sys.exit(
        "ERROR: CUDA is not available here, so training would run on the CPU\n"
        f"  and not finish inside the time limit.\n"
        f"  torch {torch.__version__}, built for CUDA {built}\n"
        "  If nvidia-smi above listed a GPU, this torch was probably built for\n"
        "  a newer CUDA major version than the driver supports. Read the CUDA\n"
        "  version in the nvidia-smi header and install a build for that\n"
        "  version or lower, for example for a 12.4 driver:\n"
        "    pip install --force-reinstall torch \\\n"
        "        --index-url https://download.pytorch.org/whl/cu124")
PY

COMMON=(--train_csv "$TRAIN" --val_csv "$VAL" --output_dir "$OUT" --fold "$FOLD"
        --epochs_pretrain 30 --epochs_finetune 60 --batch_size 256
        --lr_pretrain 1e-4 --lr_finetune 1e-4 --seed 0
        --num_workers "${CALFP_WORKERS:-0}" --device cuda --head el)

# Every arm is built on the SAME base, the trainable fingerprint table, so that
# exactly one thing differs from the reference. An arm that also froze the
# table would differ in two respects at once and its delta could not be
# attributed to the component named in its tag.
#
# --no_supcon cannot be made matched by a flag: the code trains Stage 2
# end-to-end there, because freezing a randomly initialised encoder would leave
# nothing to learn from. So arm 3 removes pre-training AND changes how Stage 2
# trains. Arm 6 holds Stage 2 end-to-end WITH pre-training, so that
# arm 3 vs arm 6 isolates the pre-training and arm 6 vs arm 0 the training mode.
# Each arm writes one checkpoint. An arm whose checkpoint is already there is
# skipped, so resubmitting the array to add a late arm does not retrain, and
# overwrite, the arms that already finished. FORCE_RETRAIN=1 overrides this.
arm_ckpt () {
    case "$1" in
      0) echo "paper_el_fold${FOLD}_trainable.params" ;;
      1) echo "paper_el_fold${FOLD}_onehot.params" ;;
      2) echo "paper_el_fold${FOLD}_nope.params" ;;
      3) echo "paper_el_fold${FOLD}_nosupcon.params" ;;
      4) echo "paper_el_fold${FOLD}_frozenfp.params" ;;
      5) echo "paper_el_fold${FOLD}_nobackbone.params" ;;
      6) echo "paper_el_fold${FOLD}_e2e.params" ;;
      7) echo "paper_el_fold${FOLD}_allelesplit.params" ;;
      8) echo "paper_ba_fold${FOLD}_ba.params" ;;
      *) echo "" ;;
    esac
}

run_arm () {
    local CK; CK="$(arm_ckpt "$1")"
    if [ -n "$CK" ] && [ -s "${OUT}/${CK}" ] && [ "${FORCE_RETRAIN:-0}" != "1" ]; then
        echo "arm $1: ${OUT}/${CK} already exists, skipping."
        echo "  Delete it, or set FORCE_RETRAIN=1, to train it again."
        return 0
    fi
    case "$1" in
      0) python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint \
             --tag trainable ;;
      1) python scripts/train_paper.py "${COMMON[@]}" \
             --encoding onehot --tag onehot ;;
      2) python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint \
             --no_positional --tag nope ;;
      3) python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint \
             --no_supcon --tag nosupcon ;;
      4) python scripts/train_paper.py "${COMMON[@]}" --tag frozenfp ;;
      5) python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint \
             --no_backbone --tag nobackbone ;;
      6) python scripts/train_paper.py "${COMMON[@]}" --trainable_fingerprint \
             --unfreeze_encoder --tag e2e ;;
      # 7 answers a different question from arms 0-6: not which component
      # helps, but whether the model generalises to an allele it never saw.
      # That is the test a pan-allelic claim needs, and a peptide-grouped
      # split cannot provide it.
      # The split directory follows the training data, so the same arm serves
      # class I and class II: pass the class II CSVs and it holds out class II
      # alleles. Hardcoding the class I path made this arm silently train on
      # class I whatever data the rest of the run used.
      7) local AS; AS="$(dirname "$TRAIN")/allele_split"
         local ALL_CSV; ALL_CSV="$(dirname "$(dirname "$TRAIN")")/$(basename "$(dirname "$TRAIN")")_all.csv"
         for f in "$AS/train.csv" "$AS/val.csv" "$AS/test.csv"; do
             [ -s "$f" ] || { echo "SKIP arm 7: $f missing. Build it with"; \
                 echo "  python3 scripts/make_allele_split.py --input" \
                      "$ALL_CSV --outdir $AS"; return 0; }
         done
         python scripts/train_paper.py --train_csv "$AS/train.csv" \
             --val_csv "$AS/val.csv" --output_dir "$OUT" --fold "$FOLD" \
             --epochs_pretrain 30 --epochs_finetune 60 --batch_size 256 \
             --lr_pretrain 1e-4 --lr_finetune 1e-4 --seed 0 \
             --num_workers "${CALFP_WORKERS:-0}" --device cuda --head el \
             --trainable_fingerprint --tag allelesplit ;;
      # 8 trains the affinity head. It needs continuous IC50 targets, not the
      # binary eluted-ligand labels, so it is skipped unless BA_TRAIN and
      # BA_VAL point at that data.
      8) for f in "$BA_TRAIN" "$BA_VAL"; do
             [ -s "$f" ] || { echo "SKIP arm 8 (BA head): $f missing."; \
                 echo "  The affinity head needs a continuous target. Set"; \
                 echo "  BA_TRAIN and BA_VAL to the IC50 training and"; \
                 echo "  validation CSVs, each with peptide, allele, label"; \
                 echo "  where label is the transformed affinity, then"; \
                 echo "  resubmit:  BA_TRAIN=... BA_VAL=... sbatch pipelines/run_ablation.sh"; \
                 return 0; }
         done
         python scripts/train_paper.py --train_csv "$BA_TRAIN" \
             --val_csv "$BA_VAL" --output_dir "$OUT" --fold "$FOLD" \
             --epochs_pretrain 30 --epochs_finetune 60 --batch_size 256 \
             --lr_pretrain 1e-4 --lr_finetune 1e-4 --seed 0 \
             --num_workers "${CALFP_WORKERS:-0}" --device cuda --head ba \
             --trainable_fingerprint --tag ba ;;
      *) echo "unexpected arm index $1"; return 1 ;;
    esac
}

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "array task  : ${SLURM_ARRAY_TASK_ID}"
    run_arm "${SLURM_ARRAY_TASK_ID}"
else
    echo "no array index: training all nine arms in this process"
    for i in 0 1 2 3 4 5 6 7 8; do
        echo; echo "===== arm ${i} ====="
        run_arm "$i"
    done
fi

echo
echo "Score every arm on the same held-out set with:"
echo "  bash pipelines/run_analyses.sh"
