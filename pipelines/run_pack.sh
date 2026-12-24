#!/bin/bash
#SBATCH --job-name=calfp_pack
#SBATCH --partition=GPU
#SBATCH --qos=gpu
#SBATCH --account=artemis_main
#SBATCH --gpus=a4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/pack_%j.log
# =============================================================================
#  Run several ablation arms CONCURRENTLY inside one GPU allocation.
#
#  With two GPUs, an array job runs at most two arms at a time whatever the
#  %N throttle says. If one arm does not saturate the card, packing two or
#  three arms onto the same GPU finishes the set sooner. If it does saturate
#  it, packing only makes each arm slower and gains nothing: measure first
#  (see MEASURE FIRST below) rather than assuming.
#
#    sbatch pipelines/run_pack.sh "0 1 2"                        class I, default paths
#    sbatch pipelines/run_pack.sh "0 1 2" TRAIN VAL OUTDIR FOLD  any split
#
#  Each arm writes its own log in logs/, so a failure is traceable to one arm.
#  CPU workers are divided between the packed arms; a dataloader starved of
#  workers is the usual reason packing disappoints.
#
#  MEASURE FIRST, while one arm is training:
#    srun --jobid <JOBID> --pty nvidia-smi \
#        --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 5
#  Utilisation near 100%  -> packing will not help; the card is the limit.
#  Utilisation below ~60% -> packing should help; memory decides how many.
#  Each arm needs its measured memory.used; keep the total under memory.total
#  with a margin, because a second process does not halve the first's need.
# =============================================================================
set -uo pipefail

if [ -n "${CALFP_REPO:-}" ]; then        REPO_ROOT="${CALFP_REPO}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ]; then REPO_ROOT="${SLURM_SUBMIT_DIR}"
else REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
for d in scripts calfp; do
    [ -d "${REPO_ROOT}/${d}" ] || { echo "Not the repository: ${REPO_ROOT} has no ${d}/."; exit 1; }
done
cd "${REPO_ROOT}"
mkdir -p logs

ARMS="${1:?give the arms to pack, e.g. \"0 1 2\"}"
TRAIN="${2:-data_calfp/mhci/train_fold0.csv}"
VAL="${3:-data_calfp/mhci/val_fold0.csv}"
OUT="${4:-params_ablation}"
FOLD="${5:-0}"

read -r -a ARM_LIST <<< "${ARMS}"
N="${#ARM_LIST[@]}"
[ "${N}" -ge 1 ] || { echo "no arms given"; exit 1; }

# Workers, not CPUs: this dataset does no per-sample work, so 0 is normally
# right and the CPU request stays small. On this account the CPU quota is what
# holds arms in the queue, so a big request here delays the whole set.
TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-4}"
PER="${CALFP_WORKERS:-0}"

echo "=============================================================="
echo " packing ${N} arm(s) onto one GPU: ${ARM_LIST[*]}"
echo " train : ${TRAIN}"
echo " out   : ${OUT}   fold ${FOLD}"
echo " cpus  : ${TOTAL_CPUS} for the job, ${PER} dataloader workers per arm"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "=============================================================="

declare -A PID_OF
for a in "${ARM_LIST[@]}"; do
    LOG="logs/pack_${SLURM_JOB_ID:-local}_arm${a}.log"
    echo "  arm ${a} -> ${LOG}"
    SLURM_ARRAY_TASK_ID="${a}" CALFP_WORKERS="${PER}" \
        bash "${REPO_ROOT}/run_ablation.sh" "${TRAIN}" "${VAL}" "${OUT}" "${FOLD}" \
        > "${LOG}" 2>&1 &
    PID_OF[$a]=$!
    # stagger the starts: simultaneous CUDA context creation and the first
    # epoch's allocation spike are where a packed job runs out of memory.
    sleep 20
done

echo
echo "all arms started; waiting"
FAILED=()
for a in "${ARM_LIST[@]}"; do
    if wait "${PID_OF[$a]}"; then
        echo "  arm ${a}: ok"
    else
        echo "  arm ${a}: FAILED (exit $?) - see logs/pack_${SLURM_JOB_ID:-local}_arm${a}.log"
        FAILED+=("${a}")
    fi
done

echo
if [ "${#FAILED[@]}" -eq 0 ]; then
    echo "all packed arms finished."
else
    echo "arms that failed: ${FAILED[*]}"
    echo "If a log ends in CUDA out of memory, pack fewer arms per job."
    exit 1
fi
