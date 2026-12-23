#!/bin/bash
#SBATCH --job-name=mgx-integrity-followup
#SBATCH --partition=sequana_gpu_dev
#SBATCH --account=treinamento
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
set -uo pipefail
: "${SLURM_JOB_ID:?SLURM job required}"
cd "${SLURM_SUBMIT_DIR:?}" || exit 1
runner="${1:?Specify the exact validation script path}"
summary="validation-results/followup-$SLURM_JOB_ID.txt"
mkdir -p validation-results
failed=0
for phase in optional-validation memory-validation heap-validation; do
    MGX_VALIDATION_JOB_SUFFIX="-$phase" bash "$runner" 4 "$phase"
    status=$?
    printf '%s %s\n' "$phase" "$status" >> "$summary"
    if (( status != 0 )); then
        failed=$((failed + 1))
    fi
done
(( failed == 0 ))
