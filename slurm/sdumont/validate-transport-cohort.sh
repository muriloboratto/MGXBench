#!/bin/bash
#SBATCH --account=treinamento
#SBATCH --partition=sequana_gpu_dev
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=12
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=transport-cohort-%j.log

set -eo pipefail
umask 077
source=${1:?expected source directory}
campaign=${2:?expected campaign directory}
commit=${3:?expected source commit}
test "$SLURM_JOB_NUM_NODES" = 2
test "$SLURM_NTASKS" = 4
out="$campaign/job-$SLURM_JOB_ID"
mkdir "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/.exit.partial"; mv "$out/.exit.partial" "$out/exit-code"' EXIT
printf 'mode,status\n' > "$out/cases.csv"
failed=0
for mode in mpi-pairs nccl nvshmem; do
    mkdir "$out/$mode"
    if bash "$source/slurm/sdumont/validate-topology-inter-node.sh" "$source" "$out/$mode" "$commit" "$mode" \
        > "$out/$mode/runner.log" 2>&1; then
        printf '%s,PASS\n' "$mode" >> "$out/cases.csv"
    else
        printf '%s,FAIL\n' "$mode" >> "$out/cases.csv"
        failed=1
    fi
done
exit "$failed"
