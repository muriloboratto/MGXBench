#!/bin/bash
set -eo pipefail
study=$1
cd "$study/source"
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2020.07_sequana cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1 OMP_NUM_THREADS=1
status=0
for category in memory energy; do
    base="$study/$category/job-$SLURM_JOB_ID"
    mkdir -p "$base"
    printf '{"platform":"sdumont","job_id":"%s","nodes":%s,"ranks":%s,"node_list":"%s","gpu_model":"Tesla V100-SXM2-32GB"}\n' \
        "$SLURM_JOB_ID" "$SLURM_JOB_NUM_NODES" "$SLURM_NTASKS" "$SLURM_JOB_NODELIST" > "$base/allocation.json"
    echo "Sampling $category with $SLURM_NTASKS GPUs"
    if [[ $category == memory ]]; then
        python3 -u -m configuration.sample_multinode_gpu_telemetry "$base/telemetry" build/mm_1d \
            --size 8192 --loops 4 --repeats 1 --libraries MMM --memories explicit managed unified --memory-only || status=1
    else
        python3 -u -m configuration.sample_multinode_gpu_telemetry "$base/telemetry" build/mm_1d \
            --size 16384 --loops 24 --repeats 2 --libraries YYY NNN || status=1
    fi
done
exit "$status"
