#!/bin/bash
set -eo pipefail
study=$1
cd "$2"
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2020.07_sequana cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1 OMP_NUM_THREADS=1
ranks=$SLURM_NTASKS
local_ranks=$(( ranks / SLURM_JOB_NUM_NODES ))
out="$study/scaling/job-$SLURM_JOB_ID"
mkdir -p "$out"
printf '{"platform":"sdumont","scaling_campaign":"sdumont-v100-fp64-20261214","allocation_id":"%s"}\n' "$SLURM_JOB_ID" > "$out/environment-input.json"
for mode in strong weak; do
    for decomposition in 1d 2d; do
        if [[ $mode == strong ]]; then
            size=8192
            label=sdumont-v100-fp64-20261214
        else
            size=$(python3 -c 'import sys; from configuration.run_campaign import weak_scaling_size; print(weak_scaling_size(4096, int(sys.argv[1]), sys.argv[2])[1])' "$ranks" "$decomposition")
            label=weak:sdumont-v100-fp64-20261214
        fi
        python3 -u benchmark.py --decomposition "$decomposition" --ranks "$ranks" --size "$size" \
            --libraries CCC NNN --compute-backend cublas --memory explicit \
            --warmup 1 --repeats 3 --timeout 70 --launcher mpirun \
            --launcher-args="--map-by ppr:${local_ranks}:node --rank-by slot --bind-to core" \
            --environment "$out/environment-input.json" --label "$label" \
            --output "$out/$mode/$decomposition"
        python3 configuration/validate_run.py "$out/$mode/$decomposition" CCC NNN
    done
done
