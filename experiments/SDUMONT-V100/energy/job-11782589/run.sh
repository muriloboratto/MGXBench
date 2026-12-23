#!/bin/bash
set -eo pipefail
root=$1
cd "$SLURM_SUBMIT_DIR"
module load nvshmem/3.1.7_cuda-11.2_sequana
module load anaconda3/2020.07_sequana
module load cmake/3.30.3_sequana
export PYTHONPATH="$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MGXBENCH_TRACE_PLACEMENT=1
export NVSHMEM_DISABLE_GDRCOPY=1
sha256sum build/mm_1d "$root/sample_gpu_telemetry.py" autotuning/energy.py > "$root/checksums.sha256"
module list > "$root/modules.txt" 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$root/devices.csv"
printf '{"platform":"sdumont","job_id":"%s","node":"%s","gpu_model":"Tesla V100-SXM2-32GB"}\n' "$SLURM_JOB_ID" "$(hostname)" > "$root/allocation.json"
python3 -u "$root/sample_gpu_telemetry.py" "$PWD/build/mm_1d" "$root/telemetry" \
    --size 16384 --ranks 1 4 --libraries YYY NNN --memories explicit --warmups 1 \
    --loops 12 --repeats 3 --measured-window
