#!/bin/bash
#SBATCH --account=treinamento
#SBATCH --partition=sequana_gpu_dev
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --no-requeue
#SBATCH --output=scale-telemetry-%j.log

set -eo pipefail
umask 077
source=${1:?expected isolated source directory}
evidence=${2:?expected output directory}
commit=${3:?expected source commit}
mode=${4:?expected pilot mode}
case "$mode" in
    scale8) nodes=2 ;;
    scale16) nodes=4 ;;
    telemetry|energy-window) nodes=1 ;;
    *) exit 2 ;;
esac
ranks=$((nodes * 4))
test "$SLURM_JOB_NUM_NODES" = "$nodes"
test "$SLURM_NTASKS" = "$ranks"

out="$evidence/job-$SLURM_JOB_ID"
mkdir "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/.exit.partial"; mv "$out/.exit.partial" "$out/exit-code"' EXIT
cd "$source"
test "$(cat .source-commit)" = "$commit"
sha256sum -c .source-sha256 > "$out/source-check.log"
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2024.02_sequana cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1 MGXBENCH_TRACE_PLACEMENT=1
module -t list > "$out/modules.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$out/job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$out/allocated-nodes.txt"
timeout 60 mpirun -np "$nodes" --map-by ppr:1:node --bind-to core bash -c '
    set -e
    inventory="$1/node-$(hostname -s)"
    mkdir "$inventory"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version --format=csv > "$inventory/gpus.csv"
    nvidia-smi topo -m > "$inventory/topology.txt"
' _ "$out" > "$out/inventory.log" 2>&1

build="$out/build"
{
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DMGXBENCH_USE_CUBLAS=ON -DMGXBENCH_ENABLE_NVTX=ON
    cmake --build "$build" --target mm_1d mm_2d --parallel 4
} > "$out/build.log" 2>&1
sha256sum "$build/mm_1d" "$build/mm_2d" > "$out/binaries.sha256"

if [[ $mode == energy-window ]]; then
    python3 - "$out" "${SLURM_MEM_PER_NODE:?expected host-memory allocation in MiB}" <<'PY'
import csv
import json
from pathlib import Path
import subprocess
import sys
from autotuning.memory import MIB, estimate_memory

output, host_budget = Path(sys.argv[1]), int(sys.argv[2]) * 0.90
free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.total,memory.free',
                                '--format=csv,noheader,nounits'], text=True)
devices = [tuple(map(int, row)) for row in csv.reader(free.splitlines())]
assert len(devices) == 4
device_budget = min(min(total * 0.90, available) for total, available in devices)
admission = {}
for mode in ('explicit', 'managed', 'unified'):
    modeled = estimate_memory(32768, 4, '1d', {'library': 'MMM'}, memory=mode,
                              compute_backend='cublas', gpus_per_node=4)
    hbm = (modeled.minimum_resident_bytes + modeled.application_workspace_bytes_per_gpu) / MIB + 512
    host = (modeled.host_pageable_peak_bytes_per_node + modeled.host_pinned_bytes_per_node) / MIB
    admission[mode] = {'gpu_budget_mib': device_budget, 'requested_gpu_mib': hbm,
                       'host_budget_mib': host_budget, 'requested_host_mib': host,
                       'admitted': hbm <= device_budget and host <= host_budget}
(output / 'memory-admission.json').write_text(json.dumps(admission, indent=2) + '\n')
if not all(item['admitted'] for item in admission.values()):
    raise SystemExit('Memory preflight rejected a near-capacity case')
PY
    timeout -k 10s 1100s python3 -m configuration.sample_gpu_telemetry "$build/mm_1d" "$out/telemetry" \
        --size 32768 --loops 2 --repeats 2 --measured-window > "$out/telemetry.log" 2>&1
    exit 0
fi

if [[ $mode == telemetry ]]; then
    failed=0
    if command -v nsys >/dev/null; then
        nsys --version > "$out/nsys-version.txt"
        export MGXBENCH_PROFILE_DIR="$out/nsys"
        if ! timeout -k 10s 140s mpirun -np 4 --map-by ppr:4:node --rank-by slot --bind-to core \
            -x MGXBENCH_PROFILE_DIR -x MGXBENCH_TRACE_PLACEMENT -x MGXBENCH_INNER_LOOPS=2 \
            bash tools/profile_rank.sh "$build/mm_1d" auto 4096 MMM --memory explicit --compute-backend cublas \
            > "$out/profile.log" 2>&1; then
            failed=1
        fi
    else
        printf 'Nsight Systems unavailable\n' > "$out/profile.log"
        failed=1
    fi
    if ! timeout -k 10s 400s python3 -m configuration.sample_gpu_telemetry "$build/mm_1d" "$out/telemetry"; then
        failed=1
    fi
    exit "$failed"
fi

launcher='--map-by ppr:4:node --rank-by slot --bind-to core -x MGXBENCH_TRACE_PLACEMENT'
printf 'layout,size,status\n' > "$out/cases.csv"
failed=0
for size in 4096 8192; do
    for layout in 1d 2d; do
        libraries=(MMM)
        grid=()
        if [[ $layout == 2d ]]; then
            libraries+=(CCC)
            grid=(--grid-rows "$nodes" --grid-cols 4 --summa-bk 256)
        fi
        output="$out/$layout/$size"
        mkdir -p "$output"
        if timeout -k 5s 100s python3 benchmark.py --decomposition "$layout" --size "$size" \
            --ranks "$ranks" --libraries "${libraries[@]}" --memory explicit --compute-backend cublas \
            --warmup 1 --repeats 2 --timeout 25 --build-dir "$build" --launcher-args="$launcher" \
            "${grid[@]}" --label "scale-pilot-$mode" --output "$output" > "$output/command.log" 2>&1 \
            && python3 configuration/validate_run.py "$output" "${libraries[@]}" >> "$output/command.log" 2>&1; then
            printf '%s,%s,PASS\n' "$layout" "$size" >> "$out/cases.csv"
        else
            printf '%s,%s,FAIL\n' "$layout" "$size" >> "$out/cases.csv"
            failed=1
        fi
    done
done
exit "$failed"
