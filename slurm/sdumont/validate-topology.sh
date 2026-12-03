#!/bin/bash
#SBATCH --job-name=mgx-v100-topology
#SBATCH --account=treinamento
#SBATCH --partition=sequana_gpu_dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:05:00
#SBATCH --output=mgx-topology-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
validation=${1:?Pass the evidence directory from the four-GPU validation job}
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2020.07_sequana cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1
model="$validation/models/sdumont/v100/4gpus/2d-explicit.json"
mkdir -p results/sdumont-validation
out=$(mktemp -d "$PWD/results/sdumont-validation/${SLURM_JOB_ID}.XXXXXXXX")
printf 'Evidence directory: %s\n' "$out"
scontrol show job "$SLURM_JOB_ID" > "$out/job.txt"
module -t list > "$out/modules.txt" 2>&1
nvidia-smi topo -m > "$out/topology.txt"
benchmark_protocol=(--warmup 1 --repeats 3 --warmup-mode external --inner-loops 1 --device-map local --launcher mpirun)

mpicc -std=c99 -O2 experiments/mpi_bcast_probe.c -o "$out/mpi_bcast_probe"
mpirun -np 4 "$out/mpi_bcast_probe" 2 5 20 > "$out/mpi-bcast.csv" 2> "$out/mpi-bcast-protocol.log"
source="Santos Dumont Slurm $SLURM_JOB_ID, 2x2 host MPI_Bcast, mpi-bcast.csv and mpi-bcast-protocol.log"
python3 experiments/mpi_topology_metrics.py "$out/mpi-bcast.csv" "$model" "$out/topology-metrics.json" \
    --source "$source"
python3 experiments/mpi_topology_metrics.py "$out/mpi-bcast.csv" "$model" "$out/topology.json" \
    --schema-version 2 --source "$source"

python3 benchmark.py --decomposition 2d --ranks 4 --libraries MMM --size 5120 \
    --grid-rows 2 --grid-cols 2 --memory explicit --compute-backend cublas \
    --prediction-model topology --topology-metrics "$out/topology.json" --auto-model "$model" \
    --build-dir "$validation/build" "${benchmark_protocol[@]}" --auto-validate --output "$out"

managed=(
    --decomposition 1d --ranks 4 --libraries MMM --size 5120 --memory managed
    --compute-backend cublas --build-dir "$validation/build" --gpu-memory-mib 512
    "${benchmark_protocol[@]}"
    --auto-model "$validation/models/sdumont/v100/4gpus/1d-managed.json"
    --max-host-memory-mib 4096 --output "$out/budget"
)
if python3 benchmark.py "${managed[@]}" > "$out/budget-rejected.log" 2>&1; then
    echo 'Managed candidate should exceed the configured HBM budget' >&2
    exit 1
fi
grep -F 'HBM' "$out/budget-rejected.log"
python3 benchmark.py "${managed[@]}" --allow-oversubscription

if [[ ${MGXBENCH_CAPTURE_PROFILE:-1} == 1 ]]; then
    export MGXBENCH_PROFILE_DIR="$out/nsys-1d"
    timeout 120 mpirun -np 4 bash tools/profile_rank.sh "$validation/build/mm_1d" auto 4096 MMM \
        --memory explicit --compute-backend cublas
fi
