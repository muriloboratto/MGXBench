#!/bin/bash
#SBATCH --job-name=mgx-topology-inter-node
#SBATCH --account=treinamento
#SBATCH --partition=sequana_gpu_dev
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --time=00:10:00
#SBATCH --output=topology-inter-node-%j.log

set -eo pipefail
source_dir=${1:?expected an isolated, versioned source directory}
evidence_root=${2:?expected a campaign directory}
expected_commit=${3:?expected a source commit}
mode=${4:-mpi}
case "$mode" in
    mpi|mpi-pairs|mpi-gemm|nccl|nvshmem) ;;
    *) printf 'Unknown probe mode: %s\n' "$mode" >&2; exit 2 ;;
esac
if [[ ${SLURM_JOB_NUM_NODES:-} != 2 ]]; then
    echo 'Run in the requested two-node Slurm allocation.' >&2
    exit 2
fi

out="$evidence_root/job-$SLURM_JOB_ID"
mkdir "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/.exit.partial"; mv "$out/.exit.partial" "$out/exit-code"' EXIT

cd "$source_dir"
test "$(cat .source-commit)" = "$expected_commit"
sha256sum -c .source-sha256 > "$out/source-validation.log"
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2024.02_sequana cmake/3.30.3_sequana
module -t list > "$out/modules.txt" 2>&1
scontrol show job "$SLURM_JOB_ID" > "$out/job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$out/allocated-nodes.txt"
nvcc --version > "$out/cuda.txt"
mpirun --version > "$out/mpi.txt"
ompi_info --parsable --all > "$out/ompi-info.txt"

timeout 60 mpirun -np 2 --map-by ppr:1:node --bind-to core bash -c '
    set -e
    node_dir="$1/node-$(hostname -s)"
    mkdir "$node_dir"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version,compute_cap --format=csv > "$node_dir/gpus.csv"
    nvidia-smi topo -m > "$node_dir/topology.txt"
    (command -v ibv_devinfo >/dev/null && ibv_devinfo) > "$node_dir/fabric.txt" 2>&1 || true
' _ "$out" > "$out/inventory.log" 2>&1

probe=experiments/mpi_bcast_probe.c
flags=(-std=c99 -O2 -Wall -Wextra -Werror)
launcher=(mpirun -np 4 --map-by ppr:2:node --rank-by slot --bind-to core --report-bindings -x MGX_PROBE_REQUIRE_SPLIT_AXES)
sizes=(64 8192 262144 1048576 4194304 8388608)
export MGX_PROBE_REQUIRE_SPLIT_AXES=1
cuda_root=${CUDA_HOME:-${CUDA_PATH:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}}

if [[ $mode == nccl || $mode == nvshmem ]]; then
    if [[ $mode == nccl ]]; then
        transport_root=${NCCL_HOME:-${NCCL_ROOT:?NCCL module root is required}}
        variant=MGX_NCCL_PROBE
        library=nccl
    else
        transport_root=${NVSHMEM_HOME:-${NVSHMEM_ROOT:?NVSHMEM module root is required}}
        export NVSHMEM_DISABLE_GDRCOPY=1
        launcher+=(-x NVSHMEM_DISABLE_GDRCOPY)
    fi
    printf 'mode=%s\ntransport_root=%s\ncuda_root=%s\n' "$mode" "$transport_root" "$cuda_root" > "$out/transport.txt"
    if [[ $mode == nccl ]]; then
        mpicxx -std=c++17 -O2 -Wall -DOMPI_SKIP_MPICXX -DMGX_CUDA_AWARE_PROBE -D"$variant" \
            -I"$cuda_root/include" -I"$transport_root/include" -x c++ "$probe" -x none \
            -L"$cuda_root/lib64" -L"$transport_root/lib" -L"$transport_root/lib64" \
            -Wl,-rpath,"$cuda_root/lib64:$transport_root/lib:$transport_root/lib64" \
            -l"$library" -lcudart -o "$out/$mode-probe" > "$out/$mode-build.log" 2>&1
    else
        {
            cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_CUDA_ARCHITECTURES=70 -DMGXBENCH_BUILD_NVSHMEM_PROBE=ON
            cmake --build "$out/build" --target nvshmem_probe --parallel 4
            cp "$out/build/nvshmem_probe" "$out/$mode-probe"
        } > "$out/$mode-build.log" 2>&1
    fi
    ldd "$out/$mode-probe" > "$out/$mode-linked.txt"
    sha256sum "$out/$mode-probe" > "$out/probe-binaries.sha256"
    timeout 180 "${launcher[@]}" "$out/$mode-probe" 2 5 20 "${sizes[@]}" \
        > "$out/$mode.csv" 2> "$out/$mode-protocol.log"
    exit 0
fi

if [[ $mode == mpi-gemm || $mode == mpi-pairs ]]; then
    flags+=(-DMGX_MPI_PAIR_PROBE)
fi
mpicc "${flags[@]}" "$probe" -o "$out/host-probe" > "$out/host-build.log" 2>&1
timeout 120 "${launcher[@]}" "$out/host-probe" 2 5 20 "${sizes[@]}" > "$out/host.csv" 2> "$out/host-protocol.log"

if ! grep -q ':param:mpi_built_with_cuda_support:value:true$' "$out/ompi-info.txt"; then
    echo 'Open MPI does not report CUDA buffer support. Host probe evidence was retained.' >&2
    exit 3
fi
mpicc "${flags[@]}" -DMGX_CUDA_AWARE_PROBE -I"$cuda_root/include" -L"$cuda_root/lib64" \
    -Wl,-rpath,"$cuda_root/lib64" "$probe" -lcudart -o "$out/cuda-probe" > "$out/cuda-build.log" 2>&1
ldd "$out/cuda-probe" > "$out/cuda-linked.txt"
sha256sum "$out/host-probe" "$out/cuda-probe" > "$out/probe-binaries.sha256"
timeout 120 "${launcher[@]}" "$out/cuda-probe" 2 5 20 "${sizes[@]}" > "$out/cuda.csv" 2> "$out/cuda-protocol.log"

if [[ $mode == mpi-gemm ]]; then
    build="$out/build"
    {
        cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
            -DMGXBENCH_USE_CUBLAS=ON -DMGXBENCH_ENABLE_NVTX=ON
        cmake --build "$build" --target mm_2d --parallel 4
    } > "$out/gemm-build.log" 2>&1
    sha256sum "$build/mm_2d" > "$out/gemm-binary.sha256"

    export MGXBENCH_TRACE_PLACEMENT=1
    common=(--decomposition 2d --build-dir "$build" --ranks 4 --grid-rows 2 --grid-cols 2
            --memory explicit --compute-backend cublas --warmup 1 --repeats 3
            --launcher-args='--map-by ppr:2:node --rank-by slot --bind-to core -x MGXBENCH_TRACE_PLACEMENT')
    mkdir "$out/models"
    timeout -k 10s 420s python3 -m autotuning.predictive calibrate "${common[@]}" \
        --sizes 1024 1536 2048 4096 5120 6144 --bks 256 --libraries MMM CCC \
        --output "$out/train" --model "$out/models/2d.json" > "$out/gemm-train.log" 2>&1
    sha256sum "$out/models/2d.json" > "$out/frozen-model.sha256"
    for size in 3072 8192; do
        observed="$out/heldout/$size"
        mkdir -p "$observed"
        timeout -k 5s 95s python3 benchmark.py "${common[@]}" --size "$size" --summa-bk 256 \
            --libraries MMM CCC --timeout 25 --label two-node-heldout --output "$observed" \
            > "$observed/command.log" 2>&1
        python3 configuration/validate_run.py "$observed" MMM CCC >> "$observed/command.log" 2>&1
    done
    sha256sum -c "$out/frozen-model.sha256" > "$out/frozen-model-check.log"
fi
