#!/usr/bin/env bash
# Run from a Booster Slurm allocation with the campaign modules already loaded.
set -euo pipefail

usage() {
    echo "Usage: bash slurm/jupiter/jupiter_evidence.sh energy|topology|ucx CAMPAIGN_ROOT [MODEL_1D [MODEL_2D]]" >&2
    exit 2
}

[[ $# -ge 2 && $# -le 4 ]] || usage
mode="$1"
case "$mode" in
    energy|topology|ucx) ;;
    *) usage ;;
esac
campaign_root="$(realpath "$2")"
model="${3:-}"
summa_model="${4:-}"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Expected a Slurm compute allocation" >&2; exit 2; }
platform=${MGX_CAMPAIGN_PLATFORM:-jupiter}
case "$platform:$campaign_root" in
    jupiter:/e/scratch/mgx/*|jureca:/p/scratch/paj2636/*) ;;
    *) echo "Unexpected scratch directory for $platform: $campaign_root" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MGXBENCH_MEMORY_PREFLIGHT=off
export UCX_TLS="${UCX_TLS:-^cma}"
export NVSHMEM_SYMMETRIC_SIZE="${NVSHMEM_SYMMETRIC_SIZE:-${MGX_JUPITER_PREDICTIVE_HEAP:-32G}}"
unset MGXBENCH_PREFLIGHT_ONLY MGXBENCH_ALLOW_OVERSUBSCRIPTION
python="${JUPITER_PYTHON:-python3}"
build_dir="${JUPITER_BUILD_DIR:-build}"
launcher_args="${JUPITER_LAUNCHER_ARGS:---mpi=pspmix}"
read -r -a launcher_flags <<< "$launcher_args"
ranks="${SLURM_NTASKS:?}"
nodes="${SLURM_JOB_NUM_NODES:?}"

case "$mode:$ranks:$nodes" in
    energy:1:1|energy:4:1|topology:4:1|ucx:16:4) ;;
    *) echo "Unexpected Slurm allocation for $mode: $ranks ranks on $nodes nodes" >&2; exit 2 ;;
esac
[[ -x "$build_dir/mm_1d" ]] || { echo "Missing $build_dir/mm_1d" >&2; exit 2; }
job="$campaign_root/$mode/job-$SLURM_JOB_ID"
mkdir -p "$campaign_root/$mode"
mkdir "$job"
printf '{"platform":"%s","job_id":"%s","ranks":%s,"nodes":%s,"policy":"off"}\n' \
       "$platform" "$SLURM_JOB_ID" "$ranks" "$nodes" > "$job/allocation.json"
nvidia-smi topo -m > "$job/gpu-topology.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,driver_version --format=csv > "$job/gpu-inventory.csv"
printf '%s\n' "${LOADEDMODULES:-unset}" > "$job/modules.txt"
printf 'launcher=srun %s\nUCX_TLS=%s\nNVSHMEM_SYMMETRIC_SIZE=%s\n' \
       "$launcher_args" "$UCX_TLS" "$NVSHMEM_SYMMETRIC_SIZE" > "$job/protocol.txt"
printf '{"platform":"%s","campaign":"%s-evidence-%s","allocation_id":"%s-%s"}\n' \
       "$platform" "$platform" "$mode" "$platform" "$SLURM_JOB_ID" > "$job/environment.json"
benchmark=("$python" -u benchmark.py --memory-preflight off --build-dir "$build_dir" --environment "$job/environment.json"
           --launcher srun "--launcher-args=$launcher_args" --device-map local --memory explicit --compute-backend cublas
           --decomposition 1d --ranks "$ranks" --warmup 2 --repeats 10 --label "$platform-evidence-$mode")

case "$mode" in
    energy)
        if ! "$python" -m configuration.sample_gpu_telemetry "$build_dir/mm_1d" "$job/telemetry" --size 32768 \
            --ranks "$ranks" --libraries MMM YYY CCC XXX NNN WWW SSS --memories explicit \
            --loops "${JUPITER_ENERGY_LOOPS:-12}" --warmups 2 --repeats "${JUPITER_ENERGY_REPEATS:-3}" \
            --measured-window --launcher srun "--launcher-args=$launcher_args" --memory-preflight off; then
            echo "At least one candidate did not yield complete telemetry; raw failures are preserved." >&2
        fi
        [[ -s "$job/telemetry/summary.json" ]] || { echo "No telemetry summary was produced" >&2; exit 2; }
        if [[ -n "$model" ]]; then
            "$python" -m slurm.jupiter.campaign_evidence energy "$job" "$model" --build-dir "$build_dir"
        else
            echo "Allocation energy is available. Supply a matching signed model to export autotuner power inputs."
        fi
        ;;
    topology)
        [[ -n "$model" && -r "$model" ]] || { echo "Pass the matching signed one-node 4-GPU 1D model" >&2; exit 2; }
        cuda_root="${CUDA_HOME:-${CUDA_ROOT:-${EBROOTCUDA:-}}}"
        if [[ -z "$cuda_root" ]]; then
            cuda_root="$(dirname "$(dirname "$(command -v nvcc)")")"
        fi
        cuda_lib="$cuda_root/lib64"
        [[ -d "$cuda_lib" ]] || cuda_lib="$cuda_root/targets/$(uname -m)-linux/lib"
        [[ -d "$cuda_lib" ]] || { echo "Unable to find CUDA runtime library" >&2; exit 2; }
        mpicc -O2 experiments/mpi_bcast_probe.c -o "$job/mpi-bcast-host"
        mpicc -O2 -DMGX_CUDA_AWARE_PROBE -I"$cuda_root/include" experiments/mpi_bcast_probe.c \
              -L"$cuda_lib" -Wl,-rpath,"$cuda_lib" -lcudart -o "$job/mpi-bcast-device"
        for transport in host device; do
            srun --ntasks "$ranks" "${launcher_flags[@]}" "$job/mpi-bcast-$transport" 4 5 20 \
                 > "$job/topology-1d-$transport.csv" 2> "$job/topology-1d-$transport.log"
            if [[ -n "$summa_model" ]]; then
                srun --ntasks "$ranks" "${launcher_flags[@]}" "$job/mpi-bcast-$transport" 2 5 20 \
                     > "$job/topology-2d-$transport.csv" 2> "$job/topology-2d-$transport.log"
            fi
        done
        topology_flags=()
        if [[ -n "$summa_model" ]]; then
            topology_flags=(--summa-model "$summa_model")
        fi
        "$python" -m slurm.jupiter.campaign_evidence topology "$job" "$model" --build-dir "$build_dir" "${topology_flags[@]}"
        for size in 16384 32768; do
            "${benchmark[@]}" --size "$size" --libraries MMM CCC --output "$job/holdout/1d/$size" \
                > "$job/holdout-$size.log" 2>&1
        done
        if [[ -n "$summa_model" ]]; then
            "${benchmark[@]}" --decomposition 2d --grid-rows 2 --grid-cols 2 --size 16384 \
                --libraries MMM CCC --warmup 1 --repeats 3 --output "$job/holdout/2d/16384" \
                > "$job/holdout-summa-16384.log" 2>&1
        fi
        tar -czf "$job/calibration-reports.tar.gz" -C "$job" holdout
        "$python" -m slurm.jupiter.campaign_evidence compare "$job" "$model" --build-dir "$build_dir"
        ;;
    ucx)
        # The UCX PML belongs to MPI paths. Keep NCCL/NVSHMEM out of this attribution.
        command -v ucx_info >/dev/null
        ucx_info -v > "$job/ucx-version.txt"
        ucx_info -f > "$job/ucx-config.txt"
        ucx_info -d > "$job/ucx-devices.txt"
        for key in UCX_MAX_RNDV_RAILS UCX_PROTO_ENABLE; do
            grep -q "^${key}=" "$job/ucx-config.txt" || { echo "Loaded UCX does not expose $key" >&2; exit 2; }
        done
        transport_default="$UCX_TLS"
        transport_alternate="${JUPITER_UCX_TLS_ALTERNATE:-^cma,cuda_ipc}"
        if [[ "$transport_default" == "$transport_alternate" ]]; then
            echo "Set distinct baseline and alternate UCX transport filters" >&2
            exit 2
        fi
        export OMPI_MCA_pml=ucx
        scenarios=(baseline alternate rails2 protocol-v1 joint)
        configure() {
            case "$1" in
                baseline)      tls="$transport_default";   rails=1; proto=y ;;
                alternate)     tls="$transport_alternate"; rails=1; proto=y ;;
                rails2)        tls="$transport_default";   rails=2; proto=y ;;
                protocol-v1)   tls="$transport_default";   rails=1; proto=n ;;
                joint)         tls="$transport_alternate"; rails=2; proto=n ;;
            esac
        }
        printf 'condition,tls,max_rndv_rails,protocol_v2\n' > "$job/design.csv"
        for scenario in "${scenarios[@]}"; do
            configure "$scenario"
            printf '%s,"%s",%s,%s\n' "$scenario" "$tls" "$rails" "$proto" >> "$job/design.csv"
        done
        for block in 1 2; do
            # Reverse the order in the second block to reduce ordering bias.
            for offset in "${!scenarios[@]}"; do
                index="$offset"
                if [[ $block == 2 ]]; then index=$(("${#scenarios[@]}" - offset - 1)); fi
                scenario="${scenarios[$index]}"
                configure "$scenario"
                export UCX_TLS="$tls" UCX_MAX_RNDV_RAILS="$rails" UCX_PROTO_ENABLE="$proto"
                label="block-$block-$scenario"
                ucx_info -c > "$job/$label-config.txt"
                if ! UCX_LOG_LEVEL=info "${benchmark[@]}" --size 4096 --libraries CCC --warmup 0 --repeats 1 \
                       --timeout 90 --output "$job/$label-probe" > "$job/$label-probe.log" 2>&1; then
                    echo "$label could not launch a usable transport probe" >&2
                    continue
                fi
                if ! UCX_LOG_LEVEL=warn "${benchmark[@]}" --size 32768 --libraries CCC XXX --repeats 5 \
                       --output "$job/$label" > "$job/$label.log" 2>&1; then
                    echo "$label has incomplete benchmark data" >&2
                fi
            done
        done
        "$python" -m slurm.jupiter.campaign_evidence ucx "$job"
        ;;
esac
