#!/bin/bash
set -eo pipefail
source_root=${1:?Expected source snapshot}
campaign=${2:?Expected campaign directory}
mode=${3:?Expected collection mode}
source "${MGX_CAMPAIGN_ENV_SCRIPT:-$source_root/slurm/jupiter/campaign_environment.sh}"
export JUPITER_BUILD_DIR="$campaign/build"
cd "$source_root"
case "$mode" in
    energy)
        exec bash slurm/jupiter/jupiter_evidence.sh energy "$campaign" \
            "$campaign/predictive/models/1d-${SLURM_NTASKS}gpu.json" ;;
    topology)
        exec bash slurm/jupiter/jupiter_evidence.sh topology "$campaign" \
            "$campaign/predictive/models/1d-4gpu.json" "$campaign/predictive/models/2d-4gpu.json" ;;
    ucx)
        exec bash slurm/jupiter/jupiter_evidence.sh ucx "$campaign" ;;
    measured-objectives)
        shift 3
        exec python3 -u slurm/jupiter/measured_objectives.py "$campaign" "$@" ;;
    *)
        echo "Unsupported evidence mode: $mode" >&2
        exit 2 ;;
esac
