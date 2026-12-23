#!/bin/bash
set -eo pipefail

source_root=${1:?Expected source snapshot}
campaign=${2:?Expected campaign directory}
stage=${3:?Expected predictive stage}
ranks=${4:?Expected GPU count}
shift 4

source "${MGX_CAMPAIGN_ENV_SCRIPT:-$source_root/slurm/jupiter/campaign_environment.sh}"
export NVSHMEM_SYMMETRIC_SIZE=${MGX_JUPITER_PREDICTIVE_HEAP:-32G}
unset MGXBENCH_PREFLIGHT_ONLY MGXBENCH_ALLOW_OVERSUBSCRIPTION

for decomposition in 1d 2d; do
    if [[ $stage != calibrate && $decomposition == 2d ]]; then
        break
    fi
    python3 -u "$source_root/slurm/jupiter/jupiter_predictive.py" "$stage" \
        --campaign "$campaign/predictive" --project-root "$source_root" --build-dir "$campaign/build" \
        --ranks "$ranks" --decomposition "$decomposition" "$@"
done
