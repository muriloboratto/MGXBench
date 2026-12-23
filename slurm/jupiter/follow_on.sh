#!/bin/bash
# Submit the remaining campaign using known bootstrap and calibration job IDs.
set -euo pipefail
root=${1:?Expected campaign directory}
smoke=${2?Pass a build/smoke job ID, or an empty string after the smoke test passed}
calibrate4=${3:?Expected 4-GPU calibration job ID}
source_root="$root/source"
ledger=${MGX_CAMPAIGN_LEDGER:-"$root/jobs.tsv"}
platform=${MGX_CAMPAIGN_PLATFORM:-jupiter}
account=${MGX_CAMPAIGN_ACCOUNT:-mgx}
partition=${MGX_CAMPAIGN_PARTITION:-booster}
job_prefix=mgx-jup
ucx_time=03:30:00
if [[ $platform == jureca ]]; then
    job_prefix=mgx-jureca
    ucx_time=10:00:00
fi
[[ -z $smoke || $smoke =~ ^[0-9]+$ ]] || exit 2
[[ $calibrate4 =~ ^[0-9]+$ ]] || exit 2

# Serialize submissions and keep the Slurm ticket for each stage across restarts.
exec 9>"$root/follow-on.lock"
flock -n 9
touch "$ledger"
submit() {
    local phase=$1 ranks=$2 wall=$3 dependency=$4 script=$5 job per_node nodes
    shift 5
    job=$(awk -F '\t' -v stage="$phase" '$1 == stage {print $2; exit}' "$ledger")
    if [[ -n $job ]]; then
        printf '%s\n' "$job"
        return
    fi
    per_node=$(( ranks < 4 ? ranks : 4 ))
    nodes=$(( (ranks + 3) / 4 ))
    local dependencies=()
    if [[ -n $dependency ]]; then
        dependencies=(--kill-on-invalid-dep=yes --dependency="afterok:$dependency")
    fi
    job=$(sbatch --parsable --partition="$partition" --account="$account" \
          --nodes="$nodes" --ntasks="$ranks" --ntasks-per-node="$per_node" --gres="gpu:$per_node" \
          --gpus-per-task=1 --cpus-per-task=8 --time="$wall" "${dependencies[@]}" \
          --job-name="$job_prefix-$phase" --chdir="$root" \
          --output="$root/logs/$phase-%j.out" --error="$root/logs/$phase-%j.err" \
          "$source_root/slurm/jupiter/$script" "$source_root" "$root" "$@")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || exit 2
    printf '%s\t%s\n' "$phase" "$job" >> "$ledger"
    printf '%s\n' "$job"
}

calibrate1=$(submit calibrate-1 1 03:00:00 "$smoke" predictive_job.sh calibrate 1)
calibrate8=$(submit calibrate-8 8 03:00:00 "$smoke" predictive_job.sh calibrate 8)
calibrate16=$(submit calibrate-16 16 03:00:00 "$smoke" predictive_job.sh calibrate 16)
submit predict 4 00:25:00 "$calibrate4" predictive_job.sh predict 4
submit validate 4 02:00:00 "$calibrate4" predictive_job.sh validate 4
submit ground-truth 4 02:30:00 "$calibrate4" predictive_job.sh ground-truth 4
feedback=$(submit feedback 4 01:30:00 "$calibrate4" predictive_job.sh feedback 4)
submit feedback-check 4 01:30:00 "$feedback" predictive_job.sh feedback-check 4 --feedback-allocation "$feedback"
submit objectives 16 00:35:00 "$calibrate1:$calibrate4:$calibrate8:$calibrate16" predictive_job.sh objectives 16
energy1=$(submit energy-1 1 03:30:00 "$calibrate1" evidence_job.sh energy)
energy4=$(submit energy-4 4 03:30:00 "$calibrate4" evidence_job.sh energy)
submit measured-objectives 4 00:30:00 "$energy1:$energy4" evidence_job.sh measured-objectives "$energy1" "$energy4"
submit topology-4 4 02:30:00 "$calibrate4" evidence_job.sh topology
submit ucx-16 16 "$ucx_time" "$smoke" evidence_job.sh ucx
