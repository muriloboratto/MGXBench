#!/bin/bash
set -eo pipefail
study=$1
ranks=$SLURM_NTASKS
cd "$2"
module load nvshmem/3.1.7_cuda-11.2_sequana
module load anaconda3/2020.07_sequana
module load cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1 NVSHMEM_SYMMETRIC_SIZE=1G
export MGX_STUDY="$study" MGX_RANKS="$ranks"
folder="$study/job-$SLURM_JOB_ID"
mkdir "$folder"
export MGX_JOB_FOLDER="$folder"
python3 - <<'PY'
import json
import os
from pathlib import Path
from autotuning.predictive import fingerprint, _signed_calibration, compatible_signature

ranks = int(os.environ['MGX_RANKS'])
study = Path(os.environ['MGX_STUDY'])
folder = Path(os.environ['MGX_JOB_FOLDER'])
model = json.loads((study / f'calibration-{ranks}.json').read_text())
stored = model['signature']
actual = fingerprint(Path.cwd(), '2d', ranks)
signed = _signed_calibration(actual, stored['measurement_protocol'])
(folder / 'observed-signature.json').write_text(json.dumps(signed, indent=2) + '\n')
if not compatible_signature(stored, signed):
    differing = sorted(k for k in set(stored) | set(signed) if k != 'id' and stored.get(k) != signed.get(k))
    raise SystemExit('Calibration signature mismatch: ' + ', '.join(differing))
metadata = dict(platform='sdumont', allocation_id=os.environ['SLURM_JOB_ID'],
                calibration_signature_id=stored['id'], rank_placement=actual['rank_placement'])
(folder / 'environment-input.json').write_text(json.dumps(metadata, indent=2) + '\n')
PY
rows=$((ranks / 4))
for lib in MMM YYY CCC XXX NNN WWW SSS; do
    echo "Holdout N=3328, ranks=$ranks, library=$lib"
    python3 -u benchmark.py --decomposition 2d --ranks "$ranks" --size 3328 \
        --libraries "$lib" --compute-backend cublas --memory explicit \
        --grid-rows "$rows" --grid-cols 4 --summa-bk 256 --warmup 1 --repeats 2 \
        --launcher mpirun --launcher-args='--map-by ppr:4:node --rank-by slot --bind-to core' \
        --environment "$folder/environment-input.json" --label studio-independent-validation \
        --timeout 90 --output "$folder/$lib"
    python3 configuration/validate_run.py "$folder/$lib" "$lib"
done
