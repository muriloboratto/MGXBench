# MGXBench JUPITER campaign

The campaign uses FP64 GEMM on JUPITER Booster under account `mgx`. Its source snapshot, build, raw results and Slurm logs live in `/e/scratch/mgx/mgxbench-jupiter-20261212.mO9GR491`. Raw reports carry the `jupiter` platform marker and `--memory-preflight off`. The benchmark's native capacity and resource checks continue to run.

## Baseline

The manifest contains 4,032 configurations across 1, 4, 8, 16, 32 and 64 GPUs, 1D Row-Block and 2D SUMMA, the seven strategies, CUDA and cuBLAS, and explicit, managed and unified memory. The full size sequence is 4,096, 8,192, 16,384, 32,768, 65,536, 131,072, 262,144 and 524,288. The eight-size list appears in the extended setup and consolidated table of the source prompt. Each allocation uses one MPI rank per GPU and up to four GPUs per node. The baseline uses one external warmup and one timed repetition. Native capacity refusals and timeouts are recorded with their real outcomes.

## Stages and Slurm job IDs

| Stage | Job |
| --- | --- |
| GH200 build and single-GPU smoke test | 3212744 |
| Four-GPU baseline pilot | 3212767 |
| Calibration at 1, 4, 8 and 16 GPUs | 3212851, 3212786, 3212852, 3212853 |
| EXP-02/03 forecasts and EXP-04/05 independent validation | 3212854, 3212855 |
| EXP-06 ground truth | 3212856 |
| EXP-07 feedback and separate held-out check | 3212857, 3212858 |
| EXP-08/09/10/12 time, GPU-seconds, Pareto and estimated GPU energy | 3212859 |
| EXP-11 measured power at 1 and 4 GPUs and measured-power optimization | 3212860, 3212861, 3212862 |
| EXP-13/14 measured topology and independent comparison | 3212863 |
| EXP-18 controlled UCX experiment for supported MPI strategies | 3212864 |

The baseline controller waits for all six cases in the four-GPU pilot to validate. It submits the remaining configurations in resumable batches as scheduler capacity becomes available. The resource objective scripts use the signed 1D/2D cuBLAS explicit calibration models and a comparable distributed output. The archived slide examples retain their original illustrative classification. Energy measurements cover an allocation with a common measurement clock. The separate 500 W scenario is an estimate.

Predictive calibration uses six sizes, seven strategies, two external warmups and ten timed repetitions. The validation, ground truth and feedback stages use fresh allocations. The feedback evaluation measures a separate size. The topology comparison withholds the requested target size from its fit and validates against independently run benchmarks.

## Review and synchronize

Use `squeue --me`, `sacct -X -j JOB` and the campaign's `jobs.tsv` to see the actual Slurm states. Run the following from the local MGXBench workspace after opening a persistent SSH control connection.

```bash
python3 slurm/jupiter/sync_campaign.py /e/scratch/mgx/mgxbench-jupiter-20261212.mO9GR491 \
    --socket "/tmp/mgx-jupiter-${UID}.sock"
python3 slurm/jupiter/compare_platforms.py /tmp/mgx-jupiter-cross-platform-audit.json
```

The sync verifies benchmark metadata before importing raw reports. Open **JUPITER → Performance** in the dashboard and filter for `jupiter-baseline-preflight-off`. The Application Advisor can discover signed calibration models once imported. EXP-15–17 compare only candidates that share a calibrated protocol. If a platform lacks compatible calibration or topology evidence, the report records the gap and retains each platform's local analysis.

See [baseline protocol](BASELINE_CAMPAIGN.md) and [evidence protocol](EVIDENCE_CAMPAIGN.md).

## Scientific integrity review (2026-12-23)

The historical campaign directory and job IDs above are recovery leads. The local JUPITER workbook contains 224 rows without a matching native report in the audited checkout; their provenance is `UNVERIFIED`. The original workbook is preserved. Retrieve the native artifacts from the recorded remote campaign and verify the exact parameters, timing statistic, samples, validation and hashes before assigning measured provenance. See [provenance audit](../../docs/scientific_integrity/EXPERIMENTAL_PROVENANCE.md). The N=65536 preflight plan under `experiments/scientific_integrity_validation/JUPITER-GH200/n65536_plan_20261223/` contains theoretical eligibility and `NOT_EXECUTED` statuses. Future allocations require resource approval.
