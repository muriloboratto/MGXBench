# Studio 2.0 validation report

Validation took place on 27 December 2026 on branch
`feature/mgxbench-studio-v2-live-monitoring`. Two reviewed SDumont jobs ran on
`sdumont8046`, each with four NVIDIA V100 GPUs on a single node.

| SLURM job | State | SLURM elapsed | Native mean per multiplication | Derived throughput | GPU observations |
| --- | --- | --- | --- | --- | --- |
| 11801959 | COMPLETED, 0:0 | 49 s | 0.2304158635 s | 4771.86 GFLOP/s | 244 |
| 11801969 | COMPLETED | 33 s | 0.2314987778 s | 4749.54 GFLOP/s | 200 |

## Workload and environment

Both jobs used FP64 GEMM, N=8192, 2D SUMMA, a 2×2 process grid, BK=256,
cuBLAS, explicit memory, MPI-SYNC (MMM), two external warmups and ten timed
repetitions. Pareto balanced was the Studio selection policy. The benchmark
used a fixed strategy because CLI AUTO requires calibration compatible with
the requested point. `--output` was set to a per-experiment directory. The
native preflight-only invocation used strict policy and its own output directory.
It issued a global proceed decision in both jobs. All timed repetitions passed
numerical validation.

The SSH session was established interactively in Terminal with host-key
verification, then reused via its control socket. SLURM reported account
`treinamento`, partition `sequana_gpu_dev` and QoS `normal`. Test-only
admission passed. The scheduler exposed no remaining quota balance. Python
3.11.7 and Open MPI 4.1.4 were loaded from verified SDumont modules.
The existing sm_70 binary linked cuBLAS, MPI, CUDA runtime, NCCL and NVSHMEM.
The remote source was staged from commit
`c017009dd58e0559de59bf3ecc0e860a5ac23f60` with an instrumented Python runner
and event writer overlaid in a separate checkout. The existing build was reused.

| File | SHA-256 |
| --- | --- |
| `benchmark.py` | `47f7fcc9ba57224c8b8c6e181816adb5adc5693c8d838d8fe5b24a4297173c1e` |
| `configuration/live_events.py` | `6654861d9a13ec3d3c97813510a29cabbc493f84c1522e436d72d8f5eb46a25a` |
| `build/mm_2d` | `7141bbf9ec25c7ab53f3a67de24d3dffb57c36abf1824dc9aff787c7cb593799` |

## Live monitoring

The first job was monitored by SSH and SLURM while Studio was being integrated.
Its recording was later rendered in **LIVE** after completion and in **REPLAY**.
For the second job, Studio recorded **PENDING** with scheduler reason
`Priority`, **RUNNING** with the node and four allocated GPUs, and
**COMPLETED**. The local dashboard was opened on the submitted job. A live
Streamlit integration check exercised the same monitoring panel against real
cluster data. While RUNNING, the panel went from GPU-only charts to showing
per-repetition timing and throughput. It rendered six plot elements, with no
app exceptions or errors during the captured observations.

The collectors used `nvidia-smi` and a nominal 0.5 second sampling interval.
Job 11801959 yielded 9,043.11 J of GPU energy over a 30.03 s common sampling
window, with full coverage and zero missing samples. Job 11801969 had 44
missing detection intervals summed across GPUs, 81.97% coverage and a power
gap beyond the integration threshold. Its energy is shown as N/A.
Instrumentation overhead, NVML on SDumont, NVLink counters and secondary
cluster telemetry were outside the verified measurements.

## Evidence and recommendation

Both measured result sets were retrieved via Studio and passed artifact
validation with zero JSONL parse errors. The evidence includes raw JSON/CSV,
GPU and benchmark events, preflight, GPU inventory and SLURM output.

The exact SDumont N=8192 workload returned **EXACT_MATCH**. The N=16384
request with a 4-GPU budget returned **INSUFFICIENT_EVIDENCE**. Two runs of
the same workload do not extend calibration to N=16384. No target
configuration was submitted, so prediction error and selection regret are
unavailable. Pareto classification ran on the measured cohort. The tested
configuration provides no cross-configuration trade-off.

## Automated tests and open validation

The local Python suite recorded 335 passed, 2 skipped, and 6 passing subtests.
The focused Studio and packaging regression recorded 36 passed and 1 skipped.
Tests exercised synthetic SSH failures, Slurm job lifecycle, resource and
script review, telemetry interruption and recovery, replay, measurement
provenance, prediction and Pareto behavior. Legacy dashboard smoke checks
recorded four passes and one check blocked by an absent external calibration
campaign.

The approved live scripts were submitted through the same confirmed job
manager used by the UI. The submission button and cancellation confirmation
were exercised with local test fixtures. Live interruption recovery and
cancellation were not exercised against the production cluster. JURECA and
JUPITER have profiles and no live validation. See [the launcher and setup
guides](README.md) for installation and operation.

Local evidence is under `dashboard/_results/studio-v2-validation/`, including archived
per-job `live-events.jsonl`, scheduler observations, recommendation and Pareto
exports, the two reviewed scripts, and `SHA256SUMS`.
