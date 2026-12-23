# SDumont scaling, telemetry and UCX experiments

## Strong and weak scaling

The V100 study measured CUDA-aware MPI `CCC` and NCCL `NNN` in both 1D and 2D, using FP64, cuBLAS, explicit memory, one warmup and three timed repetitions. Strong scaling kept N=8192. Weak scaling used N=4096 at one GPU and aligned N at higher GPU counts to keep N³ per GPU approximately constant.

| GPUs | Slurm job |
|---:|---|
| 1 | [11786605](scaling/job-11786605/accounting.psv) |
| 4 | [11786609](scaling/job-11786609/accounting.psv) |
| 8 | [11786613](scaling/job-11786613/accounting.psv) |
| 16 | [11786616](scaling/job-11786616/accounting.psv) |

**Scalability Analysis** shows four curves in each mode, with four points per curve. The grouping verifies the shared campaign, binary, GPU profile and runtime settings while preserving each recorded allocation. [Scaling launcher](scaling/launch.sh)

## Multi-node memory and GPU energy

Memory used `MMM` at N=8192 with explicit, managed and unified allocation. The sampler matched GPU frame-buffer samples to MPI ranks by hostname and PCI bus address and recorded peak process RSS. The two runs produced 24 and 48 per-rank records. [8-GPU memory evidence](memory/job-11786619/telemetry/summary.json) · [16-GPU memory evidence](memory/job-11786623/telemetry/summary.json)

Energy used `YYY` and `NNN` at N=16384 with explicit memory, 24 timed iterations per launch and two launches per strategy. The sampler integrated GPU power against each node's local monotonic timing window and summed the measured active-device energy. The reported values are medians per multiplication.

| GPUs | Strategy | Time (s) | GPU energy (J) |
|---:|---|---:|---:|
| 8 | `NNN` | 1.744 | 1,308 |
| 8 | `YYY` | 2.613 | 1,823 |
| 16 | `NNN` | 2.379 | 3,134 |
| 16 | `YYY` | 2.514 | 2,924 |

`NNN` was on the measured Pareto frontier at 8 GPUs. Both strategies were on the frontier at 16 GPUs. [8-GPU energy evidence](energy/job-11786619/telemetry/summary.json) · [16-GPU energy evidence](energy/job-11786623/telemetry/summary.json)

## UCX in 2D SUMMA

The experiment used two nodes and 8 V100 GPUs, a 2 × 4 process grid and BK=256. Calibration at N=2048 and N=4096 produced 72 valid measurements for 36 policies. The independent allocation evaluated N=3072, with 18 policies per strategy and four timing samples per policy in two opposite-order blocks.

| Strategy | Predicted (ms) | Measured AUTO (ms) | Measured baseline (ms) | Time saved |
|---|---:|---:|---:|---:|
| `CCC` | 30.53 | 28.54 | 34.16 | 16.46% |
| `XXX` | 30.23 | 28.67 | 30.94 | 7.35% |

The lowest measured median for both strategies used the inherited transport filter, a rendezvous rail limit of 1 and the v1 protocol engine. Diagnostic runs verified the forced UCX PML and the settings received by the ranks. The measured rail count and per-message protocols remained undetermined. [Calibration job 11786628](ucx/job-11786628/calibration.json) · [Holdout job 11786635](ucx/job-11786635/summary.json)

The Studio shows the measured 1D and 2D experiments under **Predictive Autotuning → Measured UCX campaigns**. In Predictive Mode, select 2D, eight GPUs and the three UCX `AUTO` options to replay the ranking from the archived calibration.
