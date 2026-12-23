# JUPITER energy, topology and UCX experiments

Run these commands inside the allocated compute job. Use the same campaign snapshot, modules, executable, launcher flags and runtime environment as calibration.

```bash
cd "$SNAPSHOT"
source slurm/jupiter/campaign_environment.sh
export JUPITER_BUILD_DIR="$CAMPAIGN/build"
export JUPITER_LAUNCHER_ARGS="--mpi=pspmix"
```

| Study | Allocation | Command after setup |
|---|---|---|
| EXP-11 GPU power and energy | One node, four ranks and four GPUs | `bash slurm/jupiter/jupiter_evidence.sh energy "$CAMPAIGN" "$CAMPAIGN/predictive/models/1d-4gpu.json"` |
| Optional single-GPU energy observation | One node, one rank and one GPU | `bash slurm/jupiter/jupiter_evidence.sh energy "$CAMPAIGN"` |
| EXP-13 and EXP-14 | One node, four ranks and four GPUs | `bash slurm/jupiter/jupiter_evidence.sh topology "$CAMPAIGN" "$CAMPAIGN/predictive/models/1d-4gpu.json" "$CAMPAIGN/predictive/models/2d-4gpu.json"` |
| EXP-18 | Four nodes with four GPU-bound ranks per node | `bash slurm/jupiter/jupiter_evidence.sh ucx "$CAMPAIGN"` |

All native benchmark launches use memory preflight off. Native allocation checks and validation stay enabled.

The energy harness samples the same node that runs the benchmark. It checks MPI rank-to-GPU mapping and brackets the native timing interval using sampled NVIDIA device power on the same monotonic clock. The raw CSV and complete energy and memory summary stay under `energy/job-*/telemetry`. The defaults use three launches and twelve in-process timed iterations per candidate at N=32768. A versioned power-input file is emitted only for a compatible signed model and at least two unique valid launches per exported candidate. Use the measured per-operation GPU joules from the summary for a measured Pareto analysis. The prediction engine can use `energy-metrics.json` to estimate energy from measured candidate mean power. Multi-node energy requires independently synchronized per-node sampling.

The topology harness measures whole-world MPI broadcasts with host and CUDA buffers. These measurements parameterize a 1D timing proxy for MMM and CCC. The optional 2D experiment measures real row and column communicators on the 2×2 SUMMA grid. Each probe validates received payloads. The archive contains the exact signed models, raw trials, local GPU topology and benchmark reports. The prediction comparison fits each model with the target size excluded, records the hash of the original calibration and compares against a new validated job at N=16384 or N=32768. Import the allocation directory under `experiments/JUPITER-GH200/topology/` to expose matching metrics and physical local evidence in the Advisor.

The UCX study forces Open MPI's UCX PML and tests the baseline transport filter, an alternate filter, two rendezvous rails, the legacy protocol and a joint alternate. It reverses condition order in the second block. The default alternate excludes CUDA IPC as well as CMA. Set `JUPITER_UCX_TLS_ALTERNATE` to another approved filter after checking `ucx_info -d`. Timing metadata records the requested policy, and diagnostic logs retain the transport configuration. These policies can request up to a given number of rails. Actual selected transports and rail consumption need corroboration from the runtime log. The study times CUDA-aware MPI strategies CCC and XXX and does not attribute those knobs to NCCL or NVSHMEM. Missing trials remain unavailable in `ucx-summary.json`.
