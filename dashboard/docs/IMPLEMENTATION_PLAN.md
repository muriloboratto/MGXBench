# Implementation plan

## Repository inspection

MGXBench evaluates square FP64 GEMM. CMake builds `mm_1d` (row-block MPI) and `mm_2d` (2D SUMMA) against CUDA, MPI, NCCL and NVSHMEM, with optional cuBLAS. Both native programs support explicit, managed and unified allocation, capability discovery and runtime memory preflight. The two layouts differ in output placement, memory replication, and process-grid constraints. The dashboard delegates all computation to these programs through the Python runner.

| Engine interface | Studio integration |
| --- | --- |
| `benchmark.py --help` | Existing measured-run controls cover size, ranks, decomposition, libraries, backend, memory, process grid and panel, repeats, warmup, launcher and device map, timeout, environment, preflight and reports. Those available to a selected workflow are exposed in its form or generated command. |
| `benchmark.py` / `configuration.run_campaign` | Import `benchmark.json` with results, failures, skips, environment and sample evidence. Accept the CSV projection, dashboard table JSON and XLSX for interchange. Use JSON in preference to a sibling CSV on directory import. Preserve original measurements and files. |
| `configuration.experiment`, `configuration.plot_benchmark`, `configuration.run_campaign` | Reuse benchmark metric conventions and compute-based weak scaling. An identical environment and comparable execution path are necessary for derived scaling metrics. The platform archive plotters assign the seven codes to the Matplotlib default cycle in the same order. Studio uses that mapping across views. |
| `autotuning.predictive.rank_models` and existing `autotuning_prediction.json` | Reuse learned model selection, environment and allocation checks, screening, scoring and ranking. Wrap results in a versioned dashboard schema. CLI options include extrapolation, ridge (`ml`), physical, topology, power-law and AUTO, objective, deadline/policy, calibration selection, power, allocation and offline profile. |
| `autotuning.memory`, `memory_constraints`, `common/memory_preflight*` | Use Python estimation and screening for offline feasibility. Preserve native runtime outcomes separately when a measured run supplies them. |
| `autotuning.resource_selection`, `topology`, `energy`, `scheduling` | Use the same objectives, candidate telemetry and topology coefficients as the engine. Show effective topology and estimates only where supplied. Scheduling simulation is separate from actual SLURM state. |
| `configuration.archive_validation`, `validate_run`, `sample_gpu_telemetry` | Reuse archive matching and provenance rules for held-out validation, structured result validation, and distinguish telemetry from assumed power. |
| `slurm/{sdumont,jureca,jupiter}` | Reference the platform module and launcher choices. Repository scripts describe fixed campaigns and site-local accounts or paths, so Studio needs operator-configured execution profiles for individual runs. |
| `README.md`, `GUIDE.md`, `.github/workflows`, `tests/` | Follow documented benchmark/protocol semantics and reproduce the existing pytest baseline before editing. The authoritative CUDA build verification requires hardware/tooling beyond the offline dashboard. |

## Data and compatibility

Eight legacy SDumont V100 calibration JSONs cover one and four GPUs. They can support archived predictions under the engine's offline-profile rules. At baseline, no JURECA or JUPITER calibration or standalone benchmark campaign was present. The operator later provided three platform workbooks and supporting logs in `experiments/`; these were integrated into the archive replay without changing the source files. Calibration samples can be shown as training evidence, with independent validation withheld until compatible measured records and provenance are supplied. Excel is a dashboard interchange format. Unknown hardware, scope, units, samples and validation evidence stay explicitly unavailable. Python 3.10 is available on the development host and Python 3.11 is used by existing CI. Keep the dashboard importable without CUDA or a remote connection.

## Phases

1. Inspect native and Python entry points, record the baseline and agree on module ownership and schema boundaries.
2. Build Streamlit navigation, local profile configuration, import, filtering, overview, performance and scaling.
3. Add calibrated prediction and versioned export with candidate and calibration provenance.
4. Render memory, topology, Pareto and deadline evidence using engine outputs.
5. Add OpenSSH and SLURM execution with explicit confirmation, durable idempotency, read-only source preservation and SQLite history.
6. Add a guided SCALE demo, verify offline launch and page coverage, rerun baseline tests, and report hardware and dataset limits.

Each phase has focused automated verification. The final combined run covers both the existing suite and dashboard tests.
