# Application Advisor scientific model

## Dense matrix multiplication

The GEMM adapter accepts square FP64 MGXBench semantics. It reuses the existing extrapolation, ridge, physical, topology-aware and AUTO modes through the scientific engine. It distinguishes exact-size predictions, interpolation and extrapolation. Extra application phases, storage and communication contracts require a workload-specific adapter.

The fingerprint reports classical work of `2 N³` per multiplication and the logical storage of three matrices. The engine separately estimates buffers and peak HBM per rank. An archived HBM total is an upper bound. An explicitly configured available HBM budget makes a configuration eligible within that budget and margin, pending runtime verification. Unknown runtime memory requires user opt-in. The forecast and objectives scale repeated identical GEMMs by the iteration count within the reported timing scope.

Candidates with the same timing protocol and result placement can be ranked together. Unknown legacy protocols stay within their archive. GPU-seconds use the candidate GPU count times the forecast duration. Energy uses compatible strategy power evidence or a clearly labeled power assumption. Deadline ranking can use a point forecast or the engine's independently evaluated upper bound. Pareto and balanced ranking reuse the existing time/GPU-seconds implementation.

## Distributed stencil

The adapter uses a factored process grid, exact local interior sizes with remainder distribution, six face neighbors when present, and a declared halo width and field count. Peak memory includes interior and ghost storage, simultaneous send/receive buffers, explicit replicated and temporary allocations, workspace and an optional declared symmetric heap. A declared footprint is treated conservatively as a per-rank floor. Host checks use declared per-rank footprint and per-node budgets. Checkpoint, snapshot and persistent storage requirements remain visible in the fingerprint.

Sustained compute and bandwidth coefficients yield `max(FLOPs/compute, bytes/bandwidth)` on the critical GPU. Point-to-point communication uses message count times latency plus bytes divided by bandwidth. Explicit overlap is bounded by the smaller of compute and communication. The model adds synchronization and I/O where supplied. Coefficients must match precision, implementation and allocation. The model assumes face exchanges as individual messages. Collective costs require operation-specific evidence, such as the measured MPI broadcast coefficient paths used by GEMM.

Declared stencil phases may supply whole-run critical-rank costs. Enter zero explicitly for unused inputs. The analysis budgets phases sequentially, and shows a dependency-only lower bound assuming unlimited shared resources for independent phases. The phase contract uses per-rank inputs; global throughput is unavailable for that model.

These estimates are analytical. Resource availability requires a scheduler check, and physical feasibility requires runtime evidence. Without matched calibration or analytical inputs, the Advisor reports characterization and proposed experiments.
