# Topology-Aware Prediction

Open the Application Advisor **Topology-Aware Prediction** section after an analysis. The candidate selector updates the inspected point in the performance chart. The green frame identifies the recommended allocation.

- **Cluster** shows GPU occupancy grouped by compute node and supports paging for large allocations.
- **Expanded nodes** shows logical GPU slots and MPI ranks. Large allocations can be inspected node by node.
- **SUMMA process grid** shows logical row and column coordinates and maps them back to candidate node slots where geometry is available.
- **Measured local links** appears when an archived benchmark contains a matching GPU topology matrix. It shows GPU and NIC links, reported NUMA domains and available HBM. The matrix describes the recorded reference node. Per-rank device affinity, CPU sockets, host memory and inter-node routes remain unknown unless explicitly recorded.

Measured collective coefficients are scoped to the platform, signed hardware and software configuration, allocation, strategy and SUMMA communicator grid. A different process grid cannot reuse a grid-specific topology fit. The SDumont archives supply host-buffer and CUDA-aware MPI broadcast probes for 8- and 16-GPU runs. JURECA and JUPITER profiles contribute configured hardware names. A profile by itself cannot establish NVLink, PCIe, NUMA or Grace Hopper CPU–GPU links. The logical diagram permanently identifies physical connectivity as unverified for the proposed placement.

Recorded SLURM tasks-per-node counts establish occupancy where available. The visualized contiguous assignment of ranks to nodes and logical GPU slots is inferred. The actual rank-to-device binding needs runtime placement evidence. The local measured matrix is drawn separately from logical application links.

**Communication overlays** show known participant groups. **Animation controls** provides play at three speeds, pause, reset and phase selection. Timing is illustrative. In 1D, MMM, YYY, CCC and XXX show MPI scatter, broadcast and gather, including chunked B distribution for YYY and XXX. NNN uses NCCL broadcasts and allgather. WWW transfers A and B through NVSHMEM GET and gathers C by GET at rank zero. SSS initializes A locally, fetches B chunks and retains distributed C. In 2D, SUMMA has a row group for A panels, a column group for B panels and local DGEMM, using the strategy's MPI, NCCL or NVSHMEM operations. An analytical stencil displays logical halo neighbors. A descriptor-only collective shows the declared operation with unknown participants unless an adapter supplies a schedule.

**Candidate comparison** shows two existing candidates in the active engine group side by side. The timing difference comes from the candidate forecasts. The communication summary counts represented groups within and across nodes under the illustrated placement. The workload table shows GEMM C block and rank ownership or stencil subdomain and halo sizes when available. The topology and comparison figures support offline HTML download. Use the Plotly camera icon for an SVG or PNG.
