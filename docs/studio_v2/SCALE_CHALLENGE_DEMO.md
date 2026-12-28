# SCALE Challenge — Live HPC Intelligence

Enable **SCALE Challenge demo** in the Studio sidebar. Select **LIVE** and SDumont in **Workspace**, then open **Remote Jobs**. Choose four GPUs, matrix 8192, and **Pareto balanced**. Connect, inspect discovery, validate and review the generated script. Confirm submission and open **Live Monitoring**. Use the **Auto-refresh** control while the job is pending or running. In **Remote Jobs**, retrieve results when the job completes.

Show the four allocated GPU traces and the benchmark's two warmups and ten validated repetitions. In **Experiments**, inspect the recorded evidence. Use **Predictive Autotuning** to compare the exact measured workload with an N=16384 request and show its calibration limit. In **Pareto Analysis**, show the measured point within its protocol cohort.

For a recorded demonstration, explicitly choose **REPLAY** and upload an exported `live-events.jsonl`. Display the recording's source, date and platform. Use **LOCAL** to explore exported benchmark results or compatible calibration files without a cluster session.

## Sweep and measured advice

From **Workspace**, open **Sweep & Advice**. Choose the matrix dimensions,
GPU allocation, communication strategies, repetitions and campaign walltime.
The standard SDumont plan compares five strategies at N=2048, 4096, 8192 and
16384 on four V100s. The reviewed script requests one node and runs all
dimensions in that allocation. The remote checkout must include the current
sweep event instrumentation. Validate and review the script before approving
the job.

Open **Live Monitoring** to watch completed cases. After the job reaches a
terminal state, choose **Retrieve result files** in **Sweep & Advice**. The
campaign view shows the winner per objective at each size, scaling charts,
the time versus GPU-seconds Pareto frontier, energy by strategy in kJ and
individual measurement coverage. All validated strategies compete in the
explicit-memory comparison. The recorded effective memory remains in the
evidence, including symmetric storage used by NVSHMEM.

Time is the median native GEMM duration. GPU energy is the mean across
validated MPI-launch windows, integrated from bracketed samples on the
allocated GPUs. The energy window includes launcher startup and cleanup.
Warmups are excluded. The overall recommendation gives normalized time 40%,
energy 40% and Pareto 20%. The Pareto contribution averages normalized time
and GPU-seconds. Equal scores favor lower time. Missing energy leaves time
and Pareto available. The export includes measured values, objective winners,
weighted rankings, frontier points and source hashes.

For 2×2 allocations, the compute-node panel illustrates successive row and
column broadcasts and local GEMM. Select a criterion to change the strategy
and animation color, or pause the diagram. Hardware labels come from the
recorded topology matrix. The illustration does not measure strategy-specific
transport or link utilization.

On SDumont, **Compute nodes → 2** selects eight V100 GPUs, with four MPI
ranks and one telemetry sampler on each node. The sweep uses a 2×4
process grid for eight ranks. Each node preserves its own GPU event file.
Time and GPU-seconds are available from validated benchmark timings.
Per-case GPU energy across both nodes requires synchronized clocks with
recorded bounds and sufficient power samples around every measured launch.
The node diagram uses the saved rank placement to show both hosts, the four
local GPUs on each host, and the logical inter-node SUMMA column broadcasts.
Hardware link labels apply to the node whose topology was recorded.
