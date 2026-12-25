# MGXBench — Practical User Guide | v1.0.0

A practical guide to running MGXBench benchmarks in multi-GPU environments, comparing communication models, generating plots, and analyzing execution profiles from the command line. Adapt the commands shown to the resources and modules available on your cluster.

## Quick navigation

1. [Choose a Workflow](#workflow)
2. [Environment Setup, Build and Tests](#installation)
3. [Allocate GPUs and Configure SLURM](#slurm)
4. [Run and Compare Benchmark Configurations](#first-benchmark)
5. [Read Results and Generate Reports](#outputs)
6. [Run Benchmark Campaigns and Scaling Studies](#campaigns)
7. [Ensure Reproducibility](#methodology)
8. [Profile Execution](#profiling)
9. [Calibrate, Predict and Validate](#autotuning)
10. [Select Objectives and Apply Resource Constraints](#objectives)
11. [Apply Memory Capacity Constraints](#memory)
12. [Measure and Optimize GPU Energy](#energy)
13. [Use Topology-aware Prediction](#topology)
14. [Advanced Build Options and Maintenance](#cleaning)

<a id="workflow"></a>
## 1. Choose a Workflow

Choose **1D Row-Block** (row partitioning) or **2D Block/SUMMA** (two-dimensional blocks). Select a communication model:

| Code | Communication model |
|---|---|
| `MMM` | MPI-SYNC |
| `YYY` | MPI-CHUNKED-ASYNC |
| `CCC` | CUDA-AWARE-SYNC |
| `XXX` | CUDA-AWARE-ASYNC |
| `NNN` | NCCL-ASYNC |
| `WWW` | NVSHMEM-CHUNKED-SYNC |
| `SSS` | NVSHMEM-ASYNC |

The *asynchronous* labels describe the implemented strategy; they do not, by themselves, guarantee effective overlap between communication and computation. Such overlap must be verified through timeline-based profiling.

| Goal | Program or command | Main output |
|---|---|---|
| Benchmark a single configuration | `benchmark.py` | CSV, JSON, and logs |
| Benchmark multiple sizes/GPU counts | `configuration/run_campaign.py` | Run history and final report |
| Generate or regenerate plots | `configuration/plot_benchmark.py` | PNG, PDF, HTML, Markdown, and consolidated summary table |
| Predict and run the fastest calibrated configuration | `autotuning.predictive calibrate`, then `benchmark.py --libraries AUTO` | Calibration JSON, prediction ranking, and winner's benchmark report |
| Capture execution activity | `tools/profile_rank.sh`, via MPI | Per-rank Nsight capture |
| Inspect capture statistics | `nsys stats` | Terminal tables or CSV |
| Plot a kernel summary | `configuration/plot_nsys_stats.py` | Per-kernel bar charts in PNG/PDF |

<a id="installation"></a>
## 2. Environment Setup, Build and Tests

### 2.1 Check the command-line interface

Check the options supported by your installed version:

```bash
[username ~]$ cd MGXBench
[username ~]$ python3 benchmark.py --help

```

### 2.2 Load dependencies and install

Check Python, CMake, the compiler, CUDA, MPI, NCCL, and NVSHMEM compatibility:

```bash
[username ~]$ python3 --version
[username ~]$ cmake --version
[username ~]$ nvcc --version
[username ~]$ mpicxx --version
[username ~]$ mpirun --version
[username ~]$ nvidia-smi
```
Example module configuration for a specific environment (module names and versions may vary across clusters):

```bash
[username ~]$ module load anaconda3/2020.07_sequana
[username ~]$ module load nvshmem/3.1.7_cuda-11.2_sequana
[username ~]$ module load cmake/3.30.3_sequana
[username ~]$ module load gcc/9.3_sequana
[username ~]$ module load cuda/11.2_sequana
[username ~]$ module load openmpi/gnu/4.1.4+cuda-11.2_sequana
[username ~]$ module load nccl/2.13_cuda-11.2_sequana
```

After loading the required modules, build the benchmark:

```bash
[username ~]$ bash install.sh
```

The installer keeps the existing build directory and CMake cache. Its architecture selection uses `CUDA_ARCH` when supplied, then the existing CMake setting, then `CUDAARCHS`, and otherwise queries the visible GPU with `nvidia-smi`. Set `CUDA_ARCH` for a fresh build without GPU visibility. The installer uses Release mode and cuBLAS support for fresh builds. It keeps an existing build type and cuBLAS setting, and accepts `--with-cublas` or `--without-cublas` to explicitly select cuBLAS support. A full build uses the NCCL and NVSHMEM headers and libraries found in the loaded environment.

<a id="build-configuration"></a>
### 2.3 Build configuration and GPU architectures

MGXBench uses CMake 3.24 or later. CMake enables topology probes in a new build directory. The conventional build compiles GEMM and the probes supported by the loaded dependencies.

```bash
cmake -S . -B build
cmake --build build -j 4
```

Inspect the actual environment and GPU allocation before choosing an architecture. Record the loaded modules, CUDA toolkit, MPI implementation and host architecture. Query the allocated GPU with:

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
```

CMake uses `native` when neither `CMAKE_CUDA_ARCHITECTURES` nor the CMake `CUDAARCHS` environment variable supplies an architecture. Set `CMAKE_CUDA_ARCHITECTURES` explicitly when building without GPU visibility or targeting a specific allocation. Use a compiler and CUDA toolkit that support the selected architecture. The table lists the targets for the reference allocations.

| Platform | GPU | Host architecture | CMake option |
|---|---|---|---|
| SDumont | NVIDIA V100 | x86-64 | `-DCMAKE_CUDA_ARCHITECTURES=70` |
| JURECA | NVIDIA A100 | x86-64 | `-DCMAKE_CUDA_ARCHITECTURES=80` |
| JUPITER | NVIDIA GH200 | ARM64 | `-DCMAKE_CUDA_ARCHITECTURES=90` |

For an existing build with `MGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=OFF` in `CMakeCache.txt`, reconfigure that directory to opt in. Use the same directory to preserve its other compatible CMake settings.

```bash
cmake -S . -B build -DMGXBENCH_BUILD_TOPOLOGY_PROBES=ON
cmake --build build -j 4
```

Pass `-DMGXBENCH_BUILD_TOPOLOGY_PROBES=OFF` to turn off the default topology probes. `MGXBENCH_BUILD_NVSHMEM_PROBE=AUTO` follows the main topology setting and adds `nvshmem_probe` when its dependencies are available. Explicit `OFF` disables that target. Explicit `ON` requests it independently of the main topology setting and requires its dependencies. An existing cache with explicit `OFF` keeps that choice. Reconfigure with `-DMGXBENCH_BUILD_NVSHMEM_PROBE=AUTO` if you want it to follow the default policy.

The CMake summary lists each probe as enabled, disabled, or unavailable with the missing dependency. CUDA is required for every probe. Runtime support and placement for CUDA-aware MPI and other transports are checked during acquisition.

| Target | Dependencies in addition to CUDA |
|---|---|
| `topology_cuda` | None |
| `topology_mpi_host`, `topology_mpi_cuda` | MPI C++ development package |
| `topology_nccl` | MPI C++, NCCL headers and library |
| `nvshmem_probe` | MPI C++, NVSHMEM headers and host and device libraries |

When the full GEMM dependencies are unavailable, configure a probe-only build in a separate directory. Set the SM to match the target GPU. This example targets a V100.

```bash
cmake -S . -B build-probes -DCMAKE_CUDA_ARCHITECTURES=70 -DMGXBENCH_BUILD_GEMM=OFF
cmake --build build-probes -j 4
```

Use `--topology-probe-dir build-probes` to select those binaries. Multi-GPU topology calibration requires measured collective coefficients for at least one supported strategy. A CUDA-only build supplies the local CUDA probe. For a multi-GPU predictive benchmark, use a full GEMM build and match each requested strategy to the measured coefficients.

Enable `-DMGXBENCH_USE_CUBLAS=ON` for direct CMake builds that will run `--compute-backend cublas`. The V100 example below also enables NVTX and the regression targets.

```bash

[username ~]$ export NVSHMEM_DISABLE_GDRCOPY=1
[username ~]$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
              -DMGXBENCH_USE_CUBLAS=ON -DMGXBENCH_ENABLE_NVTX=ON -DMGXBENCH_BUILD_TESTS=ON
[username ~]$ cmake --build build --parallel 4
[username ~]$ ctest --test-dir build --output-on-failure
```

Architecture `70` matches the V100 GPUs used in the campaign. The `test_gemm_2d` target checks FP64 accumulation with rectangular panels against a CPU reference. Enabling cuBLAS gives CTest coverage for both the CUDA kernel and cuBLAS. The distributed benchmark verifies the numerical result of every launch and requires exactly one `BENCHMARK_RESULT` record.

### 2.4 Validate the tools

This subsection describes the validation procedures for the Python and Bash tools responsible for configuring, orchestrating, profiling, and analyzing MGXBench experiments. These procedures include running automated Python unit tests, checking the syntactic correctness of the benchmark and configuration modules, and validating the shell scripts used for rank-level profiling and statistical analysis. Performing these checks before launching experimental campaigns helps identify software inconsistencies and potential regressions, contributing to the reliability, robustness, and reproducibility of the experimental workflow.

```bash
[username ~]$ python3 -m pip install -r configuration/requirements-test.txt
[username ~]$ python3 -m pytest -v
[username ~]$ python3 -m py_compile benchmark.py configuration/*.py
[username ~]$ bash -n tools/profile_rank.sh
[username ~]$ bash -n tools/stats_rank.sh
```

<a id="slurm"></a>
## 3. Allocate GPUs and Configure SLURM

Example: two NVIDIA GPU nodes connected by InfiniBand, four ranks and four GPUs per node (eight total). Adjust account, partition, QoS, and modules before submission.

### 3.1 Prepare the batch script

Save as `mgxbench-8gpu.slurm` in the project root. It runs both decompositions at N=4096, 8192, and 16384, with all seven models. SUMMA uses a 2×4 grid and BK=256.

```bash
#!/bin/bash
#SBATCH --job-name=MGXBench-8GPU
#SBATCH --partition=sequana_gpu_dev
#SBATCH --account=treinamento
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Environment used in the source SLURM example (Sdumont environment).
module load nvshmem/3.1.7_cuda-11.2_sequana
module load anaconda3/2020.07_sequana
module load cmake/3.30.3_sequana

# 1D row-block, eight GPUs.
for SIZE in 4096 8192 16384; do
    echo "Running 1D: N=${SIZE}, GPUs=8"
    python3 benchmark.py \
        --decomposition 1d \
        --size "${SIZE}" \
        --ranks 8 \
        --libraries MMM YYY CCC XXX NNN WWW SSS \
        --warmup 1 \
        --repeats 2 \
        --plot \
        --output results/1d
done

# 2D SUMMA, explicit rectangular 2 x 4 process grid.
for SIZE in 4096 8192 16384; do
    echo "Running 2D: N=${SIZE}, GPUs=8, grid=2x4"
    python3 benchmark.py \
        --decomposition 2d \
        --size "${SIZE}" \
        --ranks 8 \
        --grid-rows 2 \
        --grid-cols 4 \
        --summa-bk 256 \
        --libraries MMM YYY CCC XXX NNN WWW SSS \
        --warmup 1 \
        --repeats 2 \
        --plot \
        --output results/2d
done
```

Build first and ensure all CUDA, MPI, NCCL, and NVSHMEM runtime dependencies are loaded (Section 2).

### 3.2 Submit and monitor the job

```bash
[username ~]$ sbatch mgxbench-8gpu.slurm
```

SLURM allocates resources; `benchmark.py` launches ranks. Avoid wrapping it in another `srun` unless the launcher is configured for that arrangement.

### 3.3 GPU mapping and launchers

The default `--device-map local` setting makes the runner pass `auto` to the executable. An MPI shared-memory communicator determines the local rank. If multiple GPUs are visible, the local index is selected; if only one is visible, device index zero is used.

When each process can see only one GPU, the scheduler must ensure that these are distinct physical GPUs. The program does not verify exclusivity across separate CUDA visibility spaces. `--device-map explicit` restores selection by global rank and is appropriate only when the mapping has been planned accordingly.

The default launcher is `mpirun`; placement options can be passed through `--launcher-args`. For multi-node execution, CUDA-aware MPI/NVSHMEM transport, symmetric heaps, affinity, and networking must be configured on the cluster. Local-rank support does not replace multi-node validation of each backend.

<a id="first-benchmark"></a>
## 4. Run and Compare Benchmark Configurations

Allocate four distinct GPUs through your scheduler. Start with N=4096 and three measured repetitions.

### 4.1 Run the 1D benchmark

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 1d \
              --size 4096 \
              --ranks 4 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 \
              --repeats 3 \
              --plot \
              --output results/1d
```

### 4.2 Run the 2D benchmark

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 2d \
              --size 4096 \
              --ranks 4 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 \
              --repeats 3 \
              --plot \
              --output results/2d
```

### 4.3 Compare the decompositions

```bash
[username ~]$ python3 configuration/plot_benchmark.py \
              --input results/1d results/2d \
              --output results/comparison
```

Open `results/comparison/report.html` on your computer, keeping the images in the same directory.

| `benchmark.py` argument | Description |
|---|---|
| `--decomposition` | Selects `1d` or `2d` |
| `--size` | Matrix dimension N for an N × N matrix |
| `--ranks` | Number of MPI processes; typically one per GPU |
| `--libraries` | Models to run, or `AUTO` alone to predict |
| `--prediction-model` | `extrapolation`, `ml`, `AUTO`, `power-law`, `physical`, or `topology` |
| `--warmup` | Initial runs excluded from statistics |
| `--repeats` | Number of measured runs per model |
| `--plot` | Generates plots for this configuration after measurement |
| `--output` | Base directory for run history |
| `--memory` | Memory mode (e.g. `explicit`; check installed help) |
| `--memory-preflight {auto,strict,warn,off}` | Memory feasibility assessment policy. Default `off`. |
| `--compute-backend` | Compute backend, e.g. `cublas` |
| `--grid-rows`, `--grid-cols` | SUMMA process grid |
| `--summa-bk` | SUMMA panel width (default 256) |
| `--launcher`, `--launcher-args` | MPI launcher and placement arguments |

### 4.4 Configure the SUMMA grid

The updated 2D implementation supports a general `Pr × Pc` grid, where `Pr × Pc = --ranks` and the matrix dimension `N` is divisible by both `Pr` and `Pc`. The default grid is the factor pair closest to a square, with `Pr ≤ Pc`.

| MPI ranks / GPUs | Default 2D grid | Default `--summa-bk` |
|---:|:---:|---:|
| 1 | 1×1 | 256 |
| 2 | 1×2 | 256 |
| 4 | 2×2 | 256 |
| 6 | 2×3 | 256 |
| 8 | 2×4 | 256 |
| 12 | 3×4 | 256 |
| 16 | 4×4 | 256 |
| 32 | 4×8 | 256 |

`--grid-rows`, `--grid-cols`, and `--summa-bk` are optional for ordinary runs. If only one grid dimension is provided, the other is inferred. The executable receives the selected values through `MGXBENCH_GRID_ROWS`, `MGXBENCH_GRID_COLS`, and `MGXBENCH_SUMMA_BK`. For an explicit grid, use:

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 2d \
              --size 8192 \
              --ranks 8 \
              --grid-rows 2 \
              --grid-cols 4 \
              --summa-bk 256 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 \
              --repeats 3 \
              --output results/rect-2x4
```

### 4.5 Select the compute backend and memory mode

Allocate four GPUs on one node. This example compares MPI host buffers (`MMM`) and NCCL collectives (`NNN`) with a 2×2 grid and BK=256. Ensure grid dimensions divide N and multiply to the rank count.

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 2d \
              --size 4096 \
              --ranks 4 \
              --grid-rows 2 \
              --grid-cols 2 \
              --summa-bk 256 \
              --compute-backend cublas \
              --memory explicit \
              --libraries MMM NNN \
              --warmup 1 \
              --repeats 3 \
              --build-dir build \
              --output results/guide-measured
```

| Option | Purpose |
|---|---|
| `--memory explicit` | Explicit allocation and transfers |
| `--memory managed` | CUDA-managed allocation |
| `--memory unified` | Unified memory access mode |
| `--memory AUTO` | Select among calibrated memory modes |

Compare memory modes with the same backend and grid:

```bash
[username ~]$ for MEMORY in explicit managed unified; do
              python3 benchmark.py \
                  --decomposition 2d \
                  --size 16384 \
                  --ranks 4 \
                  --grid-rows 2 \
                  --grid-cols 2 \
                  --summa-bk 256 \
                  --libraries MMM NNN SSS \
                  --compute-backend cublas \
                  --memory "$MEMORY" \
                  --warmup 2 \
                  --repeats 3 \
                  --output "results/memory/$MEMORY"
              done
```

<a id="memory-preflight"></a>
### 4.6 Enable Memory Preflight

Omitting `--memory-preflight` has the same effect as passing `--memory-preflight off`. A measured run goes directly to device initialization and allocation. Native allocation and CUDA errors are still reported. A run with the policy `off` emits no `MGX_PREFLIGHT` records. Rebuild the native executables if the current build lacks the `memory-preflight-bypass-v1` capability.

| Policy | Behavior |
|---|---|
| `off` | Skip preventive memory feasibility assessment. This is the default. |
| `auto` | Apply the standard preventive capacity checks using available evidence. |
| `strict` | Require capacity evidence and enforce the safety budget. |
| `warn` | Report potential capacity issues while still enforcing the policy's hard limits. |

To inspect feasibility before measuring, pair `--preflight-only` with `--memory-preflight auto`, `strict`, or `warn`.

```bash
python3 benchmark.py --decomposition 1d --size 4096 --ranks 4 \
    --libraries MMM --compute-backend cublas --memory explicit \
    --memory-preflight strict --preflight-only --output results/memory-preflight
```

`--memory-safety-margin FRACTION` sets an assessment margin in `[0, 1)`. `--max-host-memory-mib` supplies a host budget per node. `--allow-oversubscription` configures managed-memory screening. Choose an enabled policy for these settings to affect the preventive assessment. `--memory-report PATH` exports the selected policy even with preflight disabled.

`benchmark.json` and `autotuning_prediction.json` record `memory_preflight_policy` and `memory_preflight_enabled`. The `memory_preflight` array in `benchmark.json` contains runtime evidence. With `off`, the array is empty and entries in measured results and predictive rankings use the memory capacity class `NOT_EVALUATED`. The benchmark CLI applies its selected policy to the native child process. A standalone invocation of a native binary uses its own runtime configuration.

<a id="outputs"></a>
## 5. Read Results and Generate Reports

Each invocation creates a unique UTC-based run directory:

```text
results/1d/
└── runs/
    └── <run-id>/
        ├── benchmark.csv
        ├── benchmark.json
        ├── MMM_0.log
        ├── ...
        └── plots/               
            ├── report.html
            ├── report.md
            ├── summary.csv
            ├── <figure>.png
            └── <figure>.pdf
```

Runs are preserved. CSV contains successful, validated summaries; JSON includes `samples_s`, failures, and environment metadata. Logs include warmups and failures.

| Field | Interpretation |
|---|---|
| `mean_s` | Mean execution time in seconds; lower is better |
| `median_s` | Median sample time |
| `p95_s` | 95th percentile of execution times |
| `stddev_s` | Population standard deviation |
| `cv_pct` | Relative dispersion: 100 × standard deviation / mean |
| `ci95_low_s`, `ci95_high_s` | Bounds of a bootstrap confidence interval for the mean |
| `gflops` | Effective throughput: 2N³ / (mean time × 10⁹) |
| `speedup_vs_MMM` | Mean time of the validated distributed MMM divided by the strategy's mean time in the same run |
| `validated` | Indicates successful numerical validation |
| `original_inner_loops` | Number of inner iterations per launch |

GFLOP/s measures effective throughput for the timed region, including covered communication costs. It is not hardware peak or isolated kernel performance.

The terminal summary ranks validated strategies by mean time and highlights the fastest result. Speedup shows the observed ratio against the distributed MMM from the same run, including strategies with different data placement or effective memory. CSV and JSON mark these ratios with `speedup_vs_MMM_scope: same-run`.

### 5.1 Regenerate reports

```bash
[username ~]$ python3 configuration/plot_benchmark.py \
              --input results/sweep-4gpus \
              --output results/sweep-4gpus/report
```

Reports are generated from saved data; no rerun is needed. Filter by configuration:

```bash
[username ~]$ python3 configuration/plot_benchmark.py \
              --input results/1d results/2d \
              --size 4096 \
              --ranks 4 \
              --output results/comparison-N4096-p4
```

Additional filters include `--environment-id` and `--label`. A report is regenerated when its output directory is reused; choose another directory to preserve earlier reports.

### 5.2 Available plots

| Plot | Organization and requirements |
|---|---|
| Mean execution time | Bars by model, N, and p; error bars show standard deviation |
| Throughput | Effective GFLOP/s by model |
| Speedup relative to MMM | Bars by model for each N and p; requires MMM |
| Execution-time distribution | Box plots; requires individual samples |
| Execution time vs. N | Curves by model, separated by decomposition and p; requires multiple N values |
| Strong scaling | Speedup and efficiency vs. p; fixed N and a single-GPU reference |
| Weak scaling | Efficiency vs. p; properly labeled campaign and compatible per-GPU work |

<a id="campaigns"></a>
## 6. Run Benchmark Campaigns and Scaling Studies

### 6.1 Vary matrix size: `sweep` mode

Run five sizes, seven models, and both decompositions on four GPUs:

```bash
[username ~]$ python3 configuration/run_campaign.py \
              --mode sweep \
              --decompositions 1d 2d \
              --sizes 2048 4096 8192 16384 32768 \
              --ranks 4 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 \
              --repeats 3 \
              --output results/sweep-4gpus \
              --label sweep-4gpus
```

To benchmark only 1D, use `--decompositions 1d`. To select specific models, for example, use `--libraries MMM NNN SSS`. Include MMM when you need speedup relative to MPI-SYNC.

### 6.2 What happens when the campaign finishes

Find the consolidated report here:

```text
results/sweep-4gpus/
├── runs/
│   └── <run-id>/...
└── report/
    ├── report.html
    ├── report.md
    ├── summary.csv
    └── <figures>.png / <figures>.pdf
```

The final campaign report is automatic. Add `--plot` only if you also want individual reports.

Campaign defaults: both decompositions, 1 and 4 ranks, and the five sizes above. Specify them explicitly for reproducibility. Benchmark options such as `--libraries`, `--warmup`, `--repeats`, `--environment`, `--build-dir`, and `--launcher-args` are forwarded.

<a id="scaling"></a>
### 6.3 `Strong` scaling: fixed N, more GPUs

```bash
[username ~]$ python3 configuration/run_campaign.py \
              --mode strong \
              --sizes 8192 \
              --ranks 1 4 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 \
              --repeats 3 \
              --output results/strong \
              --label strong-N8192
```

Use exactly one N. Compare times for the same model and decomposition. For 2D, ensure `Pr × Pc = p` and N is divisible by both grid dimensions. The default grid is the closest factor pair to a square (4 → 2×2; 8 → 2×4; 12 → 3×4; 16 → 4×4).

$$
S(p)=\frac{T(1)}{T(p)},\qquad E(p)=\frac{S(p)}{p}\times100\%.
$$

### 6.4 `Weak` scaling: approximately constant computational work per GPU

Weak scaling keeps computational work per GPU approximately constant, not memory. N grows as $N(1)p^{1/3}$, rounded for valid decomposition. The example may require up to nine GPUs.

The runner aligns the theoretical size to the nearest valid multiple using
`d = lcm(--size-alignment, process-grid divisor)`. For 1D the divisor is `p`; for rectangular 2D grids, `N` must be divisible by both `Pr` and `Pc`. Verify that the installed campaign runner supports the updated rectangular-grid constraints before executing weak-scaling campaigns. The default is `--size-alignment 4`.

```bash
[username ~]$ python3 configuration/run_campaign.py \
              --mode weak  \
              --base-size 4096  \
              --decompositions 1d  \
              --size-alignment 4 \
              --libraries MMM NNN SSS  \
              --warmup 1 \
              --repeats 2 \
              --output results/weak \
              --label weak-N4096
```

Each campaign writes `<label>-size-manifest.csv` in the output directory,
with `N_theoretical`, `N_actual`, `work_per_gpu_ratio`, decomposition, and ranks.
The work ratio is `(N_actual/base_size)^3 / p`; values near 1 indicate
approximately constant floating-point work per rank. The alignment does not
make GPU memory usage constant. Confirm that the selected CUDA kernels accept
the aligned dimensions (including their tiling constraints) before long runs.

The runner rejects rounding choices that change the work per rank by more than $2.5%$. The plot allows at most a 5% variation between the largest and smallest $N^3 / p$ values, requires one configuration per $p$, a reference at $p = 1$, and a label beginning with `weak`. Weak-scaling efficiency is $E(p) = \frac{T(1)}{T(p)} \times 100\%$.

Configurations incompatible with the selected 2D process grid or divisibility requirements are reported and skipped. Missing data points are never fabricated.

<a id="methodology"></a>
## 7. Ensure Reproducibility

### 7.1 Samples and numerical validation

Warm-up runs are excluded from statistics. Each measured sample corresponds to one process launch; in 1D, it may represent the average of several inner iterations if requested. The default runner uses one iteration for both decompositions. A native 1D run without `MGXBENCH_INNER_LOOPS` retains ten iterations; set this variable to $1$ for comparable profiling.

The numerical validation described for this version uses constant-valued matrices and an analytically expected result. It is not equivalent to a comprehensive test suite with random inputs. The timed regions retain the scope defined by each algorithm. For more comprehensive validation, future tests should include identity matrices, seeded random matrices, distinct block-wise patterns, and absolute/relative error checks against a trusted reference implementation. These additional tests are recommendations, not features claimed to be implemented in this version.

The confidence interval uses a percentile bootstrap of the mean, with $2,000$ resamples and a fixed random seed; it is not computed for a single sample. A small number of repetitions yields fragile estimates. Three repetitions are useful for testing the workflow; increase this to $10$ or $30$ depending on the objective and observed variability. Additional repetitions do not fix an unstable environment.

### 7.2 Grouping results

Reports group only data with compatible `environment_id`, `label`, and inner-iteration counts. Each comparison also accounts for decomposition, model, N, and p. Repeated runs of the same configuration combine their raw samples. Duplicate CSV summaries without samples are rejected because the underlying distribution cannot be reconstructed.

JSON takes precedence over an adjacent CSV; overlapping entries are deduplicated. Older files without environment metadata are isolated by directory to avoid invalid comparisons. If a curve or comparison is missing, check these fields before assuming a plotting error.

### 7.3 Record the environment

Use `examples/environment.json` as a template and fill in the GPU, CPU, nodes, interconnect, CUDA/MPI/NCCL/NVSHMEM versions, and build configuration:

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 1d \
              --size 4096 \
              --ranks 4 \
              --libraries MMM NNN \
              --warmup 2 \
              --repeats 3 \
              --environment examples/environment.json \
              --output results/sdumont
```

The file must contain a JSON object. Example fields containing `null` must be replaced with actual values. Automatic collection records available information about the launch host, GPU topology, CUDA compiler, MPI, modules, selected communication variables, resource allocation, and executable hashes. Failed queries remain `null`; this is not an inventory of every node.

The environment identifier is strict: changes to the GPU, host, runtime, allocation, or binaries may split results into separate groups. Supplying the same JSON file does not force different environments to be treated as identical. For scaling studies, maintain a fixed allocation and controlled process placement whenever possible.

<a id="profiling"></a>
## 8. Profile Execution

To capture an execution profile within a GPU allocation, run:

```bash
[username ~]$ export MGXBENCH_PROFILE_DIR="$PWD/results/profile-1d-N8192-p4-NNN-$(date -u +%Y%m%dT%H%M%S)"
[username ~]$ export MGXBENCH_INNER_LOOPS=1
[username ~]$ mpirun -np 4 bash tools/profile_rank.sh "$PWD/build/mm_1d" auto 8192 NNN
```

The wrapper saves one capture per rank. For `.qdrep` captures:

```bash
[username ~]$ nsys stats "$MGXBENCH_PROFILE_DIR/rank-0.qdrep"
[username ~]$ python3 configuration/plot_nsys_stats.py "$MGXBENCH_PROFILE_DIR/rank-0.qdrep" \
              --output-dir "$MGXBENCH_PROFILE_DIR/stats/rank-0" \
              --top 15
```

Use `.nsys-rep` instead of `.qdrep` when required by your Nsight version. The plotting script exports statistics and produces PNG/PDF charts without a GUI.

### 8.1 Export CSV Manually, Then Generate Plots

```bash
[username ~]$ nsys stats --report gpukernsum --format csv --output "$MGXBENCH_PROFILE_DIR/rank-0" "$MGXBENCH_PROFILE_DIR/rank-0.qdrep"
[username ~]$ python3 configuration/plot_nsys_stats.py "$MGXBENCH_PROFILE_DIR/rank-0_gpukernsum.csv" --top 15
```

The first command exports CSV; the second plots it. If needed, replace `gpukernsum` with `cuda_gpu_kern_sum` in both report names and paths.

The script expects **a CSV kernel summary** with `Name` or `Kernel Name` and a column containing both `Time` and `%`. An aligned terminal table or multiple concatenated reports do not meet this format. Text preceding the CSV header is tolerated. Rows with invalid names or percentages are skipped with a warning; analysis fails if no valid data remains.

Additional options: `--report gpukernsum`, `--report cuda_gpu_kern_sum`, `--nsys /path/to/nsys`, `--timeout 600`. Nsight does not need to be installed or run when the input is already a CSV file.

For NVTX ranges, use the build in Section 2.3. They identify matrix distribution, panel preparation and DGEMM launches. Disable profiling during calibration.

<a id="autotuning"></a>
## 9. Calibrate, Predict and Validate

Build first and use compatible GPU, runtime, binary, and allocation settings for calibration and prediction. For cross-configuration selection, repeat calibration for each intended GPU count, node layout, memory mode and compute backend; save each model separately. The signature checks GPU model/driver, executable SHA256, ranks, decomposition, CUDA visibility, and recorded SLURM fields; it is not a complete topology fingerprint.

```bash
[username ~]$ python3 -m autotuning.predictive calibrate --help
[username ~]$ python3 -m autotuning.predictive auto --help

```

Calibration accepts validated, positive, finite median times from matching reports without failures. Each candidate needs at least two distinct sizes. Candidates are libraries in 1D and `(library, grid_rows, grid_cols, summa_bk)` in 2D.

Save models by machine, architecture, and GPU count with `--model`, e.g. `autotuning/models/sdumont/v100/4gpus/calibration-2d-4gpu.json`. Prediction searches `autotuning/models/` recursively by default; `--auto-model` selects a file or directory.

Calibration models retain their existing format. MGXBench derives the placement of C from the decomposition and communication strategy, so existing models can participate without a separate placement field.

### 9.1 Calibrate 1D

```bash
[username ~]$ python3 -m autotuning.predictive calibrate \
              --decomposition 1d  \
              --ranks 4 \
              --sizes 1024 2048 4096 8192 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2  \
              --repeats 3 \
              --model autotuning/models/calibration-1d-4gpus.json \
              --output results/auto_calibration_1d

```

Ensure N is divisible by ranks. This calibration requests 28 combinations, 84 measured launches and 56 warmups. N=16384 is outside the training range.

### 9.2 Calibrate 2D

Start with the following five-size campaign (90 configurations). Expand to all seven libraries and eleven sizes for the full 462-configuration study.

```bash
[username ~]$ python3 -m autotuning.predictive calibrate \
              --decomposition 2d \
              --ranks 4 \
              --sizes 2048 4096 6144 8192 12288 \
              --grids 1x4 2x2 4x1 \
              --bks 128 256 \
              --libraries MMM NNN SSS \
              --compute-backend cublas \
              --memory explicit \
              --warmup 2 \
              --repeats 3 \
              --model autotuning/models/topology-calibration-2d-4gpus.json \
              --output results/topology-calibration
```

A valid grid satisfies `rows × cols = ranks`; all calibration sizes must be divisible by both dimensions. Without `--grids`, calibration enumerates valid factor grids. Alternatively, use `--grid-rows 2 --grid-cols 2` to calibrate one grid. Use either grid-selection form, not both.

Prediction ranks all compatible calibrated grids and BK values by default. Add `--grid-rows 2 --grid-cols 2` to restrict the grid to 2×2 and `--summa-bk 256` to restrict the panel width.

### 9.3 Choose a prediction method

| Option | Data used per candidate | Model |
|---|---|---|
| `extrapolation`, `power-law` | Two or more sizes | Local power law in log-log space |
| `ml` | Four or more sizes | Ridge regression on execution time |
| `physical` | Four or more sizes | Least squares on execution time |
| `AUTO` | Five or more sizes per candidate to compare methods | Selects among eligible methods using held-out sizes |
| `topology` | Four or more sizes and measured latency and bandwidth | Communication cost plus a fitted compute term |

For `extrapolation`, the implementation computes:

$$
p = \operatorname{clip}\left(\frac{\log(T_2/T_1)}{\log(N_2/N_1)},0,4\right),
\qquad \widehat T(N)=T_1(N/N_1)^p.
$$

For an already measured size, it returns the stored time or the median of duplicate measurements. For interpolation it uses the neighboring sizes. For extrapolation it uses the two smallest or the two largest available sizes. For the complete 1D example, prediction at 16384 uses 4096 and 8192. For the five-size 2D example, it uses 8192 and 12288.

The `ml` and `physical` methods use the features $x^2$ and $x^3$, with $x = N/N_{\mathrm{max}}$ and $N_{\mathrm{max}}$ the largest fitted size for that candidate. Ridge uses standardized features, an intercept and `alpha=0.1`, and runs with the Python standard library. The `physical` least-squares implementation uses NumPy.

Depending on available data, `AUTO` compares a log-log power law, a physical regression with N² and N³ terms, Ridge regression, and a topology model. It evaluates methods on common folds ordered by matrix size. Each fold trains on sizes smaller than its evaluation size. `power-law` is an alias for `extrapolation`. A common fold needs at least four training sizes and a fifth for evaluation. The four-size pilot used the log-log fallback. In the ranking, `model_selection` records the methods, errors, fold count, and reason for selection or fallback.

The version 2 calibration signature records the binary SHA-256 digest, GPU architecture and driver, environment versions and settings, allocation geometry, local topology, and measurement protocol. Prediction requires a compatible model. Legacy calibrations remain available as historical evidence. To recover an interrupted calibration, consult `python3 -m autotuning.predictive recover --help` and retain the original `benchmark.json` and `calibration-signature.json` files.

For an uncalibrated target, the report includes `prediction_interval_s` when at least three rolling holdouts yield valid predictions. The bounds scale the point prediction by the empirical 90th percentile of absolute log errors observed when predicting successively larger held-out sizes. Coverage at the target depends on how well these calibration errors represent the target conditions.

### 9.4 Predict and run an unseen size

Use a calibration compatible with the current environment and the four-GPU allocation.

```bash
python3 benchmark.py \
    --decomposition 1d \
    --size 32768 \
    --ranks 4 \
    --libraries AUTO \
    --compute-backend AUTO \
    --memory AUTO \
    --prediction-model extrapolation \
    --auto-model autotuning/models/calibration-1d-4gpus.json \
    --output results/auto_prediction_extrapolation_1d
```

Use `AUTO` as the sole value of `--libraries`. With library, compute backend, and memory all set to `AUTO`, the search spans eligible calibrated combinations in all three dimensions. It evaluates each candidate using its own calibration observations, orders the forecasts by the selected objective with deterministic tie-breaking, and saves the ranking before measuring the winner. Run AUTO inside the allocation needed by the selected configuration. A failed launch is recorded for that configuration and AUTO ends without trying another candidate.

Both `benchmark.py` and `python3 -m autotuning.predictive auto` measure the selected candidate by default. `--auto-validate` explicitly requests that execution. Use `--predict-only` to inspect the forecast or compare possible allocations without launching GEMM. `--offline-profile` also produces forecasts only, using archived calibration context.

Predictive `AUTO` defaults to `--memory-preflight off`. Select an explicit policy for memory-aware candidate screening and for runtime capacity evidence during measurement. Combine an enabled policy with `--preflight-only` to assess capacity without timing GEMM. [Memory capacity options](#memory)

**Global Multi-Dimensional Predictive Autotuning** ranks eligible candidates together across input placements, gathered (`root`), distributed and replicated outputs, and effective memory contracts. Use `--output-distribution` when the application requires a particular placement of C. Calibration compatibility checks still apply, including the measurement protocol. The ranking orders configurations by the requested objective. Use matching contracts for a semantically equivalent performance comparison.

Each prediction writes `<output>/autotuning_prediction.json`:

| Field | Meaning |
|---|---|
| `best` | Selected configuration, predicted seconds, extrapolation flag, and experimental metadata |
| `ranking` | Predictions ordered by the selected objective, with `input_distribution`, `output_distribution`, and `memory_comparison_contract` per candidate |
| `prediction_model` | Prediction method actually used |
| `mixed_input_placements`, `mixed_output_placements`, `mixed_memory_contracts` | Whether the ranking spans different contracts along each dimension |
| `candidate_exclusions` | Candidate-level exclusion reasons |
| `speedup_vs_MPI_predicted` | Predicted MMM time divided by the best time when a comparable MMM baseline is available |
| `status`, `measured` | Outcome of prediction or execution and whether a validated measurement was obtained |
| `validation` | Execution outcome and benchmark report. A successful distributed measurement reports `median_s`, `predicted_s`, `absolute_error_s`, and `absolute_error_percent`. |
| `architecture_id` | Matched calibration/environment signature identifier |

The displayed improvement is `(1 - 1/speedup) × 100%`. These are predictions, not measured speedups. Both Ridge and the power-law method report `extrapolated=true` when the target lies outside a candidate's observed size range.

### 9.5 Validate predictions before feedback

AUTO saves `prevalidation_prediction.json` before running the winner. The recorded error measures forecast accuracy for that configuration. To evaluate selection quality, freeze the predictions and use an independent allocation to measure all candidates needed to establish the fastest observed configuration. Save those measurements in a separate output directory. Use `--auto-validate --auto-feedback` when the goal is to update the calibration after evaluation.

Evaluate:

- Prediction error (%) = `100 × abs(T_predicted - T_measured) / T_measured`.
- Selection regret (%) = `100 × (T_selected - T_best) / T_best`, using measured times.
- Energy savings (%) = `100 × (1 - E_selected / E_baseline)`.

For a prediction accuracy experiment, save a copy of the model before any `--auto-feedback` run. Keep the calibration signature, prevalidation prediction, and measured report together to identify the hardware, binary, execution settings, and placement of C.

### 9.6 Recover and troubleshoot

| Symptom | Action |
|---|---|
| `No compatible calibrated candidates` | Calibrate in the current allocation, or point `--auto-model` at compatible models. Verify sample count, decomposition, grid, and target divisibility. |
| Signature mismatch | Restore the correct calibration or recalibrate under the current build/allocation. |
| Different measurement protocols | Use calibrations that share a measurement protocol. For a new campaign, use the same warmups, repeats, timing mode, and other protocol settings across candidates. |
| Selected configuration cannot run in the current allocation | Use `--predict-only` to compare allocation sizes, then run within an allocation that matches the selected configuration. |
| Missing NumPy with `physical` | Install NumPy in the executing Python environment or select a different prediction method. |
| Calibration produces no valid candidates | Inspect `<output>/calibration_logs/` and benchmark failures; the partial file preserves progress without replacing a previous valid model. |

Calibration stores matching benchmark reports under `<output>/runs/`, launch commands/stdout/stderr under `<output>/calibration_logs/`, and accepted data in the model JSON. It writes a `.partial.json` checkpoint after each candidate and replaces the requested model only when at least one candidate is eligible. The JSON stores empirical samples; Ridge is fitted when prediction runs, rather than stored as a serialized estimator.

For cluster launch placement, calibration accepts `--launcher`, `--launcher-args`, and `--build-dir`. Use scheduler-compatible placement for all calibration and validation runs. GPU-memory or transport failures are failed measurements, not evidence that a candidate is inherently slow.

The measured runner's `--retries` covers launcher failures and timeouts. Use `autotuning.predictive recover` to rebuild a calibration from completed run reports after an interrupted campaign.

<a id="objectives"></a>
## 10. Select Objectives and Apply Resource Constraints

| Option | Effect |
| --- | --- |
| `--objective time` | Minimizes predicted execution time |
| `--objective gpu-seconds` | Minimizes requested GPUs multiplied by predicted execution time |
| `--objective pareto` | Finds the nondominated candidates for time and GPU-seconds |
| `--pareto-policy balanced` | Selects a frontier point with equal weights on normalized time and GPU-seconds |
| `--objective energy` | Minimizes predicted GPU energy using compatible power measurements |
| `--max-gpus` and `--max-nodes` | Limit resources used for candidate selection |
| `--deadline SECONDS` | Sets a deadline for the timed region used during calibration |

The default Pareto policy selects the fastest point on the frontier. `--deadline-policy point` compares the point estimate to the deadline. `--deadline-policy upper-bound` requires independent, compatible evidence for the upper bound. The code requires at least ten allocations to construct the interval and ten separate allocations to evaluate it, all disjoint from training allocations. Descriptive intervals based on training sizes alone are ineligible.

Run these commands from the project root with compatible calibrations for the candidate GPU counts, node layouts, decompositions, compute backends, and memory modes. The examples use `--predict-only` to explore resource choices before allocating GPUs for a measured run.

```bash
[username ~]$ predict() {
            python3 benchmark.py \
                --size 16384 \
                --libraries AUTO \
                --predict-only \
                --decomposition AUTO \
                --compute-backend AUTO \
                --memory AUTO \
                --ranks 4 \
                --rank-options 1 4 \
                --node-options 1 \
                --gpus-per-node-options 1 4 \
                --auto-model autotuning/models/ \
                "$@"
}

[username ~]$ predict --objective time --output results/auto-time
[username ~]$ predict --objective gpu-seconds --output results/auto-gpu-seconds
[username ~]$ predict --objective pareto --output results/auto-pareto
[username ~]$ predict --objective time --max-gpus 4 --max-nodes 1 --output results/auto-resource-limits
[username ~]$ predict --objective gpu-seconds --deadline 2.0 --deadline-policy point --output results/auto-deadline
```


### 10.1 Combine objectives and constraints

For `N=32768`, balance time and GPU-seconds with a five-second deadline, at most eight GPUs, two nodes, and distributed output.

```bash
[username ~]$ python3 benchmark.py \
              --size 32768 \
              --libraries AUTO \
              --predict-only \
              --decomposition AUTO \
              --compute-backend AUTO \
              --memory AUTO \
              --ranks 4 \
              --rank-options 1 4 8 \
              --node-options 1 2 \
              --gpus-per-node-options 1 4 \
              --auto-model models/ \
              --output-distribution distributed \
              --objective pareto \
              --pareto-policy balanced \
              --max-gpus 8 \
              --max-nodes 2 \
              --deadline 5.0 \
              --deadline-policy point \
              --output results/auto-constrained
```

Inspect `results/auto-constrained/autotuning_prediction.json` for the selected candidate and ranking. If no candidate meets the constraints, revise the limits or obtain additional compatible calibrations. The example does not assume a measured result at this size.

<a id="memory"></a>
## 11. Apply Memory Capacity Constraints

The examples in this section opt in to Memory Preflight. `--max-hbm-occupancy`, `--hbm-safety-margin`, and `--gpu-memory-mib` apply the most restrictive HBM budget. `--max-host-memory-mib` limits estimated host memory use per node. Estimates cover fixed buffers, panels, managed memory, the NVSHMEM symmetric heap, and host buffers. `--allow-oversubscription` requires a known HBM capacity, a host-memory budget, and fixed allocations that fit on the GPU. Verify the job's available RAM and managed-memory migration support before running an oversubscription case.

| Option | Purpose |
|---|---|
| `--max-hbm-occupancy` | Limit estimated HBM occupancy |
| `--hbm-safety-margin` | Reserve HBM headroom |
| `--gpu-memory-mib` | GPU capacity in MiB |
| `--max-host-memory-mib` | Host memory budget per node in MiB |
| `--allow-oversubscription` | Consider investigational candidates exceeding HBM capacity |

Check the installed CLI for the accepted units of occupancy and safety margin; this guide does not establish them.

### 11.1 Santos Dumont: illustrative memory budget

```bash
[username ~]$ python3 benchmark.py \
              --size 65536 \
              --libraries AUTO \
              --predict-only \
              --decomposition AUTO \
              --compute-backend AUTO \
              --memory AUTO \
              --ranks 4 \
              --rank-options 4 8 16 \
              --node-options 1 2 4 \
              --gpus-per-node-options 4 \
              --auto-model models/ \
              --objective time \
              --memory-preflight auto \
              --gpu-memory-mib 32768 \
              --max-host-memory-mib 262144 \
              --output results/auto-memory-sdumont
```

### 11.2 JUPITER: illustrative memory budget

```bash
[username ~]$ python3 benchmark.py \
              --size 131072 \
              --libraries AUTO \
              --predict-only \
              --decomposition AUTO \
              --compute-backend AUTO \
              --memory AUTO \
              --ranks 4 \
              --rank-options 4 8 16 \
              --node-options 1 2 4 \
              --gpus-per-node-options 4 \
              --auto-model models/ \
              --objective gpu-seconds \
              --memory-preflight auto \
              --gpu-memory-mib 114440 \
              --max-host-memory-mib 524288 \
              --output results/auto-memory-jupiter
```

### 11.3 Investigate oversubscription

```bash
[username ~]$ python3 benchmark.py \
              --size 163840 \
              --libraries AUTO \
              --predict-only \
              --decomposition 2d \
              --compute-backend cublas \
              --memory managed \
              --ranks 4 \
              --rank-options 4 8 16 \
              --node-options 1 2 4 \
              --gpus-per-node-options 4 \
              --auto-model models/ \
              --objective time \
              --memory-preflight auto \
              --gpu-memory-mib 114440 \
              --max-host-memory-mib 524288 \
              --allow-oversubscription \
              --output results/auto-oversubscription
```

| Estimated HBM occupancy | Class |
|---|---|
| Up to 80% | Conventional |
| Above 80% through 100% | Near-limit |
| Above 100% | Investigational oversubscription |

Oversubscription is not a guarantee of execution. Fixed allocations must fit and the host budget and migration support must be verified.

Use the actual available memory in your allocation; the budgets above are illustrative.

<a id="energy"></a>
## 12. Measure and Optimize GPU Energy

GPU energy is the integral of power over the timed region. With average power per GPU, `E ≈ p × P_avg × T` (joules). This excludes CPU and other system energy.

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 2d \
              --size 32768 \
              --ranks 4 \
              --libraries MMM NNN SSS \
              --compute-backend cublas \
              --memory explicit \
              --warmup 2 \
              --repeats 10 \
              --output results/energy-calibration
```

Collect timestamped GPU power while running the benchmark, on every participating node. For example, start the following in a separate terminal on each node before the benchmark and stop it afterward.

```bash
[username ~]$ nvidia-smi --query-gpu=timestamp,index,power.draw --format=csv,nounits -lms 100 > "gpu-power-$(hostname).csv"
```

Collect on every participating node, identify each timed region, and associate samples with the candidate and calibration signature. The CSV is raw telemetry, not a ready-to-use metrics JSON. `autotuning.energy.integrate_gpu_power` integrates timestamped samples; ensure full interval coverage.

For energy estimates, use `--energy-metrics` to provide measured average per-GPU power tied to the calibration signature and candidate configuration. Use `--gpu-power-w` when one measured power value applies to the candidates under comparison. `autotuning.energy.integrate_gpu_power` integrates timestamped samples per device and requires coverage from the start to the end of execution. The result describes GPU energy and uses measured power.

The metrics JSON schema is not specified in this guide; confirm it in the installed source.

### 12.1 Predict energy

Using the Bash function from Section 10:

```bash
[username ~]$ predict --objective energy --gpu-power-w 220 --output results/auto-energy
[username ~]$ predict --objective energy --energy-metrics models/energy-metrics.json --output results/auto-energy-measured
```

With identical power across candidates, energy ranking is equivalent to GPU-seconds ranking. Do not substitute TDP for measured power.

Illustrative comparison (not measured results):

| GPUs | Time (s) | W/GPU | GPU-seconds | Energy (J) |
|---:|---:|---:|---:|---:|
| 1 | 40 | 250 | 40 | 10000 |
| 4 | 12 | 210 | 48 | 10080 |
| 8 | 6 | 180 | 48 | 8640 |
| 16 | 4 | 160 | 64 | 10240 |

Time selects 16 GPUs, GPU-seconds selects 1 GPU, and energy selects 8 GPUs in this example.

<a id="topology"></a>
## 13. Use Topology-aware Prediction

### 13.1 Automatic Hardware Topology Discovery and Communication Calibration

The probes are enabled by default in a fresh CMake build. Use the paths reported by CMake, or select a probe directory explicitly when using a separate build. Run discovery and communication calibration inside a GPU allocation. One GPU produces a hardware inventory. Measuring communication between GPUs requires at least two GPUs. Use the same launcher, launcher arguments, and rank layout for the topology and GEMM calibrations. [Build configuration and cache migration](#build-configuration)

**1. Discover hardware and measure communication**

```bash
python3 benchmark.py \
    --topology-calibrate \
    --ranks 4 \
    --output autotuning/models/topology-metrics.json
```

`--topology-calibrate` uses one rank per GPU. The command runs the hardware and communication probes and writes a JSON file. It needs only the allocation and probe binaries. The default output is `autotuning/models/topology-metrics.json`. The writer creates missing directories and publishes the validated JSON atomically at a new path. In conventional GEMM mode, `--decomposition`, `--size`, and `--ranks` are required, and `--output` selects a results directory.

| Topology calibration option | Purpose |
|---|---|
| `--ranks` | MPI ranks and GPUs to probe, one rank per GPU. |
| `--output` | Path to the metrics JSON file. |
| `--topology-probe-dir` | Directory containing the probe binaries. Defaults to `--build-dir`, with `build-probes` as a fallback. |
| `--topology-warmup`, `--topology-repeats` | Warmup and recorded repetition counts. Defaults are 5 and 20. |
| `--topology-message-sizes` | At least three distinct payload sizes in bytes. Each must be from 1 byte to 128 MiB. |
| `--launcher`, `--launcher-args` | Launcher and placement arguments. |
| `--libraries` | Limit the probes to supported strategies. Omit it to probe available strategies. |
| `--grid-rows`, `--grid-cols` | Use a 2D communicator grid with `rows × cols = ranks`. |
| `--auto-model` | Bind the metrics directly to a compatible signed GEMM calibration. Omit it to acquire an independent hardware profile. |

The standalone `python3 autotuning/calibrate_topology.py` interface remains available for existing scripts, including explicit `--auto-model` and its existing probe flags. With `--auto-model` omitted, both commands acquire a hardware profile. The terminal summary identifies unavailable paths and reports measured collective ranges by communicator scope.

An independent acquisition uses the full MPI communicator and generates a 1D profile by default. Supply `--grid-rows` and `--grid-cols` to generate a 2D profile with coefficients for the active SUMMA axes. Select a grid explicitly when the supplied GEMM calibration lists multiple grids. Multi-node discovery uses one Slurm task per node and requires the same GPU count on each node. The configured MPI launcher determines which collective communicators span nodes.

The node inventory records the CUDA device model, architecture, UUID and PCI bus ID, the peer-access matrix, and available NVIDIA, NUMA, and network topology data. The CUDA probe measures unidirectional and bidirectional GPU pairs on each node for peer-enabled transfers and transfers staged through pinned host memory. Bidirectional bandwidth counts both payloads. The smallest unidirectional message provides the latency proxy for its path. Missing peer access is recorded for the affected GPU pair.

Collective probes cover `MMM` with MPI host buffers, `CCC` with CUDA-aware MPI, `NNN` with NCCL, and `SSS` when the NVSHMEM probe is built and supported. The generator has no strategy-specific probe for `YYY`, `XXX`, or `WWW`. A point-to-point bandwidth measurement alone cannot supply a missing collective coefficient.

**2. Calibrate GEMM performance**

```bash
python3 -m autotuning.predictive calibrate \
    --decomposition 1d \
    --ranks 4 \
    --sizes 4096 8192 12288 16384 \
    --libraries CCC NNN \
    --compute-backend cublas \
    --memory explicit \
    --warmup 1 \
    --repeats 2 \
    --build-dir build \
    --model autotuning/models/topology-cali-4gpus.json \
    --output results/calibration/topology
```

**3. Predict and measure the winner**

Use the topology metrics with the compatible GEMM model. This 1D example ranks candidates and measures the winner in the current allocation. For a forecast to freeze before independent validation, add `--predict-only`.

```bash
python3 benchmark.py \
    --decomposition 1d \
    --size 32768 \
    --ranks 4 \
    --libraries AUTO \
    --compute-backend cublas \
    --memory explicit \
    --topology-metrics autotuning/models/topology-metrics.json \
    --auto-model autotuning/models/topology-cali-4gpus.json \
    --objective time \
    --prediction-model topology \
    --output results/prediction/topology
```

**4. Validate predictions on independent evidence**

Freeze the target forecasts and measure every candidate in a separate compatible allocation to evaluate the ranking. `--auto-validate` explicitly requests the measurement that AUTO performs by default. It records the forecast and errors for the winner. [Model comparison and independent scoring](#132-compare-prediction-models)

**5. Apply adaptive feedback when requested**

Use `--auto-validate --auto-feedback` with the same measurement protocol as the calibration to append a validated observation. With the training example above, use `--warmup 1 --repeats 2` for feedback. The `feedback` section records the preserved original model as `original_snapshot` and the new observation as `observation`. Use a copy of the calibration for an adaptive run and keep the frozen predictions for reproduction. Evaluate the updated model with a separate held-out dataset. [Adaptive feedback and evaluation](#95-validate-predictions-before-feedback)

When reusing files from an earlier allocation, check that the recorded hardware identity and GEMM signature match the current execution. For an incompatible file, select a new output path and regenerate it. The `topology` model reports missing or incompatible evidence for the affected candidates.

The predictor reads `latency_us` in microseconds, `bandwidth_gb_s` in decimal GB/s, and `source` for each measured candidate strategy. The probe uses the smallest-payload median duration as a latency proxy and fits a transfer slope from the measured payload medians. Schema version 1 accepts aggregate coefficients. Version 2 can also record coefficients for the active row and column axes of a matching SUMMA grid. The communication term is zero for a single rank.

The generated JSON uses schema version 2. It includes `hardware` inventory and measurements by node and `acquisition` protocol and software versions. `hardware_profiles` stores measured collective coefficients by hardware identity, decomposition, and strategy for acquisitions made before GEMM calibration. `allocations[signature][strategy]` continues to identify coefficients measured against a signed GEMM calibration. Those files can include the signed `calibrations` and their hashes. Within each node, `physical_connectivity` and `pair_matrices` use local CUDA device order. The bandwidth matrices use the largest payload. Missing links or unavailable measurements have `null` matrix entries. The collective entries include rank placement, `communicator_scopes`, commands, probe binary hashes, individual times and summary statistics. Keep the full file so the fits can be audited.

The predictive model estimates communication time from the logical count of operations and payload bytes, then fits the remaining compute time from the GEMM calibration. The hardware link inventory, point-to-point copy tests, and MPI collective probes describe different observations. Match coefficients to the strategy, communicator, buffer type, and calibration signature used for prediction.

If prediction reports missing coefficients, check the strategy, process grid, and probe diagnostics. An unsupported path or an invalid timing fit makes the corresponding coefficient unavailable. The profile must match the signed GEMM calibration's GPU identity, allocation geometry, rank layout, topology, relevant runtime settings, and launcher. A replacement node can match when those attributes match. `--offline-profile` uses archived calibrations and compatible profiles to forecast without a live allocation.

If acquisition reports a missing or nonexecutable probe, check the CMake summary and the selected probe directory. Build the target for the allocated GPU architecture. For a cache with topology disabled, follow the [cache migration procedure](#build-configuration).

The acquisition can record available UCX device and transport information. UCX-tuned prediction still uses coefficients measured for the corresponding signed UCX configuration. The integrated acquisition uses the configured launcher environment.

### 13.2 Compare prediction models

Use the same calibration and target size for all methods. For a direct comparison, restrict the libraries to candidates with valid GEMM training observations and measured topology coefficients. The example uses `CCC` and `NNN`. Replace the list with the candidates common to your files.

```bash
[username ~]$ for MODEL in extrapolation ml topology; do
              python3 benchmark.py \
                  --decomposition 1d \
                  --size 32768 \
                  --ranks 4 \
                  --libraries CCC NNN \
                  --predict-only \
                  --compute-backend cublas \
                  --memory explicit \
                  --prediction-model "$MODEL" \
                  --topology-metrics autotuning/models/topology-metrics.json \
                  --auto-model autotuning/models/topology-cali-4gpus.json \
                  --objective time \
                  --output "results/prediction/$MODEL"
              done
```

For an independent assessment, pass the metrics JSON to `autotuning.evaluation freeze --topology` and save the snapshot before measuring the held-out target in a separate compatible allocation. Use `autotuning.evaluation score` with the raw benchmark reports. Report per-candidate prediction errors and ranking accuracy with the measured candidate set and the calibration and prediction costs. [Independent evaluation](docs/scientific_integrity/MODEL_ENERGY_SCALABILITY.md#nc06--avaliação-independente)

### 13.3 Integrated memory, energy and topology selection

Select a configuration for N=65536, minimizing GPU energy under memory, resource and deadline constraints:

```bash
[username ~]$ python3 benchmark.py \
              --size 65536 \
              --libraries AUTO \
              --predict-only \
              --decomposition AUTO \
              --compute-backend AUTO \
              --memory AUTO \
              --ranks 4 \
              --rank-options 4 8 16 \
              --node-options 1 2 4 \
              --gpus-per-node-options 4 \
              --auto-model models/ \
              --output-distribution distributed \
              --prediction-model topology \
              --topology-metrics models/topology-metrics.json \
              --energy-metrics models/energy-metrics.json \
              --objective energy \
              --memory-preflight auto \
              --gpu-memory-mib 114440 \
              --max-host-memory-mib 524288 \
              --max-gpus 16 \
              --max-nodes 4 \
              --deadline 30 \
              --deadline-policy point \
              --output results/auto-integrated
```

<a id="cleaning"></a>
## 14. Advanced Build Options and Maintenance

### 14.1 Experimental build and NVSHMEM options

For experiments in which matrix A is generated in panel-major order, use `-DMGXBENCH_PANEL_MAJOR_A=ON`. The synthetic data generator populates matrix A directly in the selected memory layout. Transforming an external input matrix already stored in row-major order would introduce additional overhead.

The experimental alternative `-DMGXBENCH_DIRECT_HOST_B=ON` reads the contiguous panel of matrix B directly from the root process's host matrix. Across five experimental runs with N = 8192 and explicit memory allocation on Santos Dumont, this alternative increased the median execution time of both MMM and NNN. Both layout options are disabled by default.

For the 2D decomposition, the WWW and SSS communication backends support `MGXBENCH_NVSHMEM_SOURCE_SLOTS=2` , enabling panels k and k+1 to be published in two alternating symmetric memory regions. The default value is 1. All processing elements (PEs) receive the configuration selected by rank 0.

The `MGXBENCH_VERIFY_PANEL_GENERATIONS=1` verification mechanism uses distinct values to differentiate panel generations and root processes, including the final partial panel. When two slots are enabled, the symmetric memory payload increases by one additional pair of A/B panels per rank.

### 14.2 Clean and rebuild

Remove compiled objects and binaries while retaining the CMake configuration:

```bash
[username ~]$ cmake --build build --target clean
```

If the project moved or you want a fresh CMake configuration, select a new build directory and specify the architecture of the target allocation. This example selects a V100 target.

```bash
[username ~]$ BUILD_DIR=build-v100 CUDA_ARCH=70 bash install.sh
```

Pass `--build-dir build-v100` to commands that use this build. Benchmark results stay in their output directories.

---


## Scientific integrity extension

The historical protocols and primary FP64 GEMM workload remain the reference. The scientific integrity documentation records output placement, classification of evidence, independent prediction evaluation, estimated and measured energy, and the isolated SDumont validation campaign. See [Scientific methodology](docs/scientific_integrity/SCIENTIFIC_METHODOLOGY.md) and [Reproducibility](docs/scientific_integrity/REPRODUCIBILITY_REPORT.md).

For a dedicated nonconstant validation run (four allocated GPUs):

```bash
python3 benchmark.py --decomposition 2d --size 1024 --ranks 4 \
  --libraries MMM YYY CCC XXX NNN WWW SSS --compute-backend cublas \
  --memory explicit --grid-rows 2 --grid-cols 2 --summa-bk 256 \
  --warmup 1 --repeats 3 --validation-mode index --output results/index-validation
```

Use `--validation-mode seeded --validation-seed 42` for the separate reproducible seeded protocol. The historical default is `constant` and does not need additional arguments. For a prospective evaluation, generate `autotuning.evaluation freeze` from calibration evidence before running the target, then use `score` against independent source reports.
