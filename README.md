<div align="center">
  <img src="img/logo.png" alt="MGXBench — Multi-GPU Execution Benchmark" width="800">

  [![Python CI](https://github.com/muriloboratto/MGXBench/actions/workflows/python-tests.yml/badge.svg)](https://github.com/muriloboratto/MGXBench/actions/workflows/python-tests.yml)
  [![CMake Validation](https://github.com/muriloboratto/MGXBench/actions/workflows/cmake-validation.yml/badge.svg)](https://github.com/muriloboratto/MGXBench/actions/workflows/cmake-validation.yml)
  ![Version](https://img.shields.io/badge/version-1.0.0-blue)
  ![CUDA](https://img.shields.io/badge/C%2B%2B-CUDA-76B900)
  ![Communication](https://img.shields.io/badge/communication-MPI%20%7C%20NCCL%20%7C%20NVSHMEM-00599C)
  ![HPC](https://img.shields.io/badge/computing-HPC-8A2BE2)
</div>

MGXBench is a C++/CUDA benchmarking framework for studying and optimizing **distributed dense matrix multiplication across NVIDIA GPUs**. It evaluates how matrix decomposition, communication backends, and communication–computation overlap affect performance on single- and multi-node HPC systems.

MGXBench supports **1D Row-Block** and **2D Block/SUMMA** decomposition, compares seven implementations based on MPI, CUDA-aware MPI, NCCL, and NVSHMEM, and provides a **predictive autotuner** that estimates execution times and selects among previously calibrated configurations without exhaustively running every candidate at the target problem size.

## Contents

- [Benchmark design](#benchmark-design)
- [Domain decomposition](#domain-decomposition)
- [Communication models](#communication-models)
- [Repository structure](#repository-structure)
- [Get Started](#-get-started)
  - [Initialization Modules](#️-initialization-modules)
  - [Installation](#-installation)
  - [Running](#️-running)
    - [1D Row-Block](#1d-row-block)
    - [2D Block/SUMMA](#2d-blocksumma)
    - [Main command-line arguments](#main-command-line-arguments)
  - [Outputs and performance metrics](#-outputs-and-performance-metrics)
  - [Documentation and tutorials](#documentation-and-tutorials)
  - [Validation](#-validation)
  - [Cleaning the build](#-cleaning-the-build)
  
## Benchmark design

MGXBench evaluates two complementary dimensions of distributed GPU execution:

- **Domain decomposition:** how matrices are partitioned and assigned to GPUs.
- **Communication model:** how matrix data is transferred and whether communication can overlap GPU computation.

The workload is dense matrix multiplication, $C = A × B$, with square matrices of order $N$. The Python runner (`benchmark.py`) orchestrates repeated runs of the CUDA executables, records timings and validation results, and exports CSV/JSON summaries.

## Communication models

![Communication models](img/communication-models.png)

The benchmark exposes the following library identifiers through `--libraries`:

| Code | Model | Main communication mechanism | Chunking | Intended overlap |
|:--:|---|---|---|---|
| `MMM` | **MPI-SYNC** | Blocking `MPI_Bcast` via host buffers | No | None |
| `YYY` | **MPI-ASYNC** | `MPI_Ibcast`, pinned host buffers, asynchronous host-to-device transfers | A and B | Communication / H2D / GEMM pipeline |
| `CCC` | **CUDA-Aware-SYNC** | Blocking `MPI_Bcast` directly on CUDA buffers | No | None |
| `XXX` | **CUDA-Aware-ASYNC** | `MPI_Ibcast` directly on GPU buffers | B | B communication / GEMM |
| `NNN` | **NCCL** | `ncclBroadcast` on CUDA streams | B | B communication / GEMM |
| `WWW` | **NVSHMEM-SYNC** | Blocking `nvshmem_getmem` | No | None |
| `SSS` | **NVSHMEM-ASYNC** | `nvshmemx_getmem_nbi_on_stream` and double buffering | B | NVSHMEM GET / GEMM |

The terms *asynchronous* and *overlap* describe the implementations' **intended behavior**. Actual overlap depends on the hardware, runtime, synchronization, and problem size, and should be verified experimentally.


## Repository structure

```text
MGXBench/
├── .github/
│   └── workflows/
│
├── 1D-row-block/
│   ├── memory_manager.cuh
│   ├── mmb.cu
│   └── mulmat_kernel.cu
│
├── 2D-block-matrix/
│   ├── memory_manager.cuh
│   ├── mmb.cu
│   └── mulmat_kernel.cu
│
├── configuration/
│   ├── experiment.py
│   ├── run_campaign.py
│   ├── plot_benchmark.py
│   ├── plot_nsys_stats.py
│   └── requirements-viz.txt
│
├── autotuning/
│   ├── predictive.py
│   └── models/
│
├── slurm/
│   └── sdumont/
│   └── jupiter/
│   └── jureca/
│
├── tools/
│   ├── profile_rank.sh
│   └── stats_rank.sh
│
├── tests/
│   ├── test_workflow.py
│   ├── test_configuration_layout.py
│   ├── test_nsys_stats.py
│   └── test_v5_scope.py
│
├── examples/
├── img/
├── benchmark.py
├── CMakeLists.txt
├── install.sh
├── LICENSE
├── README.md
└── GUIDE.md
```

The `build/` and `results/` directories are created locally and are not required in the source distribution.

## 🚀 Get Started

[MGXBench Studio 2.0](docs/studio_v2/README.md) runs locally for remote SLURM execution, live GPU monitoring, experimental evidence, and predictive autotuning.

### ⚙️ Initialization Modules

```bash
[username ~]$ module load anaconda3/2020.07_sequana 
[username ~]$ module load nvshmem/3.1.7_cuda-11.2_sequana
[username ~]$ module load cmake/3.30.3_sequana
[username ~]$ module load gcc/9.3_sequana
[username ~]$ module load cuda/11.2_sequana
[username ~]$ module load openmpi/gnu/4.1.4+cuda-11.2_sequana
[username ~]$ module load nccl/2.13_cuda-11.2_sequana
```

### 📦 Installation

A full MGXBench build requires a compatible NVIDIA CUDA toolkit, C++ compiler, CMake, MPI, NCCL, and NVSHMEM. The runner also requires Python. Load the site modules for the target allocation before building.

```bash
# get the code
[username ~]$ git clone https://github.com/muriloboratto/MGXBench.git
[username ~]$ cd MGXBench

# start the installation
[username ~]$ bash install.sh
```

New CMake build directories enable the available topology probes by default. Existing CMake caches keep their setting. For per-platform architecture selection, cache migration, and probe-only builds, see the [build configuration guide](GUIDE.md#build-configuration).

### ▶️ Running 

**Run within a GPU allocation**, following the cluster scheduler's policies. For the examples below, request **four visible GPUs on one node**. The current execution setup associates ranks with GPU indices on the same node.

#### `1D Row-Block` 

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 1d \
              --size 4096 \
              --ranks 4 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 --repeats 3 \
              --plot \
              --output results/1d
```

#### `2D Block/SUMMA`

```bash
[username ~]$ python3 benchmark.py \
              --decomposition 2d \
              --size 4096 \
              --ranks 4 \
              --grid-rows 2 \
              --grid-cols 2 \
              --libraries MMM YYY CCC XXX NNN WWW SSS \
              --warmup 2 --repeats 3 \
              --plot \
              --output results/2d
```

#### `Main command-line arguments`

#### ☆ Problem configuration and computational resources

| Argument | Purpose |
| --- | --- |
| `--decomposition` | Matrix decomposition strategy: `1d`, `2d`, or `auto` |
| `--size` | Matrix dimension **N** for an N × N problem |
| `--ranks` | Number of MPI ranks / participating GPUs |
| `--compute-backend` | Computational backend: `cuda`, `cublas`, or `auto` |
| `--memory` | Memory management strategy: `explicit`, `managed`, `unified`, or `auto` |
| `--memory-preflight` | Memory feasibility assessment policy. Choose `auto`, `strict`, `warn`, or `off`. Default `off`. |
| `--libraries` | Communication implementations: `MMM`, `YYY`, `CCC`, `XXX`, `NNN`, `WWW`, `SSS`; use `AUTO` alone for predictive selection |
| `--grid-rows` | Number of process rows in the 2D SUMMA grid |
| `--grid-cols` | Number of process columns in the 2D SUMMA grid |
| `--summa-bk` | SUMMA panel width; AUTO selects BK from calibrated candidates |
| `--device-map` | Controls the mapping of MPI ranks to GPU devices |

> Memory Preflight is disabled by default in MGXBench. Users may explicitly enable proactive memory-feasibility assessment through the `--memory-preflight` option using the `auto`, `strict`, or `warn` policies. This opt-in approach preserves conventional benchmark execution while providing optional memory-aware feasibility assessment for resource-constrained multi-GPU environments.

[Memory Preflight examples](GUIDE.md#memory-preflight)

#### ☆ Predictive autotuning and optimization

**Global Multi-Dimensional Predictive Autotuning**

MGXBench implements global multi-dimensional predictive autotuning by jointly exploring calibrated communication libraries, computational backends, and memory models to identify the configuration that best satisfies a user-defined optimization objective. Input and output placement information is preserved as experimental metadata without imposing mandatory restrictions on global candidate ranking.

AUTO measures the selected configuration by default within a compatible allocation. Use `--predict-only` to save the ranking without launching GEMM. [Global autotuning example](GUIDE.md#autotuning)

| Argument | Purpose |
| --- | --- |
| `--auto-model` | Path to the calibrated performance prediction model or model directory |
| `--output-distribution` | Optional filter for where C is placed. Values are `root` (gathered), `distributed`, and `replicated`. The default considers every eligible placement. |
| `--prediction-model` | Prediction strategy: `extrapolation`, `ml` (Ridge regression), `topology`, or `auto` |
| `--topology-calibrate` | Discover allocated hardware and write measured communication metrics to a JSON file. This mode requires `--ranks`. |
| `--topology-metrics` | Use measured communication coefficients with a compatible GEMM calibration for topology-aware prediction. |
| `--objective` | Optimization objective: `time`, `gpu-seconds`, `pareto`, or `energy` |
| `--rank-options` | Candidate numbers of MPI ranks / GPUs considered by the autotuner |
| `--node-options` | Candidate numbers of compute nodes considered by the autotuner |
| `--gpus-per-node-options` | Candidate numbers of GPUs per compute node |
| `--max-gpus` | Maximum number of GPUs allowed during candidate selection |
| `--max-nodes` | Maximum number of compute nodes allowed during candidate selection |
| `--deadline` | Execution-time deadline for candidate selection |
| `--deadline-policy` | Policy used to evaluate deadline feasibility |
| `--pareto-policy` | Policy for selecting a configuration from the Pareto frontier: `fastest` or `balanced` |
| `--gpu-power-w` | Estimated GPU power consumption in watts for energy prediction |
| `--energy-metrics` | Path to energy metrics used by the energy-aware optimization model |
| `--predict-only` | Exports the predictive ranking without running the selected configuration |
| `--offline-profile` | Produces forecasts from an archived profile without a live allocation |
| `--auto-validate` | Explicitly requests the execution that AUTO performs by default |
| `--auto-feedback` | Incorporates validated measurements into the calibration. Requires explicit `--auto-validate`. |

**Hardware-Aware Predictive Intelligence**

**What if your workload could understand the underlying hardware topology before deciding how to execute?**

Automatic Hardware Topology Discovery and Communication Calibration records the allocated hardware and measures communication. The topology predictor combines compatible measured coefficients with observations from a separate GEMM calibration. [Topology calibration workflow](GUIDE.md#topology)

#### ☆ Optimization objectives

| Objective | Purpose |
| --- | --- |
| `time` | Minimizes predicted execution time |
| `gpu-seconds` | Minimizes aggregate GPU resource usage |
| `pareto` | Identifies non-dominated configurations considering execution time and GPU resource usage |
| `energy` | Minimizes estimated energy consumption |


###  📊 Outputs and performance metrics

```text
results/sweep-4gpus/
├── runs/
│   └── <identificador>/
│       ├── benchmark.csv
│       ├── benchmark.json
│       └── <logs de execução>
└── report/
    ├── report.html
    ├── report.md
    ├── summary.csv
    └── <figures PNG and PDF>
```

### 📚 Documentation and tutorials

- **[User Guide](GUIDE.md):** installation, benchmark campaigns, SLURM, profiling, visualization, scaling, and predictive autotuning.
- **[1D benchmark](GUIDE.md#41-run-the-1d-benchmark)**
- **[2D benchmark](GUIDE.md#42-run-the-2d-benchmark)**
- **[Tests](tests/):** automated workflow and configuration checks.

For hands-on experimentation, follow the command sequences in the user guide within an appropriately allocated HPC environment. GPU/MPI benchmark commands require a compatible cluster; they are not expected to execute on a CPU-only notebook session.


### 🧩 Validation

```bash
[username ~]$ python3 -m pip install -r configuration/requirements-test.txt
[username ~]$ python3 -m pytest -v
```

### ✅ Cleaning the build

Remove compiled objects and binaries while retaining the CMake configuration:

```bash
[username ~]$ cmake --build build --target clean
```

---

<div align="center">
  <strong>MGXBench</strong> · Distributed GPU computing · Communication performance · Predictive Autotuning
</div>
