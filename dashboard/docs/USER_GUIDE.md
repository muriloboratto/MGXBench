# User Guide

## Start in the workspace

The home page opens in **Autotuning** with controls for platform, matrix dimension, GPU candidates, memory mode and optimization objective. **Memory**, **Performance** and **Pareto** use the selected platform and matrix dimension. The sidebar opens the complete views, including **Overview** and the advanced **Predictive Autotuning** form.

In Offline Analytics, the workspace shows a **Simulation** label. Autotuning uses available calibrations, and charts retain their archived provenance. A missing calibration or HBM capacity is shown as unavailable.

## Analyze a prior campaign

Start Studio and choose **Offline Analytics**. The current SDumont, JURECA and JUPITER workbooks in `experiments/` load when a new session opens. To add more data, open the sidebar dataset controls and upload CSV, JSON or XLSX, or point to a local results directory. On **Performance Analytics**, filter by the relevant problem and execution metadata. Check both the provenance and outcome before quoting an observation. Use the download controls to export the current selection. Install Kaleido and a compatible Chrome browser for static chart export.

Use **Archived Workbook Charts** to reproduce the recorded execution time, GFLOP/s and speedup over 1, 4, 8 and 16 GPUs. The 1D and 2D panels retain the original data and strategy colors. Select Original provenance for evidence-focused analysis or Experimental simulation for a labeled presentation of the full collection. Both modes retain per-record provenance and original worksheet coordinates. cuBLAS and explicit memory are documented operator settings for the three primary workbooks. Individual records retain their original numerical values and source identifiers.

On **Scalability Analysis**, use a matched one-GPU baseline for comparable speedup and efficiency. Compute-based weak scaling uses the engine's aligned cube-root workload definition. A memory-footprint view depends on modeled or captured memory evidence. The views identify when records, baselines or metadata are missing.

## Run a prediction

1. Select **Predictive Mode** and the correct platform.
2. Enter the FP64 problem and the allowed layouts, strategies, resources and memory settings. Use AUTO where available to widen the compatible calibrated field.
3. Choose a model and objective. Provide measured topology coefficients, independent power evidence, or labeled power assumptions where required. Set a deadline and choose whether it applies to the point estimate or independently evaluated upper bound.
4. Review exclusions, the selected candidate, complete candidate table, memory status and source calibration. Download the report, copy the equivalent CLI or save the configuration.
5. Use **Prediction Validation** with independent measured evidence that matches the forecast's workload and measurement protocol.

For a new allocation, use `benchmark.py --topology-calibrate` to generate a topology metrics file before selecting the topology model. Supply it in **Allocation, topology, energy and memory constraints**. Studio shows the recorded measurements and uses coefficients compatible with the selected GEMM calibration. [Topology calibration workflow](../../GUIDE.md#topology)

Under advanced search, leave **Output placement filter** set to **Any** to consider all eligible placements of C. Set a placement when the application requires one. The global ranking can span different input, output, and effective-memory contracts. **Predictive Mode** creates a forecast in Studio. To measure the selected configuration, submit it from **Live Execution** in a compatible allocation. In the CLI, use `--predict-only` to request a forecast without a GEMM launch.

**Memory preflight policy** defaults to **off** in predictive search. Choose `auto`, `strict`, or `warn` to include preventive feasibility in candidate selection. The **Memory Capacity** page provides a separate, on-demand estimate.

If the platform lacks compatible calibration, generate a model within the target allocation with `python -m autotuning.predictive calibrate`. Consult the CLI's `--help` and the repository's MGXBench guide for site and protocol requirements. The SDumont legacy calibration supports offline replay with limited provenance.

## Review and monitor a job

Set up an SSH alias with host verification and a usable SSH agent. Configure the target repository, runtime environment, site launcher and SLURM settings before opening **Live Execution**. Preview the script and confirm to send a job. Use the job ID and status controls to inspect state, logs and results. Cancellation separately requires confirmation. Use **Experimental History** to inspect records and reproduce configurations. Archive retrieved result files alongside the original allocation and model evidence.

## Strategy palette

| Strategy | Color |
| --- | --- |
| MMM | `#1F77B4` |
| YYY | `#FF7F0E` |
| CCC | `#2CA02C` |
| XXX | `#D62728` |
| NNN | `#9467BD` |
| WWW | `#8C564B` |
| SSS | `#E377C2` |

For optional server-side PNG, SVG and PDF generation, install `kaleido>=1,<2` and Chrome or Chromium. See the [Plotly static image export guide](https://plotly.com/python/static-image-export/).
