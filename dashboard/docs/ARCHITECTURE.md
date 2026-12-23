# Architecture

Streamlit owns the interaction and navigation. Python services validate boundary data, call the existing MGXBench implementation, and return structured results for Plotly, tables and downloads.

```mermaid
flowchart LR
    UI[Streamlit views] --> Result[Result import and profiles]
    UI --> Prediction[Prediction and validation services]
    UI --> Jobs[SSH and SLURM services]
    UI --> History[(SQLite history)]
    Result --> Files[Benchmark JSON, CSV, XLSX]
    Prediction --> Engine[MGXBench predictive and memory APIs]
    Engine --> Models[Calibration and topology artifacts]
    Jobs --> Remote[Authorized HPC allocation]
    Remote --> CLI[benchmark.py and native executables]
    Remote --> Result
    Jobs --> History
```

## Scientific boundaries

Imported artifacts are read-only and retain a source identifier and hash. The results frame keeps outcome and provenance separate, so a failed, skipped or incomplete run cannot enter a successful measured series through a provenance label alone. Original measured times keep their reported statistical meaning. Inferred metrics, such as theoretical throughput from the GEMM operation count and recorded time, carry the source row's provenance.

Studio calls the engine's ranking, feasibility, allocation and objective logic. A versioned report retains the submitted problem, ranking, rejections, environment fingerprint, calibration evidence and uncertainty. The engine's opt-in diagnostics add candidate rejection details while the normal CLI keeps its existing command and JSON interface. Runtime preflight, independent measured validation, and prediction are distinct evidence.

Cluster configuration is local to the operator. OpenSSH verifies the host and authenticates through the operator's existing alias and agent. SLURM state comes from the site. SQLite tracks submissions, result locations and configurations, including status when receipt of a job ID is uncertain. The UI requires confirmation for submission and cancellation.
