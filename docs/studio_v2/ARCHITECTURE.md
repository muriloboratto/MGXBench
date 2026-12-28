# Architecture

The original Studio used Streamlit and Plotly, with Python services for SSH, SLURM, calibration, analytics and SQLite job history. Its local entry point was `dashboard/app.py`. The baseline commit deliberately excluded that dashboard from the tracked source. Studio 2.0 ships independently in `studio/` and reuses the original SLURM, OpenSSH and history patterns, the benchmark CLI, the native preflight, and the existing autotuning and energy routines.

```mermaid
flowchart LR
  UI[Local Streamlit] --> Jobs[OpenSSH and job manager]
  UI --> History[Local SQLite experiment index]
  UI --> Analysis[Knowledge base and existing autotuner]
  Jobs --> Login[SLURM on login node]
  Login --> Compute[Allocated GPU node]
  Compute --> Benchmark[MGXBench CLI and native executable]
  Compute --> Files[GPU and benchmark JSONL]
  Benchmark --> Results[Benchmark JSON and CSV]
  Files --> Jobs
  Results --> History
```

OpenSSH polls bounded chunks from shared storage. A collector runs within the batch allocation and persists data across client disconnects. Scheduler receipts and archived measurements link the local history to the remote experiment. A single-node live run matches the current rank-to-device execution model. Platform profiles record site settings. JURECA and JUPITER require their own remote validation.

A sweep uses one scheduler receipt and one GPU collector for several matrix dimensions. Each dimension has its own native benchmark JSON and CSV, and all dimensions share the same allocation and live event streams. Terminal campaigns can return partial evidence from completed cases. The recommendation view ranks validated strategies together by dimension under the explicit-memory comparison. The measured memory mode remains in the evidence. GPU energy uses aligned power samples, and the Pareto frontier uses native duration and GPU-seconds.
