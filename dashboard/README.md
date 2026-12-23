# MGXBench Studio

**Intelligent HPC Dashboard**  
Predict. Optimize. Scale.

Studio uses the existing MGXBench engine to explore experiment results, rank calibrated configurations, inspect feasibility, and manage authorized SLURM jobs.

## Run locally

Use Python 3.10 or 3.11 on macOS or Linux. From the MGXBench directory:

```bash
python3.10 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Open <http://localhost:8501>. From the `dashboard/` directory, run `python -m streamlit run app.py` with the same environment. For another working directory, pass `--server.address 127.0.0.1` explicitly. Use the Streamlit appearance settings to switch to light mode.

- **Offline Analytics** loads the three repository workbooks from `experiments/` when present. It also imports external benchmark artifacts and requires no CUDA or HPC credentials.
- **Predictive Mode** ranks candidates using archived calibration JSON. The checkout includes legacy SDumont V100 models.
- **Live Execution** requires the MGXBench checkout and compatible CUDA/MPI build on the cluster, an authorized SSH alias and agent, and a configured SLURM profile.

See the [User Guide](docs/USER_GUIDE.md), [Developer Guide](docs/DEVELOPER_GUIDE.md), [Architecture](docs/ARCHITECTURE.md), and [SCALE Challenge Demo](docs/SCALE_CHALLENGE_DEMO.md).

The [Application Advisor guide](docs/APPLICATION_ADVISOR_USER_GUIDE.md) covers workload descriptors, compatible calibration selection, independent validation and the optional `advisor.py` CLI. The [performance explorer](docs/DYNAMIC_PERFORMANCE_VISUALIZATION.md) and [topology explorer](docs/TOPOLOGY_EXPLORER.md) guides cover synchronized inspection, placement evidence and offline reports.

### Scientific result interpretation

Historical rows without sufficient supporting evidence are classified as `UNVERIFIED`. Keep output distribution, timing semantics and effective memory in the comparison contract. Application Advisor forecasts are labeled by workload support and validation status. Executable FP64 GEMM predictions require target-specific independent measurement; stencil costs use application-specific analytical coefficients; FFT and RTM descriptors support characterization. See [scientific methodology](../docs/scientific_integrity/SCIENTIFIC_METHODOLOGY.md).
