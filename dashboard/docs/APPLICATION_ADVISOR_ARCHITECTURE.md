# Application Advisor architecture

| Component | Responsibility |
| --- | --- |
| `application_advisor/descriptor.py` | Version 1 JSON/YAML contract, workload classes, application templates and import validation |
| `application_advisor/workloads.py` | FFT, RTM and other workload fingerprints, GEMM contract checks, stencil distribution, analytical roofline and phase costs |
| `application_advisor/engine.py` | Calibration discovery, candidate eligibility, protocol-compatible cohorts, sizing, objectives and calibration plans |
| `application_advisor/evidence.py` | Studio result ingestion, platform inventory, profile metadata, independent report audit and content-addressed feedback |
| `dashboard/views/application_advisor.py` | Streamlit workflow, Plotly views, calibration guidance and SCALE replay |
| `advisor.py` | Structured command-line access to the same engine |

GEMM requests use the existing `PredictionRequest`, `dashboard.services.prediction.predict` and `autotuning.predictive.rank_models`. The Advisor applies application capability filters, user memory policy and comparative objectives around this engine. The registered GEMM execution adapter hands the chosen concrete forecast to the existing Studio job review. Adapter eligibility includes workload semantics and placement.

The knowledge layer projects read-only benchmark, measured archive, calibration, memory, topology and telemetry files onto platform profiles. Each experimental row retains its original provenance, scope, source hash and row or worksheet identity when available. Legacy files and missing fields retain the evidence available in the original artifact.

To add an adapter, define its descriptor contract in `adapter_for`, add feature derivation and a sizing model, and add candidate generation with explicit configuration and calibration provenance. The auxiliary execution adapter needs a validated command builder and a numerical output contract before it can use job review. Transfer learning remains a research extension. Workload features, software fingerprints and independently audited report hashes are the interfaces for future training and evaluation.
