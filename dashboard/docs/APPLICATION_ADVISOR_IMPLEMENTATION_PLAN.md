# Application Advisor implementation plan

> **Scientific integrity update (2026-12-23).** The historical baseline below predates the new provenance resolver. The 224 JUPITER and 224 JURECA workbook rows are classified UNVERIFIED in the current audit; raw JURECA measurements exist independently. SDumont has 219 corroborated historical workbook rows. See the [provenance audit](../../docs/scientific_integrity/EXPERIMENTAL_PROVENANCE.md).

## Repository interfaces

- Streamlit routing lives in `dashboard/app.py`. The Workspace, scientific views and SCALE replay share `studio_results`, platform profiles and the existing Streamlit theme.
- `dashboard.services.prediction.predict` builds the same options used by `autotuning.predictive.rank_models`. This supplies FP64 GEMM model selection, calibration provenance, native memory screening, topology coefficients, power evidence, deadlines and Pareto ranking. Calibration directories include both legacy and signed cohorts with distinct timing protocols.
- `dashboard.services.results` reads benchmark JSON, summary CSV and corroborated XLSX archives. SDumont includes signed models, MPI broadcast measurements, runtime memory probes and GPU telemetry. JURECA has corroborated GEMM observations. The local JUPITER archive includes synthetic and unverified rows.
- The topology, energy, memory, strong-scaling and weak-scaling services provide existing scientific evidence. Aggregate GEMM throughput cannot determine independent memory bandwidth or communication latency.
- `dashboard.services.prediction_validation` verifies independent allocation IDs, training and measurement hashes, timing protocol and numerical validation. `HistoryStore` provides SQLite records. The existing Jobs page owns SLURM review and submission; the Advisor will hand off a supported GEMM candidate there.

## Implementation

1. Add validated version 1 descriptors and per-feature fingerprints. JSON and safe YAML inputs share the same schema.
2. Add the Advisor engine, evidence inspection and resource sizing. Group GEMM comparisons by signed protocol and result placement. Apply the existing memory and prediction machinery. Restrict execution preparation to the registered GEMM adapter.
3. Implement stencil geometry, buffer estimates and an analytical roofline plus halo-exchange model. Require explicit evidence for model coefficients and memory bounds. Characterize remaining templates and propose calibration.
4. Add Advisor workflow, evidence comparison, assessment, feedback records and an optional CLI using the same engine. Add a SCALE replay and targeted unit and Streamlit tests.
5. Check the existing suites, document reproducible scenarios and record unavailable evidence.

## Scientific boundaries

The local profiles characterize historical allocations. Live resource availability and available device memory require verification. An unknown memory result requires explicit permission for a conditional recommendation. Cross-platform rankings require compatible timing and equivalent FP64 output placement; evidence remains visible where this comparison cannot be made. No generic application reuses the GEMM timing model. A validated application execution may extend the evidence store while recalibration remains a deliberate, versioned action.
