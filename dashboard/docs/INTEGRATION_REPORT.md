# Integration validation

> **Scientific integrity update (2026-12-23).** This report records the original integration and its then-used companion-file assumptions. The current audit found the companion files absent, the JUPITER and JURECA workbook rows unverified, and 219 of 224 SDumont workbook rows corroborated by native reports. The previous synthetic classification and workbook-wide configuration assumptions are historical statements superseded by the [provenance audit](../../docs/scientific_integrity/EXPERIMENTAL_PROVENANCE.md). The new SDumont validation is recorded separately in the [validation report](../../docs/scientific_integrity/SDUMONT_VALIDATION_REPORT.md).

| Boundary | Implementation and evidence |
| --- | --- |
| Ingestion | MGXBench benchmark JSON and CSV, native outcome summaries, prediction JSON, held-out validation exports, and XLSX tables use a read-only import path with source hashes. Tests exercise format normalization, status handling and a populated Streamlit analytics view. |
| Prediction | The Python service invokes the actual ranking engine and validates its report with Pydantic. SDumont archived V100 replay at N=3328 with 2D SUMMA and one and four GPUs ranked eight candidates. This was an archived-profile prediction. |
| Memory | Offline estimation uses the existing memory capacity functions. Native preflight remains an execution-time concern. The archived replay's reported capacity state is retained even when the offline policy allows the candidate through. |
| Topology, energy, deadline | The service consumes engine-model evidence and ranks via engine objectives. Supplied topology or power evidence is associated with the matching calibration signature. Energy from constant power is proportional to GPU-seconds. |
| Scientific validation | Studio checks the forecast, calibration lineage and independent benchmark artifacts before calculating errors or rank metrics. Archive exports use the existing repository analysis workflow and retain source hashes. The bundled calibration lacks independent benchmark artifacts for live accuracy claims. |
| SLURM | Mocked commands exercise SSH construction, job submission, monitoring, cancellation and retrieval. Generated shell scripts are syntax-checked for the three site recipes. Authorized scheduler credentials and allocations were unavailable for an end-to-end cluster run. |
| Native build | CMake configuration reached CUDA compiler discovery and stopped because `nvcc` was unavailable on the macOS host. |
| Scientific artifacts | The existing model files, CUDA kernels, experimental results and platform scripts were preserved. |

## Platform workbook audit

The application hydrates its offline dataset from the three primary workbooks when they are present. Each workbook has 224 populated result rows. The import retains the worksheet, Excel row index, original metric values, workbook SHA-256 and any matching companion evidence.

| Platform | Measured | Synthetic | Measurement provenance unavailable |
| --- | ---: | ---: | ---: |
| SDumont | 224 | 0 | 0 |
| JURECA | 220 | 0 | 4 |
| JUPITER | 0 | 56 | 168 |

The SDumont source summary corroborates the recorded means. The JURECA consolidated summary corroborates 220 values and reports the launch settings. Its four nonmatching values stay visible with their original times and an unavailable provenance classification. The JUPITER 16-GPU entries match the documented synthetic scenario in the companion workbook, including the factor of 0.70 applied to JURECA times. The archive evidence is insufficient to classify the other 168 JUPITER entries as independently corroborated measurements. All three primary workbooks use the operator-confirmed cuBLAS and explicit-memory configuration. This information is stored separately from the classification of individual times.

**Archived Workbook Charts** reproduces reported time, throughput and speedup for all three sources, with separate 1D and 2D panels and the archive's strategy palette. The Experimental simulation presentation applies a collection-level label while preserving the source classification on each row. The workbook speedup column is reproduced as supplied. The independently calculated strong-scaling speedup uses the available one-GPU time as its baseline.

The added files contain consolidated workbook summaries and historical logs. The engine's calibration recovery found no `benchmark.json` in any of the three archive directories. Their workbook time columns and companion artifacts do not supply the versioned fingerprints, attributable validated medians and disjoint allocation records required for independent prediction validation.
