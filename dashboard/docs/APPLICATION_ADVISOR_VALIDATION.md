# Application Advisor validation

> **Scientific integrity update (2026-12-23).** The historical evidence summary below records the original Advisor validation scope. The current workbook audit classifies all JUPITER and JURECA rows UNVERIFIED and corroborates 219 SDumont rows. Raw JURECA evaluation evidence remains available independently of its workbook. A prospective SDumont GEMM model evaluation and measured validation campaign are documented in [model evaluation](../../docs/scientific_integrity/MODEL_ENERGY_SCALABILITY.md). Application-specific stencil, FFT and RTM execution evidence remains pending.

## Reproduced workflow

- The SDumont FP64 GEMM demo selects the signed 2D campaign for 8 and 16 GPUs when it is available. Checked Advisor selection against the existing benchmark prediction CLI using the repository's older 1/4-GPU archive and matching request, resource filters and model.
- The local archive supports calibration-distance labels, feasibility exclusions and Pareto metrics. Both a restrictive HBM budget and an impossible test deadline produced engine exclusions.
- Signed validation requires an original one-candidate benchmark, validated distributed timing in seconds per multiplication, matching binary, runtime environment, GPU topology, precision contract, grid and measurement protocol, plus a held-out allocation identity. The test suite checks those validations with isolated test fixtures and rejects a replay of the training source.
- The SCALE replay shows archived measured observations alongside the calibrated workflow. The application validation scenario demonstrates the rejection of training evidence when the signed calibration archive is present. Independent error metrics appear only when the user supplies an eligible report.

## Evaluation and evidence gaps

The Validation view reports MAE, RMSE, MAPE and median absolute percentage error from matched independent observations, using the existing scientific verifier. Top-1, Top-3 and time-selection regret require measured coverage of the comparable ranked candidates. The comparison can show a manual or application-specific candidate and the best observed candidate; provenance and coverage bound the conclusion. Search overhead, resource consumption and counts of memory exclusions come from the ranked experiment. Calibration cost remains unavailable when the compatible source lacks cost records.

The checkout contains measured GEMM results from SDumont and JURECA. JUPITER contains synthetic and unverified archive rows. The available signed SDumont calibration artifacts and current application validation scope lack a bundled independent Advisor evaluation campaign. Evidence supports analytical stencil geometry and testable equations; real stencil prediction accuracy and cross-platform effectiveness remain open until matching experiments are provided.

### Scope of independent evidence

The Advisor reports `EXECUTABLE_GEMM`, `ANALYTICAL_MODEL`, or `CHARACTERIZATION_ONLY` workload support and a separate target validation status. A versioned calibration is a basis for prediction. Independent feedback applies to its recorded configuration and allocation; its availability is displayed in the knowledge matrix without extending validation to the entire workload class. The stencil adapter uses application-specific coefficients and remains analytical pending workload execution; FFT and the RTM descriptor require application-specific adapters and independent measurements.
