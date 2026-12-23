# From Problem Specification to Intelligent HPC Execution

> **Scientific integrity update (2026-12-23).** Use the current [provenance and validation report](../../docs/scientific_integrity/FINAL_REPORT.md) for claims in the SCALE Challenge demonstration. Historical workbook values remain visible; only corroborated samples enter measured comparisons. The SDumont prospective validation and the analytical workload classifications are separately documented.

Use **SCALE Challenge Demo** in MGXBench Studio. Select **SDumont** in the sidebar. The replay reads the V100 calibration JSON already in `autotuning/models/sdumont/`. It runs locally without a GPU or an SSH connection.

1. **Problem definition.** Set (N = 3328), choose one and four GPUs, select 2D SUMMA and Time. Click **Run archived prediction**.
2. **Configuration space.** Read the engine counts and compare the calibrated strategies and layouts in the field.
3. **Memory preflight.** Inspect estimated requirements and each candidate's capacity state. An unknown capacity can coexist with an engine decision to proceed under a permissive policy. To show rejection, return to the problem definition with a larger divisible size or use the Memory Capacity page to set an explicit limit.
4. **Predictive autotuning.** Inspect the ranking, calibration signature, prediction model, estimate and uncertainty fields.
5. **Intelligent decision.** Identify the selected library, allocation and grid and explain the objective used to choose them. Export the report for the demonstration record.
6. **Multi-objective optimization.** Try GPU-seconds and Pareto. Supply a documented power assumption for Energy if you have one. With a single assigned GPU power, estimated energy is proportional to GPU-seconds.
7. **Execution.** For an authorized allocation, switch to Live Execution and review the generated job. Submit only after reviewing the account, resources and command. In an offline talk, keep this step in replay.
8. **Scientific validation.** The validation step can display recorded workbook results for any of the three platforms and the selected model's original training observations where available. A prediction error, improvement over a measured baseline, or selection regret requires independent comparable validation artifacts. Use Prediction Validation with a pre-feedback calibrated forecast and matching held-out measurements. The supplied workbook archive supports historical performance replay. The signed forecast-validation metrics remain unavailable for the legacy data.

The bundled model observations are historical input to the predictor. Timing figures in the replay use their original units and preserve their source paths. An estimated time carries its own prediction provenance. Keep any external held-out artifacts with their original environment, run metadata, software version and hashes.
