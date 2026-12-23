# Application Advisor delivery

The existing MGXBench Studio exposes the Advisor under **Application intelligence**. The delivery includes versioned descriptors and fingerprints, a shared UI/CLI recommendation engine, FP64 GEMM adaptation, analytical stencil costing, calibration guidance, platform knowledge, Plotly analysis, independent validation and persisted feedback. The SCALE replay uses repository evidence.

The new dependency is PyYAML for safe YAML input. CSV and JSON analysis reuse existing readers. The registered execution contract is the MGXBench benchmark. Other templates provide characterization and calibration guidance. Application execution continues through the existing SLURM review path.

See the [implementation plan](APPLICATION_ADVISOR_IMPLEMENTATION_PLAN.md), [architecture](APPLICATION_ADVISOR_ARCHITECTURE.md), [user guide](APPLICATION_ADVISOR_USER_GUIDE.md), [scientific model](APPLICATION_ADVISOR_SCIENTIFIC_MODEL.md), [validation report](APPLICATION_ADVISOR_VALIDATION.md), [demo](APPLICATION_ADVISOR_DEMO.md) and [test report](APPLICATION_ADVISOR_TEST_REPORT.md).

## Known limitations

- Offline allocation records describe historical hardware and protocols. Unknown memory requires a conditional recommendation and runtime verification.
- Cross-platform comparisons depend on compatible scientific evidence. JURECA and JUPITER require compatible calibration archives for quantitative GEMM prediction.
- Calibrated deadline intervals require independent allocation evidence. Stencil estimates use supplied sustained rates and the declared halo/phase model.
- The feedback store retains auditable examples. New calibration versions require explicit campaigns. Application-specific model training and transfer learning remain extensions.
- Independent benchmark results and application profiling are required for a scientific comparison of the Advisor with a real application's own autotuner.
