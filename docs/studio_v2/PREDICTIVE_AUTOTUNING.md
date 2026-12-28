# Predictive autotuning

Studio first searches for compatible, validated measurements. It evaluates similar GEMM workloads through the existing MGXBench ranking and model code when calibration covers the request. Requests outside the applicable calibration envelope return **Insufficient evidence**. Available uncertainty comes from the model's supporting evidence. A single live run adds one measured configuration.

The checked-in SDumont V100, 4-GPU, 2D, explicit cuBLAS calibration covers N=1024–4096. It does not support the demo's independent N=16384 request. Measuring N=8192 supplies exact evidence for that configuration. An independent evaluation requires a compatible signed configuration, a saved prediction before the run and disjoint calibration and validation artifacts. Only a sufficiently broad comparison supports selection accuracy and regret.

**Pareto Analysis** computes the time and GPU-seconds frontier within comparable measurement cohorts using existing MGXBench policy rules. View the platform, numerical protocol and applicable constraints with each comparison.
