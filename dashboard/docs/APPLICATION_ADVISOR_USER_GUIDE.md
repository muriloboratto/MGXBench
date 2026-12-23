# Application Advisor user guide

Open **Application intelligence → Application Advisor** in MGXBench Studio.

1. Choose a template, enter a manual characterization or upload a version 1.0 JSON or YAML descriptor. Select **Use application template**, **Use manual descriptor** or **Validate and use descriptor** to apply it.
2. Choose a platform or **AUTO**. Select GPU counts, compatible calibration, model, memory limits and optimization objective. An optional supplied HBM budget supports a configured-budget result. The conditional option allows a recommendation pending runtime memory verification.
3. Select **Analyze application**. Choose a comparable group and review the recommended configuration, interactive Pareto plot, topology, memory evidence and calibration guidance. For topology prediction, select the matching measured topology job available for the selected platform.
4. In **Workload Fingerprints**, inspect provenance and export the fingerprint. An uploaded MGXBench benchmark JSON or Nsight kernel-summary CSV can be attached as source context. Select the synthetic indicator for synthetic profiles.
5. In **HPC Knowledge Base**, inspect real measurement coverage, topology, memory, energy and scaling evidence. In **Application Validation**, upload independent one-candidate benchmark JSON reports. The audit accepts matching signed runs with disjoint allocation and source identities. Save reviewed feedback to retain the original report bytes and audit.
6. A single-multiplication GEMM recommendation includes a proposed benchmark command. In **Live Execution**, **Review SLURM job** opens the existing authorization flow.

The example descriptors live in `applications/`. The stencil and RTM values are illustrative. A stencil estimate needs matching sustained compute, bandwidth and communication coefficients together with memory traffic per point. The **Calibration Advisor** lists measurements needed for each workload.

The same workflow is available from the configured Studio virtual environment.

```bash
python advisor.py --application applications/gemm.json --platform SDumont \
  --gpu-options 1 4 8 16 --objective time --allow-unknown-memory
python advisor.py --application applications/rtm.json --platform AUTO --mode calibration-advisor
```

## Explore an analysis

- Use **Update optimization objective** to rerank with the Advisor or select **Topology-aware minimum time** and a measured job.
- Click a chart point or choose **Inspect configuration**. Both controls update the inspected candidate. **Restore recommendation** returns to the Advisor's selected configuration.
- Switch between **Cluster**, **Expanded nodes**, **SUMMA process grid** and the measured local view when available. Toggle the animation controls to step through logical communication phases.
- Open **Candidate comparison** and enable the diagrams to inspect two compatible configurations. **Download analysis** saves interactive offline HTML or candidate data as JSON or CSV. The plot toolbar saves SVG or PNG for topology figures.

See [Dynamic performance visualization](DYNAMIC_PERFORMANCE_VISUALIZATION.md), [Topology Explorer](TOPOLOGY_EXPLORER.md) and the [SCALE visualization demonstration](APPLICATION_ADVISOR_VISUALIZATION_DEMO.md).

### Scientific evidence and comparable recommendations

The workload fingerprint identifies executable FP64 GEMM, analytical stencil modelling, and characterization-only workloads such as FFT and the RTM template. A descriptor that declares a measured feature retains that declaration and source, with `UNVERIFIED` classification until independently corroborated. Predictions identify their calibration basis and target validation status. Recommendations are calculated within compatible input/output and memory contracts and platform context. Select the corresponding recommendation group before launching an independent validation job.
