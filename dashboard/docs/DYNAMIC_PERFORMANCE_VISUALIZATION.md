# Time vs. Resource Consumption

Open **Application Advisor**, run an analysis and choose a **Comparable configuration group**. The group uses the Advisor's timing-protocol and output-placement compatibility rules. The recommended marker and engine rank come from the Advisor. **Update optimization objective** reruns the engine with the existing workload and allocation constraints.

| View | X | Y | Frontier |
| --- | --- | --- | --- |
| Time vs. GPU-seconds | GPU-seconds | Seconds | Minimize both |
| Time vs. Energy | GPU energy (J) | Seconds | Minimize both on a common power basis |
| GPU Count vs. Execution Time | GPUs | Seconds | Minimize both |
| GPU Count vs. GPU-seconds | GPUs | GPU-seconds | Minimize both |
| GPU Count vs. Energy | GPUs | GPU energy (J) | Minimize both on a common power basis |
| GPU Count vs. Parallel Efficiency | GPUs | Percent | Minimize GPUs and maximize efficiency |
| GPU Count vs. Memory Occupancy | GPUs | Percent | Minimize both |

The shared Pareto selector recalculates dominance on each plane using eligible candidates. The Advisor's Pareto and Balanced objectives always use time and GPU-seconds. Tied frontier candidates retain individual IDs. Marker shapes identify recommendation, frontier, dominance, memory eligibility, conditional memory and deadline rejection. Outlines use MGXBench strategy colors. Linear axes are the default. The log option restricts plotted coordinates to positive values.

A point click changes the topology inspection and candidate details. The outlined point and candidate selector show the inspected candidate. **Restore recommendation** returns to the engine's pick. Select **Frontier only** to isolate the currently displayed two-objective frontier. Zoom, pan and reset are available in the Plotly controls.

GPU-seconds use GPU count times time for the application steps in the descriptor. A constant-power estimate uses GPU count times execution time times declared power. The chart uses joules, with 1000 J per kJ. Estimates cover GPU energy. The Energy and Pareto Optimization page has measured telemetry for its benchmark campaign. Application Advisor estimates need a compatible power basis. Speedup and parallel efficiency require the engine's compatible single-GPU baseline.

For deadline requests the horizontal line shows the configured time limit. Rejected candidates retain the time forecast when the predictor calculated one. With the upper-bound policy, the plotted point still shows the central prediction and the deadline classification uses the independently evaluated upper bound. Candidates without both coordinates appear in an excluded table.

**Download analysis** prepares self-contained performance and Pareto HTML or exports candidate JSON and CSV. Reported values refer to the active comparison group. The Plotly toolbar saves a figure image. Reports include a filtered descriptor, the active objective, selected candidate ID, evidence fingerprints, classification, generation time and Studio version.
