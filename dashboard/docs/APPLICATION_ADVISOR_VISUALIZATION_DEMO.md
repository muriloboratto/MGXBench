# SCALE Challenge offline demonstration

Open **Application Advisor → SCALE Demo**. All scenarios run from local platform profiles and archives. The demonstration uses the same explorers as the main workflow.

| Scenario | What to show |
| --- | --- |
| Minimum execution time | Review the recommended SDumont GEMM candidate, Pareto frontier and allocation. |
| Resource efficiency | Select GPU-seconds and compare the engine's recommendation with minimum time. Use the main workflow's **Update optimization objective** to switch goals in the same analysis. |
| Deadline optimization | Set a deadline and inspect qualifying and excluded points. Try 0.001 s to show the no-feasible-candidate state in the bundled cohort. |
| Topology comparison | Show the archived 8-GPU/two-node and 16-GPU/four-node configurations. Compare their SUMMA groups. Use MMM or CCC to view a matching collective probe. |
| Cross-platform optimization | Examine the SDumont, JURECA and JUPITER knowledge coverage. Compare predictions only when a compatible timing group contains candidates. The current archives do not provide a signed cross-platform comparison group. |
| Memory-aware optimization | Use the archived large-GEMM case with a small HBM limit, then raise the budget or use the main workflow to evaluate conditional memory. On **GPU Count vs. Memory Occupancy**, candidates with a preflight footprint retain that estimate. |

The available archive compares two multi-node placements with differing GPU counts. A calibrated fixed-GPU intra-node versus inter-node placement comparison requires additional measurements. The offline demo preserves the original workload characterization and validation scenarios, including the separately labeled stencil example.
