# Application Advisor visualization test report

## Test runs

| Suite | Result |
| --- | --- |
| `dashboard/tests/test_advisor_visualizations.py` | 14 passed |
| `tests dashboard/tests` | 199 passed, 6 subtests passed, 6 failed |

The six pre-existing failures are in `tests/test_sdumont_campaign_plan.py`. They invoke the absent `slurm/sdumont/plan_campaign.py`.

The automated suite checks candidate identity, recommendation and inspection markers, matching two-axis frontiers, missing metrics, memory classifications, point and strict deadlines, compatible topology probes, dynamic placement, rank and SUMMA group geometry, stencil workload, objective changes, the Streamlit entry point and offline HTML packaging. Software fixtures exercise 1, 4, 8, 16 and 96 GPUs and partial node occupancy. Scientific integration reads signed SDumont 8- and 16-GPU calibrations and validates the archived topology matrices against their recorded hashes.

Chromium validation exercised scatter-to-topology selection, topology-to-scatter highlighting, side-by-side comparison and the Studio topology download. In an offline Chromium context, the exported topology played, paused and reset its phases, and the performance figure rendered. Both files made zero HTTP requests.

## Modified source

- `dashboard/views/application_advisor.py` integrates the explorers and reuses them in the SCALE demo.
- `dashboard/components/advisor_explorers.py` binds Streamlit inspections, comparison and exports.
- `dashboard/components/advisor_performance.py` normalizes candidates and builds the performance figures.
- `dashboard/components/advisor_topology.py` validates evidence and renders placement and communication phases.
- `dashboard/components/advisor_exports.py` produces HTML, CSV and JSON reports.
- `autotuning/predictive.py` retains deadline and memory diagnostics and checks measured SUMMA grid scope.
- `dashboard/schemas/prediction.py` and `application_advisor/engine.py` carry the additional provenance fields to the UI.
- `application_advisor/workloads.py` exposes per-rank stencil subdomains from the analytical adapter.
- `dashboard/tests/test_advisor_visualizations.py` adds visualization and archive integration coverage.

## Known evidence limits

Local measured matrices describe archived reference nodes. Physical routes between nodes and runtime rank-to-device bindings remain unverified. Current signed calibrations support comparisons on SDumont. Matching cross-platform and equal-GPU multi-placement experiments are needed for performance comparisons across those conditions. Timelines show logical operations from each adapter. Animation timing is illustrative.
