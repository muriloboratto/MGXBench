# Test report

Tests ran on macOS arm64 with Python 3.10.17 in an isolated virtual environment. The dashboard used Streamlit 1.65.0, Plotly 6.9.0, pandas 2.1.4 and NumPy 1.26.4.

| Phase | Result |
| --- | --- |
| Baseline, before implementation | `python -m pytest tests/ -q -ra` produced 127 passes, 6 failures and 6 passing subtests. |
| Scientific analytics | 11 focused tests passed. The 15 general chart choices and both workbook presentations were exercised through Streamlit AppTest. |
| Prediction and advanced optimization | 8 Studio tests passed, including CLI parity against the real SDumont legacy models and independent-evidence matching with temporary test fixtures. The 24 targeted existing engine tests passed. |
| Execution and history | 16 focused tests passed, covering transactional history, mocked SSH/SLURM operations and shell syntax checks. |
| Studio and SCALE | 4 AppTest tests passed. A headless Chromium run opened all 15 routes, ran the archived prediction, saved a forecast in isolated SQLite storage and opened its SLURM review page. The redesigned workspace was also verified with all four sections, a calibrated SDumont result, the Overview route and a 390 px viewport. |
| Static export | Plotly generated valid PNG, SVG and PDF byte streams using Kaleido 1.5.2 and Chromium. |
| Repository workbooks | All 672 Excel rows were checked directly against the source cells for time, throughput and speedup. The filters were exercised for 1, 4, 8 and 16 GPUs, both decompositions, every communication strategy, and the operator-declared cuBLAS/explicit configuration. The three source SHA-256 digests were unchanged. Headless Chromium rendered both presentation modes, three workbook metrics and the archive chart in the SCALE demo. |
| Final combined test | `python -m pytest tests/ dashboard/tests/ -q -ra` produced 166 passes, the same 6 failures and 6 passing subtests. |

The six failures in `tests/test_sdumont_campaign_plan.py` require `slurm/sdumont/plan_campaign.py`, which was absent in the baseline checkout. The dashboard tests passed independently. `pip check` and Python compilation checks completed successfully.

The macOS host did not have `nvcc`, so CMake could not configure the native CUDA build. No authorized cluster allocation was used during testing. Forecast accuracy against the bundled legacy calibration was not measured.
