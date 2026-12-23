# Application Advisor test report

The relevant suites are the Advisor contract/Streamlit tests, the rest of Studio, and the existing MGXBench suite.

```bash
python -m pytest -q dashboard/tests/test_application_advisor.py
python -m pytest -q tests dashboard/tests
```

| Check | Observed result |
| --- | --- |
| Advisor contract, CLI parity, geometry, profile ingestion, feedback and Streamlit flow | 10 passed |
| Complete Studio and core suite | 185 passed, 6 subtests passed, 6 failed |
| Local Advisor route and CLI | HTTP 200, browser opened, and the SDumont CLI returned a calibrated conditional recommendation |

The six full-suite failures are in `tests/test_sdumont_campaign_plan.py`. They reference the missing `slurm/sdumont/plan_campaign.py` entry point documented in the baseline Studio test report.
