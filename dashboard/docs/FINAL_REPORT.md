# MGXBench Studio delivery

Studio provides offline scientific analytics, archived-model prediction, memory and resource decision support, and an authorized SLURM workflow. The guided SCALE replay uses the original SDumont calibration and identifies training observations and predictions separately.

- [Installation](../README.md)
- [Architecture](ARCHITECTURE.md)
- [User Guide](USER_GUIDE.md)
- [Developer Guide](DEVELOPER_GUIDE.md)
- [SCALE Challenge Demo](SCALE_CHALLENGE_DEMO.md)
- [Integration Report](INTEGRATION_REPORT.md)
- [Test Report](TEST_REPORT.md)

## Known limitations

- The eight bundled models are legacy SDumont V100 calibrations. JURECA and JUPITER prediction requires a compatible operator-supplied calibration.
- The added archival workbooks contain historical timings and summaries. Held-out accuracy and selection regret require signed, independent benchmark artifacts that are absent from the supplied archive.
- The JUPITER execution recipe covers the repository's single-GPU job example. Additional live recipes require site configuration and validation.
- Native CUDA tests and real SLURM submissions require an authorized, compatible HPC allocation. The local tests exercise service behavior without allocating resources.
- Static chart export requires optional Kaleido and a compatible browser.

## Future improvements

Collect signed, disjoint calibration and validation campaigns on all three sites. Capture topology paths, independent energy telemetry and complete allocation metadata with those campaigns. Validate live submission, result retrieval and comparison on each supported site using approved accounts. Expand the JUPITER execution recipe when a multi-GPU allocation is verified.

## Files delivered

The implementation adds the files below. The repository's `.gitignore` gained the documented dashboard virtual environment name. The existing `autotuning/predictive.py` gained opt-in candidate rejection evidence for Studio, preserving standard callers and CLI invocation.

```text
.streamlit/config.toml
dashboard/.streamlit/config.toml
dashboard/README.md
dashboard/__init__.py
dashboard/app.py
dashboard/docs/ARCHITECTURE.md
dashboard/docs/DEVELOPER_GUIDE.md
dashboard/docs/FINAL_REPORT.md
dashboard/docs/IMPLEMENTATION_PLAN.md
dashboard/docs/INTEGRATION_REPORT.md
dashboard/docs/SCALE_CHALLENGE_DEMO.md
dashboard/docs/TEST_REPORT.md
dashboard/docs/USER_GUIDE.md
dashboard/profiles/custom.example.json
dashboard/profiles/jupiter.json
dashboard/profiles/jureca.json
dashboard/profiles/sdumont.json
dashboard/requirements-test.txt
dashboard/requirements.txt
dashboard/schemas/prediction.py
dashboard/services/history.py
dashboard/services/memory.py
dashboard/services/prediction.py
dashboard/services/prediction_validation.py
dashboard/services/results.py
dashboard/services/slurm.py
dashboard/services/ssh.py
dashboard/services/telemetry.py
dashboard/tests/test_analytics.py
dashboard/tests/test_execution.py
dashboard/tests/test_prediction.py
dashboard/tests/test_studio_app.py
dashboard/views/analytics.py
dashboard/views/execution.py
dashboard/views/optimization.py
dashboard/views/scale_demo.py
dashboard/views/studio.py
```
