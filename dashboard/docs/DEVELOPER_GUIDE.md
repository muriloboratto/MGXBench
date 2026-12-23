# Developer Guide

Use the repository root as the test working directory.

```bash
python -m pip install -r dashboard/requirements-test.txt
python -m pytest tests/ dashboard/tests/
```

- `dashboard/app.py` owns mode, selected platform, page routing, and the handoff to History and Live Execution.
- `dashboard/views/` owns Streamlit widgets and presentation. Keep scientific decisions in the Engine or use measured evidence explicitly at service boundaries.
- `dashboard/services/` handles ingestion, engine calls, comparison, cluster execution and persistence.
- `dashboard/schemas/` defines versioned reports. Retain unknown fields as null where required and validate input before crossing a service boundary.
- `dashboard/profiles/` documents platform declarations and site settings. Add a distinct platform identifier, name, source and supported values. Keep credentials in OpenSSH and out of profiles and SQLite.
- Reuse `configuration.run_campaign` for weak-scaling rules, `autotuning.predictive` for candidate ranking, and the native benchmark for measured validation and runtime preflight.

Dashboard tests use temporary files for imports and persistence. Run SSH/SLURM tests under mocks. For a qualified live validation, pin the build and calibration to a recorded commit and capture structured runner output, actual resource allocation and logs.

## Profile and schema interfaces

Copy `dashboard/profiles/custom.example.json` to a new JSON filename without the `.example` suffix and set the identifier, display name and references. Set its calibration path for inventory display. Predictive mode searches `autotuning/models/<profile-id>/` by default and also accepts an explicit model or model directory. Live operation additionally requires a verified launcher and runtime entry in `dashboard/services/slurm.py`.

The prediction export uses `PredictionReport` in `dashboard/schemas/prediction.py`. Generate its JSON Schema on demand with:

```bash
python -c 'import json; from dashboard.schemas.prediction import PredictionReport; print(json.dumps(PredictionReport.model_json_schema(), indent=2))'
```

The canonical data frame preserves the imported benchmark record, source, digest, status and classification. It also carries structured environment, workload, timing scope, timing statistic and relevant measurement metadata. Use `dashboard/services/results.py` to read the supported field aliases and derive scaling or validation summaries.

## Local storage

Set `MGXBENCH_STUDIO_HOME` to change the local database and retrieved-results directory. The default is `~/.mgxbench-studio`. A submission's local experiment ID is part of the remote job name and output path. If a submit attempt has an uncertain outcome, use the tracked job to reconcile it through the scheduler before creating another submission.

## Repository workbook evidence

The three primary archives are recognized in `dashboard/services/results.py`. Keep the operator-confirmed settings bound to the identified workbook digests. Exact configuration and time matches can attach a reference worksheet or log to the original result. An altered workbook can still be imported while requiring its own corroboration and configuration declaration. Never repair missing timestamps or overwrite the archived speedup column when preparing a chart.

### Reproducible prediction evaluation

Use `python -m autotuning.evaluation calibrate-reports`, `freeze`, and `score` for controlled independent-model evaluation. The forecast is written before the independently allocated target measurement and holds the training source hashes and comparable cohorts. The `MODEL_ENERGY_SCALABILITY.md` report documents retrospective replay and prospective workflow, cost and limitations. Dashboard provenance resolution uses platform-specific native reports and explicit unverified rows when available evidence does not establish a match.
