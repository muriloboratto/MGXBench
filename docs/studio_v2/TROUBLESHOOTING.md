# Troubleshooting

| Symptom | Check |
| --- | --- |
| SSH reports permission denied | Authenticate interactively in Terminal and confirm the configured user, alias and socket. |
| SSH reports host-key verification failure | Verify the hostname and key with the site before changing known-host settings. |
| Remote CLI fails before parsing | Load the verified Python module. The SDumont login default in the validation was Python 3.6. |
| Job is PENDING | Check the scheduler reason, partition, account, QoS and allocation size. |
| GPU indicators show N/A | Wait for RUNNING and the first collector update, then inspect stderr and GPU inventory. Individual sensors can be unavailable. |
| Native memory preflight fails | Read the saved memory report and review the requested size and allocation. |
| Forecast is unavailable | Inspect the reported calibration coverage and comparability constraints. |
| Conference connectivity is lost | Switch explicitly to REPLAY and select a previously exported event file. |
