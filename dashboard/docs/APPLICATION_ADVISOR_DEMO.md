# SCALE replay

On **SCALE Challenge Demo**, choose **Open the Application Advisor demonstration**. The same six scenarios are available from the Advisor's **SCALE Demo** section. All steps run locally from repository evidence.

| Scenario | What to inspect |
| --- | --- |
| Existing GEMM knowledge | SDumont archived GEMM recommendation, calibration range, original measured observations |
| Resource sizing | Same workload ranked by time, GPU-seconds, assumed energy or a point deadline |
| Memory-aware optimization | Large matrix and editable HBM bound, exclusion reasons and remaining eligible configurations |
| Cross-platform optimization | SDumont, JURECA and JUPITER coverage and the candidates supported by compatible model files |
| New scientific application | 3D stencil fingerprint, analytical assumptions and calibration plan |
| Application validation | Training-evidence audit and the eligible independent-measurement workflow |

The replay labels historical observations, assumptions, forecasts and synthetic input. The memory scenario starts from a deliberately restrictive budget so that exclusions are visible, with an editable HBM bound for alternatives. To reproduce through the CLI, use the commands in the [Advisor user guide](APPLICATION_ADVISOR_USER_GUIDE.md).
