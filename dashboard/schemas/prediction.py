"""Versioned Studio forecast and candidate evidence."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from autotuning.predictive import LIBRARIES, PREDICTION_MODELS
from autotuning.resource_selection import OBJECTIVES
from autotuning.ucx import ucx_environment, ucx_request


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    platform: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    size: PositiveInt = 3072
    precision: Literal["FP64"] = "FP64"
    ranks: tuple[PositiveInt, ...] = Field(default=(1, 4), min_length=1)
    nodes: tuple[PositiveInt, ...] = ()
    gpus_per_node: tuple[PositiveInt, ...] = ()
    decomposition: Literal["1d", "2d", "auto"] = "auto"
    libraries: tuple[str, ...] = Field(default=("AUTO",), min_length=1)
    compute_backend: Literal["cuda", "cublas", "auto"] = "auto"
    memory: Literal["explicit", "managed", "unified", "auto"] = "auto"
    grid_rows: PositiveInt | None = None
    grid_cols: PositiveInt | None = None
    summa_bk: PositiveInt | None = None
    output_distribution: Literal["root", "distributed", "replicated"] | None = None
    prediction_model: str = "extrapolation"
    calibration: str | None = None
    objective: str = "time"
    pareto_policy: Literal["balanced", "fastest"] = "fastest"
    deadline: PositiveFloat | None = None
    deadline_policy: Literal["point", "upper-bound"] = "point"
    gpu_power_w: PositiveFloat | None = None
    energy_metrics: str | None = None
    topology_metrics: str | None = None
    max_gpus: PositiveInt | None = None
    max_nodes: PositiveInt | None = None
    gpu_memory_mib: PositiveInt | None = None
    max_hbm_occupancy: float | None = Field(default=None, gt=0, le=100)
    hbm_safety_margin: float = Field(default=0, ge=0, lt=100)
    max_host_memory_mib: PositiveInt | None = None
    memory_preflight: Literal["auto", "strict", "warn", "off"] = "off"
    allow_oversubscription: bool = False
    ucx_tls: str | None = None
    ucx_rndv_rails: PositiveInt | Literal["AUTO"] | None = None
    ucx_protocol: Literal["AUTO", "v1", "v2"] | None = None

    @model_validator(mode="after")
    def validate_supported_options(self):
        if self.ucx_tls is not None and self.ucx_tls.upper() == "AUTO":
            self.ucx_tls = "AUTO"
        ucx_environment({key: value for key, value in ucx_request(self).items() if value != "AUTO"})
        if self.libraries != ("AUTO",) and any(strategy not in LIBRARIES for strategy in self.libraries):
            raise ValueError("Select supported strategies or AUTO alone")
        if self.prediction_model not in PREDICTION_MODELS:
            raise ValueError("Unsupported prediction model")
        if self.objective not in OBJECTIVES:
            raise ValueError("Unsupported optimization objective")
        if self.pareto_policy == "balanced" and self.objective != "pareto":
            raise ValueError("Balanced policy requires the Pareto objective")
        if self.deadline_policy == "upper-bound" and self.deadline is None:
            raise ValueError("An upper-bound policy requires a deadline")
        if (self.grid_rows is None) != (self.grid_cols is None):
            raise ValueError("Provide both process-grid dimensions")
        if self.grid_rows and self.grid_cols and self.grid_rows * self.grid_cols not in self.ranks:
            raise ValueError("Grid rows × columns must equal a requested GPU count")
        if self.decomposition == "1d" and (self.grid_rows or self.summa_bk):
            raise ValueError("Process grid and panel width apply to 2D SUMMA")
        return self


class Candidate(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    library: str
    decomposition: Literal["1d", "2d"]
    compute_backend: str
    memory: str
    ranks: PositiveInt
    nodes: PositiveInt
    grid_rows: PositiveInt | None = None
    grid_cols: PositiveInt | None = None
    summa_bk: PositiveInt | None = None
    predicted_s: PositiveFloat
    predicted_gflops: PositiveFloat
    predicted_gpu_seconds: PositiveFloat
    predicted_gpu_energy_j: PositiveFloat | None = None
    mean_gpu_power_w: PositiveFloat | None = None
    energy_source: str | None = None
    prediction_interval_s: dict[str, Any] | None = None
    prediction_model: str
    deadline_forecast_s: PositiveFloat | None = None
    input_distribution: str | None = None
    output_distribution: str
    memory_comparison_contract: str | None = None
    nvshmem_source_slots: int | None = None
    topology_metrics: dict[str, Any] | None = None
    calibration_file: str
    calibration_signature_id: str
    calibration_provenance: str
    architecture_id: str
    memory_preflight_estimate: dict[str, Any]
    measurement_protocol: dict[str, Any] | None = None
    provenance: Literal["PREDICTED", "EXTRAPOLATED"]

    @property
    def estimated_peak_memory_gib(self):
        value = self.memory_preflight_estimate.get("estimated_peak_memory_bytes")
        return value / 1024**3 if value is not None else None


class CandidateRejection(BaseModel):
    calibration_file: str
    reason: str
    library: str | None = None
    decomposition: str | None = None
    ranks: int | None = None
    nodes: int | None = None
    compute_backend: str | None = None
    memory: str | None = None
    grid_rows: int | None = None
    grid_cols: int | None = None
    summa_bk: int | None = None
    memory_preflight_estimate: dict[str, Any] | None = None
    predicted_s: PositiveFloat | None = None
    deadline_forecast_s: PositiveFloat | None = None
    prediction_model: str | None = None
    provenance: str | None = None
    calibration_signature_id: str | None = None
    gpus_per_node: PositiveInt | None = None
    output_distribution: str | None = None
    measurement_protocol: dict[str, Any] | None = None


class PredictionReport(BaseModel):
    schema_version: Literal[1] = 1
    mgxbench_version: str | None = None
    studio_version: str
    git_commit: str | None = None
    timestamp_utc: datetime
    platform: str
    request: PredictionRequest
    status: Literal["PREDICTED", "NO_ELIGIBLE_CANDIDATE"]
    search_space: dict[str, Any] = Field(default_factory=dict)
    ranking: list[Candidate] = Field(default_factory=list)
    best: Candidate | None = None
    mixed_input_placements: bool = False
    mixed_output_placements: bool = False
    mixed_memory_contracts: bool = False
    rejections: list[CandidateRejection] = Field(default_factory=list)
    rejected_models: dict[str, str] = Field(default_factory=dict)
    calibration_provenance: dict[str, Any] = Field(default_factory=dict)
    environment_fingerprint: str | None = None
    selection_explanation: str | None = None
    failure_reason: str | None = None
    measured_validation: dict[str, Any] | None = None
    cli: str
