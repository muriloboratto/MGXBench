"""Versioned data exchanged by the Advisor UI and CLI."""

import json
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

WORKLOADS = {
    "W01": "Dense Linear Algebra", "W02": "Sparse Linear Algebra", "W03": "Stencil Computations",
    "W04": "Distributed FFT", "W05": "Distributed Artificial Intelligence",
    "W06": "Particle-Based Computing", "W07": "Custom Scientific Application",
    "W08": "Multi-phase Scientific Application",
}
ALIASES = {"gemm": "W01", "spmv": "W02", "stencil": "W03", "fft": "W04", "ai": "W05",
           "particles": "W06", "custom": "W07", "multiphase": "W08"}
PATTERNS = ("none", "broadcast", "allreduce", "allgather", "reducescatter", "alltoall",
            "point_to_point", "halo_exchange", "irregular", "mixed")
OBJECTIVES = ("time", "gpu-seconds", "energy", "min-gpus", "min-nodes",
              "deadline", "pareto", "balanced")
STRATEGIES = ("MMM", "YYY", "CCC", "XXX", "NNN", "WWW", "SSS")
PRECISION_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}
Unsigned = Annotated[int, Field(ge=0, strict=True)]
Dimension = Annotated[int, Field(gt=0, le=10_000_000, strict=True)]
GPUCount = Annotated[int, Field(gt=0, le=8192, strict=True)]
Fraction = Annotated[float, Field(ge=0, lt=1)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Application(Model):
    name: str = Field(min_length=1, max_length=160)
    workload_class: str
    precision: Literal["fp16", "bf16", "fp32", "fp64"]
    adapter: Literal["mgxbench_fp64_gemm", "distributed_3d_stencil"] | None = None

    @model_validator(mode="after")
    def classify(self):
        self.workload_class = ALIASES.get(self.workload_class, self.workload_class)
        if self.workload_class not in WORKLOADS:
            raise ValueError("Choose workload class W01–W08 or its documented alias")
        return self


class Problem(Model):
    n: Dimension | None = None
    nx: Dimension | None = None
    ny: Dimension | None = None
    nz: Dimension | None = None
    elements: PositiveInt | None = None
    time_steps: Dimension | None = None
    iterations: Dimension | None = None

    @model_validator(mode="after")
    def iteration_count(self):
        if self.time_steps is not None and self.iterations is not None:
            raise ValueError("Use either time_steps or iterations")
        return self

    @property
    def steps(self):
        return self.time_steps or self.iterations or 1


class Compute(Model):
    flops_per_grid_point: PositiveFloat | None = None
    total_flops: PositiveFloat | None = None
    complexity: str | None = None


class Memory(Model):
    number_of_fields: Dimension | None = None
    bytes_per_element: Dimension | None = None
    footprint_bytes: Unsigned | None = None
    traffic_bytes: Unsigned | None = None
    bytes_per_point_per_step: PositiveFloat | None = None
    replicated_bytes_per_rank: Unsigned = 0
    temporary_bytes_per_rank: Unsigned = 0
    runtime_bytes_per_rank: Unsigned = 0
    host_bytes_per_rank: Unsigned | None = None
    symmetric_heap_bytes_per_rank: Unsigned | None = None


class Communication(Model):
    pattern: str = "none"
    halo_width: Dimension | None = None
    halo_fields: Dimension | None = None
    frequency: Literal["every_time_step", "once"] | None = None
    total_bytes: Unsigned | None = None
    message_sizes_bytes: tuple[PositiveInt, ...] = Field(default=(), max_length=1024)
    synchronizations_per_step: Unsigned | None = None
    synchronization_seconds_per_step: float | None = Field(default=None, ge=0)
    overlap_fraction: Fraction = 0
    load_imbalance_factor: float = Field(default=1, ge=1)
    algorithm: str | None = None

    @model_validator(mode="after")
    def pattern_supported(self):
        if self.pattern not in PATTERNS:
            raise ValueError(f"Unsupported communication pattern {self.pattern!r}")
        return self


class Capabilities(Model):
    decompositions: tuple[Literal["1d", "2d", "3d"], ...] = ()
    compute_backends: tuple[str, ...] = ()
    communication_backends: tuple[str, ...] = ()
    memory_modes: tuple[Literal["explicit", "managed", "unified"], ...] = ()
    output_distribution: Literal["distributed", "replicated", "root"] | None = None
    process_grid: tuple[GPUCount, GPUCount, GPUCount] | None = None
    summa_grid: tuple[GPUCount, GPUCount] | None = None
    summa_bk: Dimension | None = None


class Resources(Model):
    gpu_candidates: tuple[GPUCount, ...] = Field(default=(1, 4, 8, 16), min_length=1, max_length=16)
    node_candidates: tuple[GPUCount, ...] = Field(default=(), max_length=16)
    gpus_per_node: tuple[GPUCount, ...] = Field(default=(), max_length=16)
    max_gpus: GPUCount | None = None
    max_nodes: GPUCount | None = None
    hbm_budget_mib: PositiveInt | None = None
    host_budget_mib: PositiveInt | None = None
    memory_margin: Fraction = 0.10
    allow_unknown_memory: bool = False


class Optimization(Model):
    objective: str = "time"
    deadline_s: PositiveFloat | None = None
    deadline_policy: Literal["point", "upper-bound"] = "point"
    prediction_model: Literal["extrapolation", "ml", "physical", "topology", "AUTO"] = "extrapolation"
    assumed_gpu_power_w: PositiveFloat | None = None

    @model_validator(mode="after")
    def validate_objective(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"Unknown optimization objective {self.objective!r}")
        if (self.objective == "deadline" or self.deadline_policy == "upper-bound") and self.deadline_s is None:
            raise ValueError("Specify a deadline in seconds")
        return self


class Provenance(Model):
    classification: Literal["user_provided", "illustrative", "measured", "synthetic"] = "user_provided"
    source: str | None = None
    software_environment: str | None = None
    git_commit: str | None = None

    @model_validator(mode="after")
    def measured_source(self):
        if self.classification == "measured" and not self.source:
            raise ValueError("Measured descriptor features require a source")
        return self


class Phase(Model):
    name: str = Field(min_length=1)
    flops: float | None = Field(default=None, ge=0)
    memory_traffic_bytes: Unsigned | None = None
    communication_bytes: Unsigned | None = None
    messages: Unsigned | None = None
    synchronization_s: float | None = Field(default=None, ge=0)
    io_bytes: Unsigned | None = None
    depends_on: tuple[str, ...] = ()


class Coefficients(Model):
    platform: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    ranks: GPUCount
    nodes: GPUCount = 1
    ranks_per_node: GPUCount
    compute_backend: str = Field(min_length=1)
    communication_backend: str = Field(min_length=1)
    memory_mode: Literal["explicit", "managed", "unified"]
    precision: Literal["fp16", "bf16", "fp32", "fp64"]
    source: str = Field(min_length=1)
    sustained_gpu_flops_s: PositiveFloat
    gpu_memory_bandwidth_bytes_s: PositiveFloat
    communication_bandwidth_bytes_s: PositiveFloat | None = None
    communication_latency_s: float | None = Field(default=None, ge=0)
    io_bandwidth_bytes_s: PositiveFloat | None = None


class Descriptor(Model):
    schema_version: Literal["1.0"]
    application: Application
    problem: Problem = Field(default_factory=Problem)
    compute: Compute = Field(default_factory=Compute)
    memory: Memory = Field(default_factory=Memory)
    communication: Communication = Field(default_factory=Communication)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    resources: Resources = Field(default_factory=Resources)
    optimization: Optimization = Field(default_factory=Optimization)
    provenance: Provenance = Field(default_factory=Provenance)
    phases: tuple[Phase, ...] = Field(default=(), max_length=128)
    coefficients: tuple[Coefficients, ...] = Field(default=(), max_length=128)
    checkpoint_bytes: Unsigned | None = None
    snapshot_bytes: Unsigned | None = None
    persistent_storage_bytes: Unsigned | None = None
    io_bytes: Unsigned | None = None
    boundary_conditions: Literal["nonperiodic", "periodic"] = "nonperiodic"

    @model_validator(mode="after")
    def validate_phases(self):
        prior = set()
        for phase in self.phases:
            if phase.name in prior or set(phase.depends_on) - prior:
                raise ValueError("Phases must have unique names and refer to preceding dependencies")
            prior.add(phase.name)
        return self


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError("Descriptor keys must be unique strings")
        result[key] = value
    return result


class DescriptorLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return _unique_pairs(self.construct_pairs(node, deep=deep))


def read_descriptor(raw: bytes, name: str) -> Descriptor:
    """Accept bounded data, with unique keys and without YAML references."""
    if len(raw) > 256 * 1024:
        raise ValueError("Descriptor exceeds 256 KiB")
    try:
        if name.lower().endswith((".yaml", ".yml")):
            if any(isinstance(token, (yaml.AliasToken, yaml.AnchorToken)) for token in yaml.scan(raw)):
                raise ValueError("YAML anchors and aliases are unsupported")
            data = yaml.load(raw, Loader=DescriptorLoader)
        elif name.lower().endswith(".json"):
            data = json.loads(raw, object_pairs_hook=_unique_pairs)
        else:
            raise ValueError("Choose a JSON or YAML descriptor")
        return Descriptor.model_validate(data)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("Invalid descriptor structure") from exc


TEMPLATES = {
    "Distributed Dense GEMM": ("W01", "mgxbench_fp64_gemm"),
    "Sparse Matrix-Vector Multiplication": ("W02", None),
    "Distributed 3D Stencil": ("W03", "distributed_3d_stencil"),
    "Reverse Time Migration": ("W03", None),
    "Full Waveform Inversion": ("W08", None),
    "Distributed FFT": ("W04", None),
    "Computational Fluid Dynamics": ("W07", None),
    "Molecular Dynamics": ("W06", None),
    "Distributed Artificial Intelligence": ("W05", None),
    "Custom Scientific Application": ("W07", None),
}


def template(name: str) -> Descriptor:
    workload, adapter = TEMPLATES[name]
    fields = {"schema_version": "1.0",
              "application": {"name": name, "workload_class": workload, "precision": "fp64", "adapter": adapter}}
    if adapter == "mgxbench_fp64_gemm":
        fields.update(problem={"n": 3072}, capabilities={"decompositions": ["1d", "2d"],
                      "compute_backends": ["cublas", "cuda"], "communication_backends": list(STRATEGIES),
                      "memory_modes": ["explicit"], "output_distribution": "distributed"})
    elif adapter == "distributed_3d_stencil":
        fields.update(problem={"nx": 256, "ny": 256, "nz": 128, "time_steps": 100},
                      compute={"flops_per_grid_point": 50},
                      memory={"number_of_fields": 2, "bytes_per_element": 8},
                      communication={"pattern": "halo_exchange", "halo_width": 1, "halo_fields": 1,
                                     "frequency": "every_time_step"},
                      capabilities={"decompositions": ["3d"], "communication_backends": ["mpi"],
                                    "memory_modes": ["explicit"]},
                      provenance={"classification": "illustrative", "source": "Studio stencil template"})
    elif name == "Reverse Time Migration":
        fields["application"]["precision"] = "fp32"
        fields.update(problem={"nx": 1024, "ny": 1024, "nz": 512, "time_steps": 1000},
                      compute={"flops_per_grid_point": 50},
                      memory={"number_of_fields": 8, "bytes_per_element": 4},
                      communication={"pattern": "halo_exchange", "halo_width": 4, "frequency": "every_time_step"},
                      capabilities={"decompositions": ["2d", "3d"], "communication_backends": ["mpi"],
                                    "memory_modes": ["explicit"]},
                      provenance={"classification": "illustrative", "source": "Application Advisor RTM example"})
    return Descriptor.model_validate(fields)
