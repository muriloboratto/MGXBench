"""Workload adapters, feature provenance and analytical stencil costs."""

from itertools import product
from math import ceil, prod
from typing import Any, Literal

from application_advisor.descriptor import Coefficients, Descriptor, Model, PRECISION_BYTES, WORKLOADS


class Feature(Model):
    value: Any = None
    provenance: Literal["USER_PROVIDED", "ILLUSTRATIVE", "MEASURED", "SYNTHETIC",
                        "ANALYTICAL", "UNVERIFIED", "UNAVAILABLE"]
    source: str | None = None
    assumptions: str | None = None


class Fingerprint(Model):
    schema_version: Literal["1.0"] = "1.0"
    application: str
    workload_class: str
    bottleneck: str = "Unknown"
    workload_support: Literal["EXECUTABLE_GEMM", "ANALYTICAL_MODEL", "CHARACTERIZATION_ONLY"] = "CHARACTERIZATION_ONLY"
    features: dict[str, Feature]


def adapter_for(d):
    """Require a workload contract in addition to a class label or application name."""
    app, p, c = d.application, d.problem, d.communication
    if app.adapter == "mgxbench_fp64_gemm":
        if (app.workload_class != "W01" or app.precision != "fp64" or not p.n
                or (p.nx, p.ny, p.nz) != (None, None, None) or p.elements not in (None, p.n**2)
                or c.pattern not in ("none", "broadcast", "mixed") or d.phases
                or any((d.io_bytes, d.checkpoint_bytes, d.snapshot_bytes, d.persistent_storage_bytes,
                        d.memory.replicated_bytes_per_rank, d.memory.temporary_bytes_per_rank,
                        d.memory.runtime_bytes_per_rank, d.memory.symmetric_heap_bytes_per_rank,
                        d.memory.footprint_bytes, d.memory.host_bytes_per_rank,
                        c.total_bytes, c.synchronization_seconds_per_step, c.overlap_fraction))
                or c.load_imbalance_factor != 1
                or d.compute.total_flops not in (None, 2 * p.n**3 * p.steps)):
            return None, "The GEMM adapter requires square FP64 MGXBench multiplication semantics."
        return app.adapter, None
    if app.adapter == "distributed_3d_stencil":
        if (app.workload_class != "W03" or not all((p.nx, p.ny, p.nz)) or c.pattern != "halo_exchange"
                or not c.halo_width or not d.memory.number_of_fields
                or p.n or p.elements not in (None, (p.nx or 0)*(p.ny or 0)*(p.nz or 0))
                or d.memory.bytes_per_element not in (None, PRECISION_BYTES[app.precision])
                or (c.halo_fields or d.memory.number_of_fields) > d.memory.number_of_fields):
            return None, "The 3D stencil adapter requires a grid, halo width, fields and matching precision."
        return "distributed_3d_stencil", None
    return None, "An application-specific adapter and calibration are required."


def workload_support(adapter):
    if adapter == "mgxbench_fp64_gemm":
        return "EXECUTABLE_GEMM"
    if adapter == "distributed_3d_stencil":
        return "ANALYTICAL_MODEL"
    return "CHARACTERIZATION_ONLY"


def fingerprint(d: Descriptor) -> Fingerprint:
    p, c, m = d.problem, d.communication, d.memory
    adapter, _ = adapter_for(d)
    supplied = d.provenance.classification.upper()
    origin = d.provenance.source or "Application descriptor"
    features = {}

    def set_feature(key, value, assumption=None):
        classification = ("ILLUSTRATIVE" if supplied == "ILLUSTRATIVE" else
                          "SYNTHETIC" if supplied == "SYNTHETIC" else "ANALYTICAL") if assumption else supplied
        if classification == "MEASURED":
            classification = "UNVERIFIED"
            assumption = "Descriptor declares a measurement; its source has not been independently audited."
        features[key] = Feature(value=value, provenance=classification if value is not None else "UNAVAILABLE",
                                source=origin if value is not None else None, assumptions=assumption)

    set_feature("Problem dimensions", {k: v for k, v in p.model_dump(exclude_none=True).items()
                                       if k in ("n", "nx", "ny", "nz", "elements")} or None)
    set_feature("Precision", d.application.precision)
    set_feature("Iterations", p.steps, "One iteration by default" if not (p.time_steps or p.iterations) else None)
    set_feature("Decompositions", list(d.capabilities.decompositions) or None)
    set_feature("Communication pattern", c.pattern if adapter != "mgxbench_fp64_gemm" or c.pattern != "none"
                else "Strategy-dependent collective communication", "Selected MGXBench strategy defines the pattern"
                if adapter == "mgxbench_fp64_gemm" and c.pattern == "none" else None)
    set_feature("Communication volume (B)", c.total_bytes)
    set_feature("Messages (B)", list(c.message_sizes_bytes) or None)
    set_feature("Communication frequency", c.frequency)
    set_feature("Synchronizations per step", c.synchronizations_per_step)
    set_feature("Overlap fraction", c.overlap_fraction,
                "Model assumes zero overlap" if "overlap_fraction" not in c.model_fields_set else None)
    set_feature("Load imbalance factor", c.load_imbalance_factor,
                "Model assumes uniform work per owned point" if "load_imbalance_factor" not in c.model_fields_set else None)
    set_feature("I/O (B)", d.io_bytes)
    set_feature("Checkpoint (B)", d.checkpoint_bytes)
    set_feature("Snapshots (B)", d.snapshot_bytes)
    set_feature("Persistent storage (B)", d.persistent_storage_bytes)
    set_feature("Computational phases", [phase.model_dump(exclude_none=True) for phase in d.phases] or None)
    set_feature("Workload complexity", d.compute.complexity)
    set_feature("FLOPs", d.compute.total_flops)
    set_feature("Memory footprint (B)", m.footprint_bytes)
    set_feature("Memory traffic (B)", m.traffic_bytes)
    if adapter == "mgxbench_fp64_gemm":
        set_feature("Workload complexity", "O(N³)", "Classical dense matrix multiplication")
        set_feature("FLOPs", 2 * p.n**3 * p.steps, "2N³ per multiplication")
        set_feature("Memory footprint (B)", 24 * p.n**2, "Three logical FP64 matrices; rank buffers screened separately")
    elif all((p.nx, p.ny, p.nz)) and d.application.workload_class == "W03":
        points = p.nx * p.ny * p.nz
        if d.compute.flops_per_grid_point:
            set_feature("Workload complexity", "O(nx·ny·nz·steps)", "Fixed declared work per grid point and step")
        if d.compute.flops_per_grid_point and d.compute.total_flops is None:
            set_feature("FLOPs", points * p.steps * d.compute.flops_per_grid_point,
                        "Uniform work per owned point per step")
        if m.footprint_bytes is None and m.number_of_fields:
            set_feature("Memory footprint (B)", points * m.number_of_fields *
                        (m.bytes_per_element or PRECISION_BYTES[d.application.precision]),
                        "Interior fields only; ghost and runtime storage depend on process grid")
        if m.bytes_per_point_per_step and m.traffic_bytes is None:
            set_feature("Memory traffic (B)", points * p.steps * m.bytes_per_point_per_step,
                        "User-provided sustained traffic per point per step")
    flops, traffic = features["FLOPs"].value, features["Memory traffic (B)"].value
    set_feature("Arithmetic intensity (FLOP/B)", flops / traffic if flops is not None and traffic else None,
                "FLOPs divided by traffic at the selected memory level")
    return Fingerprint(application=d.application.name, workload_class=WORKLOADS[d.application.workload_class],
                       workload_support=workload_support(adapter),
                       features=features)


def stencil_grid(shape, ranks):
    """Choose a factored grid that minimizes maximum subdomain aspect ratio."""
    factors = ((x, y, ranks // (x * y)) for x in range(1, ranks + 1) if ranks % x == 0
               for y in range(1, ranks // x + 1) if (ranks // x) % y == 0)
    def score(grid):
        local = [n / k for n, k in zip(shape, grid)]
        return max(local) / min(local), sum(1 / x for x in local), grid
    return min((g for g in factors if all(k <= n for n, k in zip(shape, g))), key=score, default=None)


def stencil_distribution(d, ranks, grid=None):
    shape = (d.problem.nx, d.problem.ny, d.problem.nz)
    width = d.communication.halo_width
    grid = grid or d.capabilities.process_grid or stencil_grid(shape, ranks)
    if grid is None or prod(grid) != ranks or any(n // k < width for n, k in zip(shape, grid)):
        raise ValueError("Process grid does not fit the ranks, dimensions and halo width")
    c, m = d.communication, d.memory
    element_bytes = PRECISION_BYTES[d.application.precision]
    halo_fields = c.halo_fields or m.number_of_fields

    def local(coordinate):
        dims = tuple(n // k + int(i < n % k) for n, k, i in zip(shape, grid, coordinate))
        sides = tuple((2 if d.boundary_conditions == "periodic" else int(i > 0) + int(i < k - 1))
                      if k > 1 else 0 for i, k in zip(coordinate, grid))
        padded = prod(n + width * faces for n, faces in zip(dims, sides))
        points = prod(dims)
        send = sum(faces * width * (points // n) for n, faces in zip(dims, sides)) * element_bytes * halo_fields
        interior = points * m.number_of_fields * element_bytes
        ghosts = (padded - points) * halo_fields * element_bytes
        return dims, points, send, sum(sides), interior, ghosts

    partitions = tuple(local(position) for position in product(*(range(x) for x in grid)))
    dims, points, *_ = max(partitions, key=lambda entry: entry[1])
    send = max(v[2] for v in partitions)
    messages = max(v[3] for v in partitions)
    # Explicit staging uses simultaneous send/receive buffers. Ghost storage is separate.
    buffers = 2 * send
    core = max(v[4] for v in partitions)
    ghosts = max(v[5] for v in partitions)
    peak = core + ghosts + buffers + m.replicated_bytes_per_rank + m.temporary_bytes_per_rank + m.runtime_bytes_per_rank
    if m.footprint_bytes is not None:
        peak = max(peak, m.footprint_bytes)
    peak += m.symmetric_heap_bytes_per_rank or 0
    return {"grid": grid, "local_dimensions": dims, "points_per_gpu": points, "global_points": prod(shape),
            "partitions": tuple({"Local grid": " × ".join(map(str, dims)), "Owned points": points,
                                 "Halo send bytes per step": send, "Interior + ghost bytes": interior + ghosts}
                                for dims, points, send, _, interior, ghosts in partitions),
            "send_bytes_per_gpu": send, "messages_per_gpu": messages, "total_send_bytes": sum(v[2] for v in partitions),
            "peak_bytes": peak, "memory_breakdown": {"Interior fields": core, "Ghost cells": ghosts,
                                                     "Communication buffers": buffers,
                                                     "User-declared storage and bounds": peak - core - ghosts - buffers}}


def roofline_seconds(flops, traffic, throughput, bandwidth):
    return max(flops / throughput, traffic / bandwidth)


def point_to_point_seconds(messages, volume, latency, bandwidth):
    return messages * latency + volume / bandwidth


def phase_costs(phases, coeff, *, overlap, imbalance):
    """Cost declared critical-rank phases, with a resource-agnostic critical-path bound."""
    totals = {"Compute and memory": 0.0, "Communication after overlap": 0.0, "Synchronization": 0.0, "I/O": 0.0}
    finish = {}
    for phase in phases:
        required = (phase.flops, phase.memory_traffic_bytes, phase.communication_bytes, phase.messages,
                    phase.synchronization_s, phase.io_bytes)
        if any(value is None for value in required):
            raise ValueError(f"Phase {phase.name} requires explicit cost inputs, including zero for unused mechanisms.")
        compute = imbalance * roofline_seconds(phase.flops, phase.memory_traffic_bytes,
                                               coeff.sustained_gpu_flops_s, coeff.gpu_memory_bandwidth_bytes_s)
        communication = 0.0
        if phase.messages or phase.communication_bytes:
            if coeff.communication_latency_s is None or not coeff.communication_bandwidth_bytes_s:
                raise ValueError("Provide matching point-to-point latency and bandwidth for all phases.")
            communication = point_to_point_seconds(phase.messages, phase.communication_bytes,
                                                   coeff.communication_latency_s, coeff.communication_bandwidth_bytes_s)
        if phase.io_bytes and not coeff.io_bandwidth_bytes_s:
            raise ValueError("Provide effective I/O bandwidth for the declared phase.")
        communication -= overlap * min(communication, compute)
        io = phase.io_bytes / coeff.io_bandwidth_bytes_s if phase.io_bytes else 0.0
        costs = (compute, communication, phase.synchronization_s, io)
        for name, cost in zip(totals, costs):
            totals[name] += cost
        finish[phase.name] = sum(costs) + max((finish[name] for name in phase.depends_on), default=0.0)
    return totals, max(finish.values(), default=0.0)


def analytical_stencil(d: Descriptor, geometry: dict, coeff: Coefficients):
    """Estimate sequential work with bounded overlap and explicit synchronization/I/O."""
    p, c = d.problem, d.communication
    if d.phases:
        if any((d.io_bytes, d.checkpoint_bytes, d.snapshot_bytes, c.total_bytes, c.synchronizations_per_step,
                c.synchronization_seconds_per_step, d.compute.total_flops, d.memory.traffic_bytes)):
            raise ValueError("Use phase-local costs or whole-workload costs, with each cost declared once.")
        totals, critical_path = phase_costs(d.phases, coeff, overlap=c.overlap_fraction,
                                           imbalance=c.load_imbalance_factor)
        flops = sum(phase.flops for phase in d.phases)
        traffic = sum(phase.memory_traffic_bytes for phase in d.phases)
        intensity = flops / traffic if traffic else None
        return {"seconds": sum(totals.values()), "breakdown": totals, "critical_path_lower_s": critical_path,
                "work_per_gpu": flops, "arithmetic_intensity": intensity,
                "roofline_flops_s": (min(coeff.sustained_gpu_flops_s, intensity * coeff.gpu_memory_bandwidth_bytes_s)
                                     if intensity else None)}
    if d.compute.total_flops is not None or d.memory.traffic_bytes is not None:
        raise ValueError("The stencil cost model requires per-point, single-phase inputs.")
    if not d.compute.flops_per_grid_point or not d.memory.bytes_per_point_per_step:
        raise ValueError("Provide FLOPs and memory traffic per grid point per step.")
    if c.synchronizations_per_step and c.synchronization_seconds_per_step is None:
        raise ValueError("Provide synchronization time for the declared synchronizations.")
    if c.total_bytes is not None or c.message_sizes_bytes:
        raise ValueError("Explicit communication measurements require a matching application-specific model.")
    points = geometry["points_per_gpu"]
    flops = points * d.compute.flops_per_grid_point * c.load_imbalance_factor
    traffic = points * d.memory.bytes_per_point_per_step * c.load_imbalance_factor
    compute = p.steps * roofline_seconds(flops, traffic, coeff.sustained_gpu_flops_s,
                                        coeff.gpu_memory_bandwidth_bytes_s)
    comm = 0
    exchanges = 1 if c.frequency == "once" else p.steps
    if geometry["messages_per_gpu"]:
        if coeff.communication_latency_s is None or not coeff.communication_bandwidth_bytes_s:
            raise ValueError("Provide matching halo-message latency and bandwidth for this allocation.")
        comm = exchanges * point_to_point_seconds(geometry["messages_per_gpu"], geometry["send_bytes_per_gpu"],
                                                  coeff.communication_latency_s, coeff.communication_bandwidth_bytes_s)
    io = sum(x or 0 for x in (d.io_bytes, d.checkpoint_bytes, d.snapshot_bytes))
    if io and not coeff.io_bandwidth_bytes_s:
        raise ValueError("Provide effective I/O bandwidth for the declared I/O volume.")
    sync_time = p.steps * (c.synchronization_seconds_per_step or 0)
    io_time = io / coeff.io_bandwidth_bytes_s if io else 0
    overlap = c.overlap_fraction * min(compute, comm)
    return {"seconds": compute + comm - overlap + sync_time + io_time,
            "breakdown": {"Compute and memory": compute, "Communication after overlap": comm - overlap,
                          "Synchronization": sync_time, "I/O": io_time},
            "work_per_gpu": flops * p.steps,
            "arithmetic_intensity": flops / traffic,
            "roofline_flops_s": min(coeff.sustained_gpu_flops_s, flops / traffic * coeff.gpu_memory_bandwidth_bytes_s)}
