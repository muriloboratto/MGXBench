"""Simulate offline scheduling on a fixed GPU inventory."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter


POLICIES = ('fcfs', 'edf', 'resource-aware')


@dataclass(frozen=True)
class Node:
    id: str
    gpus: int
    memory_mib: int
    topology: str | None = None


@dataclass(frozen=True)
class Candidate:
    id: str
    runtime_s: float
    gpus: int
    nodes: int
    max_gpus_per_node: int
    memory_mib_per_node: int
    upper_s: float | None = None
    topology: str | None = None
    gpu_energy_j: float | None = None


@dataclass(frozen=True)
class Task:
    id: str
    size: int
    arrival_s: float
    deadline_s: float | None
    candidates: tuple[Candidate, ...]
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Allocation:
    task: str
    candidate: str
    start_s: float
    finish_s: float
    nodes: dict[str, int]
    memory_mib_per_node: int
    gpu_energy_j: float | None


def _validate(tasks, nodes):
    def ids(items):
        return {item.id for item in items}

    def consistent_ids(items):
        return all(item.id for item in items) and len(ids(items)) == len(items)

    if not nodes or not consistent_ids(nodes) or any(n.gpus < 1 or n.memory_mib < 1 for n in nodes):
        raise ValueError('Nodes require unique IDs and positive GPU and host capacities')
    if not consistent_ids(tasks):
        raise ValueError('Tasks require unique IDs')
    task_ids = ids(tasks)
    for task in tasks:
        if (task.size < 1 or not math.isfinite(task.arrival_s) or task.arrival_s < 0
                or (task.deadline_s is not None
                    and (not math.isfinite(task.deadline_s) or task.deadline_s < task.arrival_s))):
            raise ValueError(f'Invalid size, arrival or deadline for {task.id}')
        if not set(task.dependencies) <= task_ids:
            raise ValueError(f'Unknown dependency for {task.id}')
        if not consistent_ids(task.candidates):
            raise ValueError(f'Candidate IDs must be unique within {task.id}')
        for c in task.candidates:
            if (not math.isfinite(c.runtime_s) or c.runtime_s <= 0
                    or not 1 <= c.nodes <= c.gpus <= c.nodes * c.max_gpus_per_node
                    or c.memory_mib_per_node < 0
                    or (c.upper_s is not None
                        and (not math.isfinite(c.upper_s) or c.upper_s < c.runtime_s))
                    or (c.gpu_energy_j is not None
                        and (not math.isfinite(c.gpu_energy_j) or c.gpu_energy_j < 0))):
                raise ValueError(f'Invalid candidate configuration {task.id}/{c.id}')
    remaining = {task.id: set(task.dependencies) for task in tasks}
    while remaining:
        ready = {key for key, dependencies in remaining.items() if not dependencies}
        if not ready:
            raise ValueError('Cyclic task dependencies')
        remaining = {key: dependencies - ready for key, dependencies in remaining.items()
                     if key not in ready}


def _place(candidate, nodes, active):
    used_gpus = dict.fromkeys((node.id for node in nodes), 0)
    used_memory = dict.fromkeys(used_gpus, 0)
    for allocation in active:
        for node, gpus in allocation.nodes.items():
            used_gpus[node] += gpus
            used_memory[node] += allocation.memory_mib_per_node
    choices = []
    for node in nodes:
        if candidate.topology is not None and node.topology != candidate.topology:
            continue
        if candidate.memory_mib_per_node > node.memory_mib - used_memory[node.id]:
            continue
        available = min(candidate.max_gpus_per_node, node.gpus - used_gpus[node.id])
        if available:
            choices.append((available, node.id))
    choices.sort(key=lambda choice: (-choice[0], choice[1]))
    choices = choices[:candidate.nodes]
    if len(choices) != candidate.nodes or sum(limit for limit, _ in choices) < candidate.gpus:
        return None
    remaining = candidate.gpus - candidate.nodes
    placement = {}
    for limit, node in choices:
        extra = min(remaining, limit - 1)
        placement[node] = 1 + extra
        remaining -= extra
    return placement


def _start(task, nodes, active, now, policy, strict_deadlines):
    options = []
    for candidate in task.candidates:
        if strict_deadlines and task.deadline_s is not None:
            if candidate.upper_s is None or now + candidate.upper_s > task.deadline_s:
                continue
        placement = _place(candidate, nodes, active)
        if placement is None:
            continue
        duration = candidate.upper_s if strict_deadlines and candidate.upper_s is not None else candidate.runtime_s
        finish = now + duration
        misses_deadline = task.deadline_s is not None and finish > task.deadline_s
        if policy == 'resource-aware':
            priority = (misses_deadline, candidate.gpus * duration, finish, candidate.id)
        else:
            priority = (finish, candidate.id)
        options.append((priority, candidate, placement, finish))
    if not options:
        return None
    _, chosen, placement, finish = min(options, key=lambda item: item[0])
    return Allocation(task.id, chosen.id, now, finish,
                      placement, chosen.memory_mib_per_node, chosen.gpu_energy_j)


def simulate(tasks, nodes, policy, *, strict_deadlines=False):
    """Return event-based placements and simulated metrics for one policy."""
    started = perf_counter()
    if policy not in POLICIES:
        raise ValueError(f'Unknown scheduling policy {policy!r}')
    _validate(tasks, nodes)
    waiting = {task.id: task for task in tasks}
    active = []
    finished = {}
    unscheduled = {}
    now = min((task.arrival_s for task in tasks), default=0)
    while waiting or active:
        for allocation in active:
            if allocation.finish_s <= now:
                finished[allocation.task] = allocation
        active = [allocation for allocation in active if allocation.finish_s > now]
        ready = [task for task in waiting.values()
                 if task.arrival_s <= now and all(dep in finished for dep in task.dependencies)]
        def priority(task):
            deadline = task.deadline_s if task.deadline_s is not None else math.inf
            return (task.arrival_s, task.id) if policy == 'fcfs' else (deadline, task.arrival_s, task.id)

        for task in sorted(ready, key=priority):
            allocation = _start(task, nodes, active, now, policy, strict_deadlines)
            if allocation is not None:
                active.append(allocation)
                del waiting[task.id]
            elif _start(task, nodes, [], now, policy, strict_deadlines) is None:
                if not task.candidates:
                    reason = 'missing-model'
                elif not any(_place(candidate, nodes, []) for candidate in task.candidates):
                    reason = 'resource-infeasible'
                else:
                    reason = 'deadline-infeasible-or-missing-upper-bound'
                unscheduled[task.id] = reason
                del waiting[task.id]
            elif policy != 'resource-aware':
                # FCFS and EDF allow no backfilling past their first waiting task.
                break
        events = [allocation.finish_s for allocation in active]
        events.extend(task.arrival_s for task in waiting.values() if task.arrival_s > now)
        if not events:
            unscheduled.update(dict.fromkeys(waiting, 'dependency-unscheduled'))
            break
        now = min(events)
    allocations = sorted(finished.values(), key=lambda item: (item.start_s, item.task))
    first_arrival = min((task.arrival_s for task in tasks), default=0)
    makespan = max((allocation.finish_s - first_arrival for allocation in allocations), default=0)
    gpu_seconds = sum(sum(item.nodes.values()) * (item.finish_s - item.start_s) for item in allocations)
    deadlines = {task.id: task.deadline_s for task in tasks if task.deadline_s is not None}
    misses = sum(task not in finished or finished[task].finish_s > deadline
                 for task, deadline in deadlines.items())
    energy = [item.gpu_energy_j for item in allocations if item.gpu_energy_j is not None]
    return {
        'policy': policy, 'strict_deadlines': strict_deadlines,
        'allocations': [asdict(item) for item in allocations], 'unscheduled': unscheduled,
        'metrics': {
            'makespan_s': makespan, 'throughput_tasks_s': len(finished) / makespan if makespan else None,
            'completed_tasks': len(finished), 'deadline_tasks': len(deadlines), 'deadline_misses': misses,
            'gpu_utilization': gpu_seconds / (makespan * sum(node.gpus for node in nodes)) if makespan else None,
            'gpu_seconds': gpu_seconds, 'gpu_energy_j': sum(energy) if energy else None,
            'gpu_energy_tasks': len(energy), 'scheduling_overhead_s': perf_counter() - started,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--strict-deadlines', action='store_true')
    args = parser.parse_args()
    try:
        trace = json.loads(args.trace.read_text())
        if trace['provenance']['kind'] not in ('synthetic', 'measured') or not trace['provenance']['source']:
            raise ValueError('Trace provenance requires kind and source')
        nodes = [Node(**node) for node in trace['nodes']]
        tasks = []
        for row in trace['tasks']:
            candidates = tuple(Candidate(**item) for item in row['candidates'])
            tasks.append(Task(**dict(row, candidates=candidates)))
        result = dict(schema_version=1, execution='simulation', trace_provenance=trace['provenance'],
                      policies=[simulate(tasks, nodes, policy, strict_deadlines=args.strict_deadlines)
                                for policy in POLICIES])
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
