import pytest

from autotuning.scheduling import Candidate, Node, Task, simulate


def test_placement_keeps_gpu_and_memory_capacity_and_waits_for_dependencies():
    candidate = Candidate('wide', 4, 3, 2, 2, 6, topology='fabric-a')
    nodes = (Node('a', 2, 10, 'fabric-a'), Node('b', 2, 10, 'fabric-a'),
             Node('c', 4, 10, 'fabric-b'))
    tasks = (Task('a', 1024, 0, None, (candidate,)),
             Task('b', 1024, 0, 3, (candidate,)),
             Task('c', 1024, 0, None, (candidate,), ('b',)))
    result = simulate(tasks, nodes, 'edf')
    assert [(row['task'], row['start_s'], row['nodes']) for row in result['allocations']] == [
        ('b', 0, {'a': 2, 'b': 1}), ('a', 4, {'a': 2, 'b': 1}), ('c', 8, {'a': 2, 'b': 1}),
    ]
    assert result['metrics']['deadline_misses'] == 1
    assert result['metrics']['gpu_seconds'] == 36


def test_strict_deadline_and_missing_model_classification():
    candidate = Candidate('fast', 2, 1, 1, 1, 1)
    tasks = (Task('unknown', 16, 0, None, ()),
             Task('strict', 16, 0, 3, (candidate,)),
             Task('dependent', 16, 0, None, (candidate,), ('unknown',)))
    result = simulate(tasks, [Node('gpu', 1, 1)], 'fcfs', strict_deadlines=True)
    assert result['unscheduled'] == {
        'unknown': 'missing-model',
        'strict': 'deadline-infeasible-or-missing-upper-bound',
        'dependent': 'dependency-unscheduled',
    }
    assert result['metrics']['deadline_misses'] == 1


def test_gpu_seconds_policy_and_impossible_topology():
    nodes = [Node('gpu', 2, 10, 'A')]
    fast = Candidate('fast', 2, 2, 1, 2, 1)
    cheap = Candidate('cheap', 3, 1, 1, 1, 1)
    impossible = Candidate('remote', 1, 1, 1, 1, 0, topology='B')
    tasks = [Task('compare', 1024, 0, 5, (fast, cheap)),
             Task('remote', 1024, 0, None, (impossible,))]
    assert simulate(tasks, nodes, 'fcfs')['allocations'][0]['candidate'] == 'fast'
    result = simulate(tasks, nodes, 'resource-aware')
    assert result['allocations'][0]['candidate'] == 'cheap'
    assert result['unscheduled'] == {'remote': 'resource-infeasible'}


def test_reject_cycles_before_scheduling():
    with pytest.raises(ValueError, match='Cyclic'):
        simulate([Task('a', 32, 0, None, (), ('a',))], [Node('gpu', 1, 1)], 'edf')


def test_strict_scheduling_reserves_until_the_upper_runtime_bound():
    candidate = Candidate('fast', 1, 1, 1, 1, 0, upper_s=3)
    tasks = [Task('a', 32, 0, None, (candidate,)),
             Task('b', 32, 0, 5, (candidate,), ('a',))]
    result = simulate(tasks, [Node('gpu', 1, 1)], 'fcfs', strict_deadlines=True)
    assert result['allocations'][0]['finish_s'] == 3
    assert result['unscheduled'] == {'b': 'deadline-infeasible-or-missing-upper-bound'}
