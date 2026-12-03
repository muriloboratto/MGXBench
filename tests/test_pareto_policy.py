from autotuning.resource_selection import ranked_candidates


def test_balanced_pareto_keeps_frontier_and_picks_normalized_compromise():
    rows = [dict(calibration_file=name, predicted_s=time, predicted_gpu_seconds=cost)
            for name, time, cost in [('fast', 1, 10), ('cheap', 5, 5), ('middle', 2, 7),
                                      ('tie', 2, 7), ('dominated', 3, 8)]]
    assert ranked_candidates(rows.copy(), 'pareto')[0]['calibration_file'] == 'fast'
    balanced = ranked_candidates(rows, 'pareto', pareto_policy='balanced')
    assert [row['calibration_file'] for row in balanced] == ['middle', 'tie', 'fast', 'cheap', 'dominated']
    assert [row['pareto_optimal'] for row in balanced] == [True, True, True, True, False]
