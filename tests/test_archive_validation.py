from configuration.archive_validation import _matched_provenance, _sample_rows


def test_normalize_benchmark_failure_without_losing_raw_diagnostic():
    report = {
        'command_args': {'size': 2048, 'decomposition': '2d', 'ranks': 4},
        'failures': [{'library': 'MMM', 'iteration': 0, 'error': 'invalid time', 'log': 'failure.log'}],
    }
    row, = _sample_rows({'job_id': '1'}, report)
    assert row['repetition'] == 1
    assert row['status'] == 'failed'
    assert row['failure_message'] == 'invalid time'
    assert row['failure_log'] == 'failure.log'
    assert row['seconds'] is None


def test_matching_requires_the_archived_binary_and_topology():
    obs = {'binary_sha256': 'binary', 'job_topology_sha256': 'topology',
           'ranks': 4, 'decomposition': '2d', 'gpu_model': 'V100', 'driver': '1',
           'nodes': '1', 'gpus_per_node': '4'}
    signature = {'id': 'signed', 'binary_sha256': 'binary',
                 'ranks': 4, 'decomposition': '2d', 'gpu_models': ['V100'], 'driver_versions': ['1'],
                 'slurm_nodes': 1, 'gpus_per_node': 4, 'local_topology_sha256': 'topology'}
    assert _matched_provenance(obs, {'architecture_id': 'signed'}, signature)
    assert not _matched_provenance(dict(obs, binary_sha256='other'), {'architecture_id': 'signed'}, signature)
    assert not _matched_provenance(dict(obs, job_topology_sha256=None), {'architecture_id': 'signed'}, signature)
