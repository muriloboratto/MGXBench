import json

import pytest

from autotuning.energy import integrate_gpu_power
from configuration.sample_multinode_gpu_telemetry import analyze


def test_integrate_power_on_measured_window_for_all_devices():
    data = [('a', 0, 20), ('a', 2, 40), ('a', 4, 60),
            ('b', 0, 40), ('b', 2, 40), ('b', 4, 40)]
    result = integrate_gpu_power(data, ('a', 'b'), 1, 3, max_sample_gap_s=2)
    assert result['gpu_energy_j'] == 160
    assert result['mean_gpu_power_w'] == 40
    assert result['devices']['a']['max_sample_gap_s'] == 2


def test_reject_unbracketed_and_sparse_power_sampling():
    options = dict(device_ids=['a'], start_s=1, finish_s=3, max_sample_gap_s=2)
    with pytest.raises(ValueError, match='bracket'):
        integrate_gpu_power([('a', 2, 20), ('a', 4, 20)], **options)
    with pytest.raises(ValueError, match='maximum gap'):
        integrate_gpu_power([('a', 0, 20), ('a', 4, 20)], **options)


def test_multinode_telemetry_uses_each_nodes_clock_and_rank_placement(tmp_path):
    logs = []
    for rank, host, offset, watts in ((0, 'a', 100, 40), (1, 'b', 900, 60)):
        (tmp_path / f'node-{host}.json').write_text(json.dumps({'rank': rank}))
        (tmp_path / f'host-rss-rank-{rank}.kib').write_text(str(100 + rank))
        lines = ['uuid,pci_bus,monotonic_s,watts,device_used_mib']
        lines.extend(f'{host},0000:03:00.0,{offset+i/10},{watts},{64+i}' for i in range(25))
        (tmp_path / f'gpu-{host}.csv').write_text('\n'.join(lines) + '\n')
        logs.extend([f'MGX_PLACEMENT rank={rank} node={host} pci_bus=0000:03:00.0',
                     f'MGX_NODE_WINDOW rank={rank} start={offset+.2} end={offset+2.2}'])
    evidence = analyze(tmp_path, '\n'.join(logs), 2, 2, 4, 0.5, True)
    assert evidence['power']['gpu_energy_j'] == pytest.approx(200)
    assert [row['node'] for row in evidence['ranks']] == ['a', 'b']
    assert [row['peak_process_rss_kib'] for row in evidence['ranks']] == [100, 101]
