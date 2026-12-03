import pytest

from autotuning.energy import integrate_gpu_power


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
