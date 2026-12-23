from application_advisor.descriptor import template
from application_advisor.engine import advise
from application_advisor.workloads import fingerprint


def test_workload_support_distinguishes_adapter_from_validation():
    gemm = template('Distributed Dense GEMM')
    assert fingerprint(gemm).workload_support == 'EXECUTABLE_GEMM'
    for name, classification in (
        ('Distributed 3D Stencil', 'ANALYTICAL_MODEL'),
        ('Distributed FFT', 'CHARACTERIZATION_ONLY'),
        ('Reverse Time Migration', 'CHARACTERIZATION_ONLY'),
    ):
        descriptor = template(name)
        assert fingerprint(descriptor).workload_support == classification
        report = advise(descriptor, ['sdumont'])
        assert report.workload_support == classification
        assert report.target_validation != 'VALIDATED'
        assert not report.recommendations


def test_descriptor_measurement_claim_is_unverified_until_audited():
    from application_advisor.descriptor import Provenance
    descriptor = template('Distributed Dense GEMM')
    descriptor.provenance = Provenance(classification='measured', source='Unreviewed application profile')
    feature = fingerprint(descriptor).features['Precision']
    assert feature.provenance == 'UNVERIFIED'
    assert feature.source == 'Unreviewed application profile'
