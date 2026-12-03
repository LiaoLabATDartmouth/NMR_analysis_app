"""Analytical checks of exact Hamiltonian frequencies and proton-area units."""
import numpy as np
import pytest

from nmr_app.spin_system import (DSS_GROUPS, DSS_MODEL_REVISION,
                                dss_transitions, spin_half_transitions)


def test_one_spin_has_one_hz_frequency_and_one_proton_area():
    result = spin_half_transitions([1.25], {}, 700.)
    assert result['frequencies_hz'] == pytest.approx([875.])
    assert result['intensities'] == pytest.approx([1.])
    assert result['weights'] == pytest.approx([1.])
    assert result['raw_total_area_protons'] == pytest.approx(1.)
    assert result['discarded_area_protons'] == 0


def test_reference_singlet_retains_zero_frequency():
    result = spin_half_transitions([0.], {}, 700.)
    assert result['frequencies_hz'] == [0.]
    assert result['intensities'] == [1.]


@pytest.mark.parametrize('separation_hz,coupling_hz', [(700., 7.), (20., 12.)])
def test_two_nonequivalent_spins_match_analytic_ab_frequencies_and_roofing(separation_hz, coupling_hz):
    low = 700.; high = low+separation_hz; center = (low+high)/2
    root = np.sqrt(separation_hz**2+coupling_hz**2)
    expected_frequencies = [center-(root+coupling_hz)/2,
                            center-(root-coupling_hz)/2,
                            center+(root-coupling_hz)/2,
                            center+(root+coupling_hz)/2]
    outer = .5*(1-coupling_hz/root); inner = .5*(1+coupling_hz/root)
    result = spin_half_transitions([low/700, high/700], {(0, 1):coupling_hz}, 700.)
    assert result['frequencies_hz'] == pytest.approx(expected_frequencies, abs=1e-8)
    assert result['intensities'] == pytest.approx([outer, inner, inner, outer], abs=1e-11)
    assert result['raw_total_area_protons'] == pytest.approx(2., abs=1e-12)


@pytest.mark.parametrize('coupling', [-12., 0., 12.])
def test_two_magnetically_equivalent_spins_do_not_split_each_other(coupling):
    result = spin_half_transitions([1.25, 1.25], {(0, 1):coupling}, 700.)
    assert result['frequencies_hz'] == pytest.approx([875.], abs=1e-10)
    assert result['intensities'] == pytest.approx([2.], abs=1e-12)


def test_uncoupled_spin_intensity_is_additive_and_degenerate_lines_merge():
    result = spin_half_transitions([.5, .5, 1., 2.], {}, 600.)
    assert result['frequencies_hz'] == pytest.approx([300., 600., 1200.])
    assert result['intensities'] == pytest.approx([2., 1., 1.])
    assert sum(result['weights']) == pytest.approx(1.)
    assert result['raw_total_area_protons'] == pytest.approx(4.)


def test_matrix_and_pair_mapping_agree_and_uniform_shift_moves_only_frequency():
    coupling = np.array([[0., -12., 6.], [-12., 0., 8.], [6., 8., 0.]])
    mapped = {(0, 1):-12., (0, 2):6., (1, 2):8.}
    shifts = np.array([1.6, 1.65, 1.75])
    result = spin_half_transitions(shifts, coupling, 700.)
    equivalent = spin_half_transitions(shifts, mapped, 700.)
    moved = spin_half_transitions(shifts+.25, mapped, 700.)
    assert result['frequencies_hz'] == pytest.approx(equivalent['frequencies_hz'])
    assert result['intensities'] == pytest.approx(equivalent['intensities'])
    assert np.asarray(moved['frequencies_hz'])-result['frequencies_hz'] == pytest.approx(np.full(len(result['frequencies_hz']),175.), abs=1e-7)
    assert moved['intensities'] == pytest.approx(result['intensities'], abs=1e-10)


def test_negative_combination_transitions_are_recorded_not_folded():
    result = spin_half_transitions([.6,.65,1.75], {(0,1):-12.,(0,2):6.,(1,2):8.}, 700.)
    raw_frequency = np.asarray(result['raw_frequencies_hz'])
    raw_strength = np.asarray(result['raw_intensities'])
    negative = raw_frequency < -result['merge_tolerance_hz']
    assert result['excluded_negative_area_protons'] == pytest.approx(raw_strength[negative].sum())
    assert result['excluded_negative_area_protons'] > 0
    assert np.all(np.asarray(result['frequencies_hz']) >= 0)
    assert result['retained_total_area_protons']+result['discarded_area_protons'] == pytest.approx(3.)
    for frequency in raw_frequency[negative & (raw_strength>1e-8)]:
        assert np.min(abs(np.asarray(result['frequencies_hz'])+frequency)) > 1e-5


@pytest.mark.parametrize('frequency', [499.84, 600., 700., 800.])
def test_dss_three_regions_preserve_six_proton_area_and_record_discarded_strength(frequency):
    groups = [dss_transitions(frequency, sid) for sid in DSS_GROUPS]
    assert sum(g['raw_area_protons'] for g in groups) == pytest.approx(6., abs=1e-11)
    assert sum(g['retained_area_protons'] for g in groups) == pytest.approx(groups[0]['system_retained_area_protons'])
    for group in groups:
        assert group['raw_area_protons'] == pytest.approx(2., abs=2e-6)
        assert group['retained_area_protons'] == pytest.approx(2., abs=2e-6)
        assert sum(group['weights']) == pytest.approx(1., abs=1e-12)
        assert len(group['weights']) > 5  # Exact transition pattern is not a guessed quintet.
        assert np.all(np.asarray(group['weights']) > 0)
        assert np.all(np.diff(group['offsets_hz']) > 0)
        assert np.allclose(np.asarray(group['offsets_hz'])+group['center_ppm']*frequency,
                           group['frequencies_hz'])
        assert group['system_discarded_fraction'] < 1e-7
        assert group['system_discarded_fraction'] >= 0
        assert group['model_revision'] == DSS_MODEL_REVISION
        assert len(group['model_revision']) == 64


def test_dss_cache_does_not_expose_mutable_result():
    original = dss_transitions(700., 'dss_176')
    saved = original['weights'][0]
    original['weights'][0] = 99.
    original['center_ppm'] = -100.
    again = dss_transitions(700., 'dss_176')
    assert again['weights'][0] == saved
    assert again['center_ppm'] == 1.757


@pytest.mark.parametrize('shifts,couplings,frequency', [
    ([], {}, 700.), ([1.], {}, 0.), ([1.], {}, np.nan),
    ([np.nan], {}, 700.), ([1., 2.], {(0, 2):7.}, 700.),
    ([1., 2.], {(0, 1):7., (1, 0):7.}, 700.),
    ([1., 2.], [[0., 7.], [0., 0.]], 700.),
    ([1., 2.], [[1., 7.], [7., 0.]], 700.),
    ([1., 2.], {(0, 1):np.inf}, 700.),
])
def test_invalid_spin_system_does_not_produce_a_template(shifts, couplings, frequency):
    with pytest.raises(ValueError):
        spin_half_transitions(shifts, couplings, frequency)


def test_unknown_dss_group_and_bad_field_rejected():
    with pytest.raises(ValueError): dss_transitions(700., 'ethanol_ch3')
    with pytest.raises(ValueError): dss_transitions(-700., 'dss_063')
