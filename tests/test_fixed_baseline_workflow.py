"""Area estimators consume one fixed baseline without changing the plotted data."""
from copy import deepcopy

import numpy as np
import pytest

from nmr_app.data import Spectrum
from nmr_app.preparation import baseline_ready, correction_trace
from nmr_app.quantification import calibration_rule
from nmr_app.rule_catalog import bind_calibration_rule, reconcile_rules
from nmr_app.targets import area_settings, locate_peaks, measure_peak_windows


def synthetic_preparation(max_ppm=3.9):
    x = np.linspace(-.15, max_ppm, 33001)
    y = np.zeros(x.shape, complex)
    # Explicit independent Lorentzian resonances; ethanol has 3:2 total area.
    for center, area, weights in ((0., .36, (1,)), (1.171, 3., (1,2,1)),
                                  (3.647, 2., (1,3,3,1))):
        weights = np.asarray(weights, float)
        for index, weight in enumerate(weights / weights.sum()):
            position = center + (index-(len(weights)-1)/2)*7/700
            gamma = 1.4/(2*700)
            y += area*weight/(np.pi*(gamma+1j*(x-position)))
    y += 2.5 + .8*x + 1j*(.7-.3*x)
    sp = Spectrum('known', x, y, 700., 'synthetic', 'known-fixed-baseline',
                  processing={'review_phase':{'method':'manual'}})
    return dict(phased=sp, settings=dict(method='manual', phase0=0., phase1=0., pivot=0.))


@pytest.mark.parametrize('baseline', ['none','constant','linear','joint_linear','asls','airpls'])
def test_compatible_area_choices_keep_baseline_choice_and_version(baseline):
    methods = ('integration','fit') if baseline in ('asls','airpls') else ('integration','fit','transition_fit')
    for method in methods:
        settings = area_settings(method, baseline)
        assert settings['baseline'] == baseline
        assert settings['area_method'] == method
        assert settings['baseline_workflow'] == 'fixed-local-baseline-v1'


@pytest.mark.parametrize('baseline', ['none','constant','linear','joint_linear'])
def test_switching_area_estimator_never_changes_baseline_or_displayed_phase(baseline):
    prep = synthetic_preparation()
    saved_spectrum = prep['phased'].signal.copy()
    found = locate_peaks(prep, ['tsp','ethanol_ch3','ethanol_ch2'], True)
    assert all(item['detected'] for item in found)
    before = deepcopy(found)
    reference = None
    for method in ('integration','fit','transition_fit'):
        items = measure_peak_windows(prep, found, method, baseline)
        for item in items:
            assert baseline_ready(item)
            trace = correction_trace(item['part'])
            assert np.array_equal(trace['phased'], item['part']['observed'])
            assert np.array_equal(trace['baseline'], item['part']['baseline'])
            assert np.array_equal(trace['corrected'], item['part']['corrected'])
        if reference is None:
            reference = items
        else:
            for original, item in zip(reference, items):
                for field in ('x','observed','baseline','corrected','baseline_id',
                              'imaginary_baseline','imaginary_observed'):
                    assert item['part'][field] == original['part'][field]
        assert found == before
        assert np.array_equal(prep['phased'].signal, saved_spectrum)


@pytest.mark.parametrize('baseline', ['asls','airpls'])
def test_complex_fit_does_not_invent_an_imaginary_smoothing_baseline(baseline):
    prep = synthetic_preparation()
    found = locate_peaks(prep, ['ethanol_ch3'], True)
    integrated = measure_peak_windows(prep, found, 'integration', baseline)[0]
    item = measure_peak_windows(prep, found, 'fit', baseline)[0]
    assert baseline_ready(item)
    assert item['method'] == 'fit'
    assert item['part']['baseline'] == integrated['part']['baseline']
    assert item['part']['corrected'] == integrated['part']['corrected']
    with pytest.raises(ValueError): area_settings('transition_fit',baseline)
    with pytest.raises(ValueError): measure_peak_windows(prep,found,'transition_fit',baseline)


def test_old_joint_baseline_calibration_cannot_survive_new_fixed_workflow():
    old_context = dict(area_method='transition_fit', baseline='linear',
                       phase=dict(method='reference', phase0=0., phase1=0.))
    config = dict(signal_id='ethanol_ch3', kind='calibration',
                  reference_signal_id='tsp', reference_mM=None)
    curve = calibration_rule([dict(concentration_mM=c, response=10*c) for c in (.1,.2,.3)],
                             'ethanol_ch3', 'transition_fit')
    curve['processing_context'] = old_context
    bound = bind_calibration_rule(curve, config, old_context)
    current = dict(old_context, baseline_workflow='fixed-local-baseline-v1')
    result = reconcile_rules([config], current, {'ethanol_ch3':bound})
    assert not result['rules']
    assert 'rebuild' in result['pending']['ethanol_ch3'].lower()
    assert bound['processing_context'] == old_context


def test_rejected_area_fit_preserves_fixed_baseline_and_never_uses_another_model(monkeypatch):
    prep = synthetic_preparation()
    found = locate_peaks(prep, ['ethanol_ch3'], True)
    expected = measure_peak_windows(prep, found, 'integration', 'linear')[0]
    calls = []
    def rejected(*args, **kwargs):
        calls.append(kwargs['fixed_baseline'].copy())
        return dict(accepted=False, area=123., reasons=['deliberate-rejection'])
    def forbidden(*args, **kwargs):
        raise AssertionError('Rejected transition fit switched to another model')
    monkeypatch.setattr('nmr_app.fixed_baseline.fit_registered_peak', rejected)
    monkeypatch.setattr('nmr_app.fixed_baseline._lorentzian_area', forbidden)
    monkeypatch.setattr('nmr_app.targets.measure', forbidden)
    item = measure_peak_windows(prep, found, 'transition_fit', 'linear')[0]
    assert len(calls) == 2  # One target and the one shared reference.
    assert item['method'] == 'transition_fit' and item['area'] is None
    assert baseline_ready(item)
    assert item['part']['transition_area'] is None
    assert item['part']['baseline'] == expected['part']['baseline']
    assert item['part']['corrected'] == expected['part']['corrected']
    assert item['measurement']['tsp']['transition_area'] is None


@pytest.mark.parametrize('signal,center,weights,area', [
    ('tsp',0.,(1,),.36), ('ethanol_ch3',1.171,(1,2,1),3.),
    ('ethanol_ch2',3.647,(1,3,3,1),2.),
])
def test_fixed_zero_background_recovers_known_isolated_peak_area(signal, center, weights, area):
    from nmr_app.fixed_baseline import baseline_part, apply_area
    x = np.linspace(center-.1, center+.1, 4001)
    gamma = 1.4/(2*700)
    weights = np.asarray(weights, float)
    y = np.zeros(x.shape, complex)
    finite_area = 0.
    for index, fraction in enumerate(weights/weights.sum()):
        position = center + (index-(len(weights)-1)/2)*7/700
        y += area*fraction/(np.pi*(gamma+1j*(x-position)))
        finite_area += area*fraction/np.pi*(np.arctan((x[-1]-position)/gamma)
                                            -np.arctan((x[0]-position)/gamma))
    spectrum = Spectrum('isolated',x,y,700.,'synthetic','isolated')
    part = baseline_part(spectrum,signal,[x[0],x[-1]],'none')
    saved = deepcopy(part)
    direct = apply_area(part,spectrum,signal,'integration')
    assert direct['area'] == pytest.approx(finite_area,rel=1e-7)
    lorentzian = apply_area(part,spectrum,signal,'fit')
    assert lorentzian['fit_quality']['success']
    assert lorentzian['fit_area'] == pytest.approx(area,rel=1e-6)
    transition = apply_area(part,spectrum,signal,'transition_fit')
    assert transition['transition_fit']['accepted'], transition['transition_fit']['reasons']
    assert transition['transition_area'] == pytest.approx(area,rel=1e-6)
    assert part == saved
    for result in (direct,lorentzian,transition):
        assert result['baseline'] == part['baseline']
        assert result['corrected'] == part['corrected']






def test_joint_baseline_never_substitutes_another_estimator_for_unsupported_peaks(monkeypatch):
    prep = synthetic_preparation()
    found = locate_peaks(prep,['ethanol_ch3'],True)
    found[0]['signal_id']='unconfigured_peak'
    def forbidden(*args,**kwargs):
        raise AssertionError('An unconfigured peak was fitted')
    monkeypatch.setattr('nmr_app.fixed_baseline.fit_registered_peak',forbidden)
    item = measure_peak_windows(prep,found,'integration','joint_linear')[0]
    assert item['area'] is None and not item.get('measurement')
    assert item['failure_kind']=='unsupported_peak_model'
    assert not baseline_ready(item)
