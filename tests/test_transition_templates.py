"""Arbitrary transition templates retain their supplied offsets and intensities."""
import numpy as np
import pytest

from nmr_app.multiplet_phase import fit_multiplet_phase, phased_template_lineshape


OFFSETS = np.array([-13.7, -4.2, 2.8, 14.8])
WEIGHTS = np.array([.13, .21, .39, .27])


def independent_template(x, center, width, scale, area, phase, increment,
                         offsets=OFFSETS, weights=WEIGHTS, spacing=8.2):
    gamma = width / (2 * 700.)
    signal = np.zeros(x.shape, complex)
    for offset, weight in zip(offsets, weights / weights.sum()):
        displacement = x-center-offset*scale/700.
        absorption = gamma / (np.pi*(gamma*gamma+displacement*displacement))
        dispersion = -displacement / (np.pi*(gamma*gamma+displacement*displacement))
        angle = np.deg2rad(phase+offset/spacing*increment)
        signal += area*weight*(absorption+1j*dispersion)*np.exp(1j*angle)
    return signal


@pytest.mark.parametrize('fixed', [False, True])
def test_unequal_template_recovers_area_scale_and_phase_with_joint_or_fixed_background(fixed):
    center = 1.757
    x = np.linspace(center-.08, center+.08, 1601)
    z = (x-center)/.08
    baseline = 12+19*z+1j*(-7+11*z)
    if fixed:
        baseline += 3*z*z+2j*np.cos(z*3)
    truth = dict(width=1.6, scale=1.04, area=2.35, phase=17., increment=21.)
    rng = np.random.default_rng(217)
    observed = independent_template(x, center, **truth)+baseline
    observed += rng.normal(0,.001,len(x))+1j*rng.normal(0,.001,len(x))
    background_arg = baseline.copy() if fixed else None
    model = fit_multiplet_phase(x, observed, (x[0],x[-1]), 700., weights=WEIGHTS,
        center_guess_ppm=center, fixed_baseline=background_arg,
        template_offsets_hz=OFFSETS, phase_spacing_hz=8.2)
    assert model['accepted'], model['reasons']
    assert model['area'] == pytest.approx(truth['area'],rel=1e-5)
    assert model['coupling_scale'] == pytest.approx(truth['scale'],abs=1e-5)
    assert model['width_hz'] == pytest.approx(truth['width'],abs=1e-4)
    assert model['phase_deg'] == pytest.approx(truth['phase'],abs=.002)
    assert model['phase_increment_deg'] == pytest.approx(truth['increment'],abs=.002)
    assert model['j_hz'] is None and model['phase_basis']=='frequency_offset'
    assert np.array_equal(model['template_offsets_hz'],OFFSETS)
    assert np.allclose(model['line_weights'],WEIGHTS)
    assert np.allclose(model['line_phases_deg'],truth['phase']+OFFSETS/8.2*truth['increment'],atol=.002)
    assert model['effective_evolution_ms']==pytest.approx(21/(360*8.2*1.04)*1000,rel=1e-4)
    if fixed:
        assert np.array_equal(model['real_baseline'],baseline.real)
        assert np.array_equal(model['imag_baseline'],baseline.imag)
        assert np.array_equal(background_arg,baseline)
    else:
        assert np.max(abs(np.asarray(model['real_baseline'])-baseline.real)) < .001


def test_template_lineshape_matches_independent_nonbinomial_signal():
    x = np.linspace(1.68,1.84,1601)
    actual = phased_template_lineshape(x,1.757,1.6,1.04,700.,WEIGHTS,OFFSETS,8.2,21)
    expected = independent_template(x,1.757,1.6,1.04,1.,0.,21)
    assert np.allclose(actual,expected,rtol=1e-12,atol=1e-12)


def test_template_outside_scale_bounds_is_rejected_without_replacing_template():
    x = np.linspace(1.68,1.84,1601)
    observed = independent_template(x,1.757,1.6,1.22,2.,13.,18.)
    model = fit_multiplet_phase(x,observed,(x[0],x[-1]),700.,weights=WEIGHTS,
        center_guess_ppm=1.757,fixed_baseline=np.zeros(len(x),complex),
        template_offsets_hz=OFFSETS,phase_spacing_hz=8.2,template_scale_bounds=(.95,1.05))
    assert not model['accepted']
    assert 'parameter_at_search_boundary' in model['reasons']
    assert np.array_equal(model['template_offsets_hz'],OFFSETS)
    assert np.allclose(model['line_weights'],WEIGHTS)


@pytest.mark.parametrize('extra', [
    dict(template_offsets_hz=[0.,1.]),
    dict(template_offsets_hz=[0.,1.,np.nan,3.]),
    dict(template_offsets_hz=[1.,1.,1.,1.]),
    dict(phase_spacing_hz=0.),
    dict(template_scale_bounds=(1.1,.9)),
    dict(width_bounds_hz=(0.,20.)),
])
def test_invalid_template_configuration_is_rejected(extra):
    x = np.linspace(1.68,1.84,1601)
    kwargs = dict(template_offsets_hz=OFFSETS,phase_spacing_hz=8.2)
    kwargs.update(extra)
    with pytest.raises(ValueError):
        fit_multiplet_phase(x,np.zeros(len(x),complex),(x[0],x[-1]),700.,weights=WEIGHTS,**kwargs)


def test_configured_width_range_allows_resolved_broad_heteronuclear_triplet():
    x = np.linspace(6.7,7.3,2001)
    observed = independent_template(x,7.,30.,1.,2.3,20.,10.,
        offsets=np.array([-52.4,0.,52.4]),weights=np.ones(3),spacing=52.4)
    model = fit_multiplet_phase(x,observed,(6.7,7.3),700.,weights=(1,1,1),
        j_initial_hz=52.4,j_bounds_hz=(43.,61.),center_guess_ppm=7.,
        fixed_baseline=np.zeros(len(x),complex),width_bounds_hz=(.25,80.))
    assert model['accepted'], model['reasons']
    assert model['width_hz']==pytest.approx(30.,abs=1e-4)
    assert model['j_hz']==pytest.approx(52.4,abs=1e-4)
    assert model['area']==pytest.approx(2.3,rel=1e-5)
