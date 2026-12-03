import numpy as np
import pytest

from nmr_app.multiplet_phase import fit_multiplet_phase


def independent_signal(x, center, weights, area, phase, increment, width=1.6, coupling=7.0):
    """Generate each absorption/dispersion pair independently of the fit helper."""
    gamma = width / (2 * 700)
    result = np.zeros(len(x), complex)
    for index, weight in enumerate(weights):
        offset = index - (len(weights) - 1) / 2
        displacement = x - center - offset * coupling / 700
        absorption = gamma / (np.pi * (gamma**2 + displacement**2))
        dispersion = -displacement / (np.pi * (gamma**2 + displacement**2))
        result += area * weight / sum(weights) * (absorption + 1j * dispersion) * np.exp(
            1j * np.deg2rad(phase + offset * increment))
    return result


@pytest.mark.parametrize('weights,center', [((1, 2, 1), 1.171), ((1, 3, 3, 1), 3.647), ((1,), 0.0)])
def test_fixed_complex_background_preserves_both_quadratures_and_recovers_area(weights, center):
    # Descending acquisition axis and points outside the fit window exercise
    # alignment. A curved background prevents a hidden straight-line refit from
    # satisfying this contract accidentally.
    x = np.linspace(center + .09, center - .09, 1801)
    z = (x - center) / .06
    baseline = 11 + 20*z + 7*z*z + 1j * (-9 + 3*z + 5*np.cos(z*2.1))
    area, phase = 2.35, 31.0
    increment = 24.0 if len(weights) > 1 else 0.0
    rng = np.random.default_rng(103)
    signal = independent_signal(x, center, weights, area, phase, increment)
    signal += baseline + rng.normal(0, .002, len(x)) + 1j*rng.normal(0, .002, len(x))
    before = baseline.copy()
    fitted = fit_multiplet_phase(x, signal, (center-.06, center+.06), 700, weights,
                                 center_guess_ppm=center, fixed_baseline=baseline)
    assert fitted['accepted'], fitted['reasons']
    assert fitted['baseline_mode'] == 'fixed'
    assert fitted['algorithm'] == 'fixed-background-transition-phase v1'
    assert fitted['area'] == pytest.approx(area, rel=1e-5)
    assert fitted['phase_deg'] == pytest.approx(phase, abs=.001)
    assert fitted['phase_increment_deg'] == pytest.approx(increment, abs=.001)
    assert fitted['fitted_parameter_count'] == (6 if len(weights) > 1 else 4)
    keep = (x >= center-.06) & (x <= center+.06)
    order = np.argsort(x[keep])
    assert np.array_equal(fitted['x'], x[keep][order])
    assert np.array_equal(fitted['real_baseline'], baseline.real[keep][order])
    assert np.array_equal(fitted['imag_baseline'], baseline.imag[keep][order])
    assert np.array_equal(baseline, before)
    model = np.asarray(fitted['real_model']) + 1j*np.asarray(fitted['imag_model'])
    assert np.max(abs(model-signal[keep][order])) < .02
    assert 'Conditional on the fixed baseline' in fitted['uncertainty_assumption']


def test_wrong_fixed_baseline_is_rejected_without_refitting_or_fallback():
    x = np.linspace(1.11, 1.23, 1201)
    signal = independent_signal(x, 1.171, (1, 2, 1), 1.2, 25, 20)
    # This strong, curved mismatch cannot be represented by the peak model.
    signal += 1000*np.sin((x-1.171)*190) + 700j*np.cos((x-1.171)*150)
    supplied = np.full(len(x), 12+3j)
    fitted = fit_multiplet_phase(x, signal, (1.11, 1.23), 700,
                                 center_guess_ppm=1.171, fixed_baseline=supplied)
    assert not fitted['accepted']
    assert 'complex_residual_above_0p30' in fitted['reasons']
    assert fitted['baseline_mode'] == 'fixed'
    assert fitted['algorithm'] == 'fixed-background-transition-phase v1'
    assert np.array_equal(fitted['real_baseline'], supplied.real)
    assert np.array_equal(fitted['imag_baseline'], supplied.imag)


@pytest.mark.parametrize('baseline', [np.zeros(199), np.full(200, np.nan), np.full(200, complex(1, np.inf))])
def test_fixed_baseline_requires_finite_matching_original_axis(baseline):
    x = np.linspace(1.11, 1.23, 200)
    with pytest.raises(ValueError, match='fixed complex baseline'):
        fit_multiplet_phase(x, np.zeros(200, complex), (1.11, 1.23), 700,
                            fixed_baseline=baseline)


def test_omitted_baseline_keeps_legacy_joint_fit():
    x = np.linspace(1.11, 1.23, 1201)
    baseline = 10 + 20*(x-1.171) + 1j*(15 - 50*(x-1.171))
    signal = independent_signal(x, 1.171, (1, 2, 1), 1.8, 19, 27) + baseline
    fitted = fit_multiplet_phase(x, signal, (1.11, 1.23), 700, center_guess_ppm=1.171)
    assert fitted['accepted'], fitted['reasons']
    assert fitted['algorithm'] == 'linear-transition-phase v1'
    assert fitted['baseline_mode'] == 'joint_linear'
    assert fitted['fitted_parameter_count'] == 10
    assert fitted['area'] == pytest.approx(1.8, rel=1e-6)
    assert np.allclose(fitted['real_baseline'], baseline.real, atol=1e-6)
    assert np.allclose(fitted['imag_baseline'], baseline.imag, atol=1e-6)
