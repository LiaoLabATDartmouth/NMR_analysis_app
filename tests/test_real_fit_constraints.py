"""Real-only peak fits obey the configured model limits without changing baseline."""
from types import SimpleNamespace

import numpy as np
import pytest

from nmr_app.fixed_baseline import _lorentzian_area, measured_part_area
from nmr_app.peak_models import model_definition


def independent_absorption(x, center, offsets_hz, weights, width_hz, area=2.3):
    gamma = width_hz/(2*700.)
    result = np.zeros_like(x)
    for offset, weight in zip(offsets_hz, np.asarray(weights)/np.sum(weights)):
        result += area*weight*gamma/(np.pi*((x-center-offset/700.)**2+gamma**2))
    return result


def fixed_part(x, corrected):
    baseline = 3.+5.*(x-np.mean(x))
    return dict(x=x.tolist(), window=[float(x[0]),float(x[-1])],
                observed=(corrected+baseline).tolist(), corrected=corrected.tolist(),
                baseline=baseline.tolist(), area=float(np.trapezoid(corrected,x)),
                snr=1000., flags=[])


@pytest.mark.parametrize('signal,center,width,half', [
    ('tsp',0.,2.,.04), ('ammonium_triplet',7.,30.,.2),
])
def test_real_registered_widths_recover_valid_peak_and_freeze_background(signal,center,width,half):
    spec=model_definition(signal,700.)
    x=np.linspace(center-half,center+half,3001)
    offsets=(np.arange(len(spec['weights']))-(len(spec['weights'])-1)/2)*spec['j']
    part=fixed_part(x,independent_absorption(x,center,offsets,spec['weights'],width))
    saved_baseline=list(part['baseline'])
    result=_lorentzian_area(part,SimpleNamespace(frequency_mhz=700.),signal)
    assert result['fit_quality']['accepted'],result['fit_quality']['reasons']
    assert result['fit_area']==pytest.approx(2.3,rel=1e-6)
    assert result['fit_quality']['width_hz']==pytest.approx(width,rel=1e-6)
    assert result['fit_baseline']==saved_baseline==result['baseline']


def test_real_default_width_limit_rejects_converged_out_of_bounds_singlet():
    x=np.linspace(-.04,.04,1601)
    part=fixed_part(x,independent_absorption(x,0.,[0.],[1.],30.))
    result=_lorentzian_area(part,SimpleNamespace(frequency_mhz=700.),'tsp')
    assert result['fit_quality']['success']
    assert result['fit_quality']['width_hz']<=20.
    assert 'width_hz' in result['fit_quality']['boundary_parameters']
    assert 'parameter_at_search_boundary' in result['fit_quality']['reasons']
    assert result['fit_quality']['diagnostic_fit_area']>0
    assert result['fit_area'] is None
    assert measured_part_area(result,'fit') is None


def test_real_template_scale_boundary_is_not_a_valid_area():
    spec=model_definition('dss_063',700.)
    x=np.linspace(.55,.71,1601)
    observed=independent_absorption(x,spec['center_ppm'],
        np.asarray(spec['template_offsets_hz'])*1.22,spec['weights'],2.)
    part=fixed_part(x,observed)
    result=_lorentzian_area(part,SimpleNamespace(frequency_mhz=700.),'dss_063')
    assert result['fit_quality']['coupling_scale']<=1.15
    assert 'j_hz' in result['fit_quality']['boundary_parameters']
    assert 'parameter_at_search_boundary' in result['fit_quality']['reasons']
    assert result['fit_area'] is None


def test_real_fit_rejects_partial_multiplet_even_if_central_line_fits():
    x=np.linspace(6.95,7.05,1001)
    part=fixed_part(x,independent_absorption(x,7.,[-52.4,0.,52.4],[1,1,1],3.2))
    result=_lorentzian_area(part,SimpleNamespace(frequency_mhz=700.),'ammonium_triplet')
    assert 'multiplet_not_contained_in_window' in result['fit_quality']['reasons']
    assert result['fit_area'] is None


def test_real_template_fit_preserves_non_binomial_pattern():
    spec=model_definition('dss_176',700.)
    x=np.linspace(1.65,1.86,2101)
    part=fixed_part(x,independent_absorption(x,spec['center_ppm'],
        np.asarray(spec['template_offsets_hz'])*1.04,spec['weights'],1.7))
    saved_baseline=list(part['baseline'])
    result=_lorentzian_area(part,SimpleNamespace(frequency_mhz=700.),'dss_176')
    assert result['fit_quality']['accepted'],result['fit_quality']['reasons']
    assert result['fit_area']==pytest.approx(2.3,rel=1e-5)
    assert result['fit_quality']['coupling_scale']==pytest.approx(1.04,abs=1e-6)
    assert result['fit_baseline']==saved_baseline
