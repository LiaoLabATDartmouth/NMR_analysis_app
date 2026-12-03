"""Baseline overlays must include the signal in the baseline's own coordinates."""
from copy import deepcopy
import numpy as np
import pytest

from nmr_app.figures import region_comparison


def tilted_baseline_item(complex_model=False):
    x = np.linspace(.55, .71, 401)
    background = 24000 * (x-.55)/.16 - 5000
    peak = 35000*np.exp(-.5*((x-.626)/.002)**2)
    observed = peak + background
    part = dict(x=x.tolist(), observed=observed.tolist(), baseline=background.tolist())
    if complex_model:
        # The display helper removes the fitted common phase. Its baseline must
        # undergo the same rotation as the measured complex data.
        phase = np.deg2rad(37)
        complex_background = background + 1j*(1200-5000*(x-.63))
        complex_data = (peak+complex_background)*np.exp(1j*phase)
        stored_background = complex_background*np.exp(1j*phase)
        part['transition_fit'] = dict(
            x=x.tolist(), phase_deg=37., accepted=True,
            real_observed=complex_data.real.tolist(), imag_observed=complex_data.imag.tolist(),
            real_baseline=stored_background.real.tolist(), imag_baseline=stored_background.imag.tolist())
    area = float(np.trapezoid(peak, x))
    item = dict(signal_id='dss_063', stage='area', detected=True, area=area,
                window=[.55,.71], part=part)
    return item, x, observed, background, peak


@pytest.mark.parametrize('complex_model', [False, True])
@pytest.mark.parametrize('gain', [None, 15.2, 160.87])
def test_tilted_baseline_is_paired_with_its_before_subtraction_signal(complex_model, gain):
    item, x, observed, background, peak = tilted_baseline_item(complex_model)
    original = deepcopy(item)
    gains = None if gain is None else {'sample':gain}
    scale = 1 if gain is None else gain
    fig = region_comparison('dss_063', {'sample':item}, {'sample':'#147d92'},
                            ['corrected','baseline'], receiver_gains=gains)
    traces = {trace.name:trace for trace in fig.data}
    assert set(traces) == {'sample', 'sample · before baseline subtraction', 'sample · local baseline fit'}
    before = traces['sample · before baseline subtraction']
    corrected = traces['sample']
    baseline = traces['sample · local baseline fit']
    assert np.allclose(before.y, observed/scale)
    assert np.allclose(corrected.y, peak/scale, atol=1e-10)
    assert np.allclose(baseline.y, background/scale)
    assert np.allclose(before.y, np.asarray(corrected.y)+np.asarray(baseline.y))
    assert np.array_equal(corrected.x, x)
    assert before.opacity < (corrected.opacity or 1)
    assert baseline.line.dash == '3px,2px'
    assert item == original  # Display never changes stored areas or baseline.


@pytest.mark.parametrize('overlays, expected_names, show_corrected', [
    (['baseline'], {'sample', 'sample · local baseline fit'}, False),
    (['phase','baseline'], {'sample', 'sample · local baseline fit'}, False),
    (['corrected'], {'sample'}, True),
    ([], {'sample'}, False),
])
def test_overlay_toggles_use_the_corresponding_signal_without_extra_context(overlays, expected_names, show_corrected):
    item, _, observed, background, peak = tilted_baseline_item()
    fig = region_comparison('dss_063', {'sample':item}, {'sample':'#147d92'}, overlays)
    traces = {trace.name:trace for trace in fig.data}
    assert set(traces) == expected_names
    assert np.allclose(traces['sample'].y, peak if show_corrected else observed)
    if 'baseline' in overlays:
        assert np.allclose(traces['sample · local baseline fit'].y, background)


@pytest.mark.parametrize('changes', [
    dict(stage='search', area=None),
    dict(detected=False, area=None),
    dict(failure_kind='baseline', area=None),
])
def test_unmeasured_or_missing_signal_does_not_display_a_fitted_baseline(changes):
    item, _, observed, _, _ = tilted_baseline_item()
    item.update(changes)
    original = deepcopy(item)
    fig = region_comparison('dss_063', {'sample':item}, {'sample':'#147d92'}, ['corrected','baseline'])
    assert len(fig.data) == 1
    assert fig.data[0].name == 'sample'
    assert np.allclose(fig.data[0].y, observed)
    assert item == original
