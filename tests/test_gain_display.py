"""Receiver gain normalization changes display units, never analytical inputs."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from nmr_app.data import Spectrum
from nmr_app.figures import spectrum_comparison, region_comparison


def sample_data():
    x=np.linspace(-.04,.04,100)
    originals={sid:Spectrum(sid,x,scale*np.exp(-(x/.006)**2)*(1+.2j),700,'synthetic',sid)
               for sid,scale in [('a',100),('b',1000)]}
    prepared={sid:dict(phased=replace(sp,signal=sp.signal*np.exp(-.1j),
                                     processing={'review_phase':{'optimizer':None}}),
                       quality=dict(reference_phase_error_deg=2.,negative_area_percent=3.,window_count=1),
                       settings={'method':'manual'}) for sid,sp in originals.items()}
    items={sid:[dict(signal_id='tsp',window=[-.04,.04],detected=True,stage='area',area=24.,
                    part=dict(x=x.tolist(),observed=sp.real.tolist(),baseline=np.full(x.size,.5).tolist()))]
           for sid,sp in originals.items()}
    return originals,prepared,items,{'a':'#147d92','b':'#ce5b38'}


def test_all_full_spectrum_layers_share_gain_and_inputs_remain_unchanged():
    originals,prepared,items,colors=sample_data()
    stored={sid:sp.signal.copy() for sid,sp in originals.items()}
    saved_items=deepcopy(items);saved_quality=deepcopy({s:p['quality'] for s,p in prepared.items()})
    gains={'a':2.,'b':20.};gain_copy=gains.copy()
    args=(originals,prepared,items,colors,['loaded','phase','corrected','baseline'],[-.04,.04],'same')
    preview=dict(phase0=30,phase1=4,pivot=0)
    raw=spectrum_comparison(*args,manual_preview=preview)
    normalized=spectrum_comparison(*args,manual_preview=preview,receiver_gains=gains)
    assert len(raw.data)==len(normalized.data)==10
    for before,after in zip(raw.data,normalized.data):
        sid=before.legendgroup
        assert after.name==before.name and np.array_equal(after.x,before.x)
        assert np.allclose(after.y,np.asarray(before.y)/gains[sid])
    assert normalized.layout.yaxis.title.text=='Intensity / receiver gain (a.u.)'
    assert normalized.layout.meta['receiver_gains']==gains
    assert list(raw.layout.annotations)==list(normalized.layout.annotations)
    assert items==saved_items and gains==gain_copy
    assert all(np.array_equal(sp.signal,stored[sid]) for sid,sp in originals.items())
    assert {s:p['quality'] for s,p in prepared.items()}==saved_quality


@pytest.mark.parametrize('measured',[False,True])
def test_target_window_and_baseline_follow_gain_without_rescaling_stored_area(measured):
    _,_,items,colors=sample_data()
    selected={sid:deepcopy(rows[0]) for sid,rows in items.items()}
    if not measured:
        for row in selected.values(): row.update(stage='search',area=None,detected=False,processing_status='No peak detected')
    saved=deepcopy(selected);gains={'a':2.,'b':20.}
    raw=region_comparison('tsp',selected,colors,['corrected','baseline'])
    normalized=region_comparison('tsp',selected,colors,['corrected','baseline'],receiver_gains=gains)
    assert len(raw.data)==len(normalized.data)==(6 if measured else 2)
    for before,after in zip(raw.data,normalized.data):
        sid=before.name.split(' · ')[0]
        assert np.array_equal(after.x,before.x)
        assert np.allclose(after.y,np.asarray(before.y)/gains[sid])
    if measured:
        assert [a.text for a in normalized.layout.annotations]==['a · Area: 12 · Area Ratio: NaN','b · Area: 1.2 · Area Ratio: NaN']
        assert all(row['area']==24 for row in selected.values())
    else:
        assert [a.text for a in normalized.layout.annotations]==['a · Area: NaN · Area Ratio: NaN · No peak detected','b · Area: NaN · Area Ratio: NaN · No peak detected']
    assert selected==saved


@pytest.mark.parametrize('gain',[None,0,-1,float('nan'),float('inf'),'invalid'])
def test_missing_or_invalid_gain_cannot_mix_normalized_and_unnormalized_samples(gain):
    originals,prepared,items,colors=sample_data()
    gains={'a':2.} if gain is None else {'a':2.,'b':gain}
    with pytest.raises(ValueError,match='Receiver gain is missing or invalid for b'):
        spectrum_comparison(originals,prepared,items,colors,['loaded'],[-.04,.04],'same',receiver_gains=gains)
    with pytest.raises(ValueError,match='Receiver gain is missing or invalid for b'):
        region_comparison('tsp',{sid:rows[0] for sid,rows in items.items()},colors,['corrected'],receiver_gains=gains)
