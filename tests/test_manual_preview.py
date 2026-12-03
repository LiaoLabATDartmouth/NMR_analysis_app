"""A manual preview is display-only and never compounds an applied rotation."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
from nmr_app.data import Spectrum
from nmr_app.figures import spectrum_comparison, quality_table


def test_manual_preview_rotates_original_and_preserves_applied_data_and_diagnostics():
    x=np.linspace(-.2,4.2,600)
    original=Spectrum('sample',x,np.exp(-((x-1.17)/.03)**2)*(1+.6j),700,'synthetic','original')
    applied=replace(original,signal=original.signal*np.exp(-1j*np.deg2rad(12)),
                    processing={'review_phase':{'optimizer':None}})
    quality=dict(reference_phase_error_deg=7.5,negative_area_percent=4.2,window_count=2)
    prepared={'sample':{'phased':applied,'quality':quality,'settings':{'method':'reference'}}}
    original_values=original.signal.copy();applied_values=applied.signal.copy();saved_quality=deepcopy(quality)
    settings=dict(phase0=35.,phase1=6.,pivot=1.17)
    fig=spectrum_comparison({'sample':original},prepared,{}, {'sample':'#147d92'},
                            ['loaded','phase'],[-.2,4.2],'keep-user-zoom',manual_preview=settings)
    traces={trace.name:trace for trace in fig.data}
    preview=traces['sample · manual preview']
    expected=(original.signal*np.exp(-1j*np.deg2rad(35+6*(x-1.17)))).real
    assert np.allclose(preview.y,expected)
    assert preview.line.dash=='dash' and preview.line.color=='#147d92'
    assert traces['sample · loaded'].opacity<.4 and traces['sample · phase'].opacity<.4
    assert np.array_equal(traces['sample · phase'].y,applied.real)
    assert np.array_equal(original.signal,original_values) and np.array_equal(applied.signal,applied_values)
    assert quality==saved_quality and settings==dict(phase0=35.,phase1=6.,pivot=1.17)
    texts=[annotation.text for annotation in fig.layout.annotations]
    assert 'Manual preview — not applied' in texts and 'Pivot 1.17 ppm' in texts
    assert any('Applied: Reference anchors' in text and '7.50°' in text for text in texts)
    assert sum('phase error' in text for text in texts)==1
    assert any(shape.type=='line' and shape.x0==shape.x1==1.17 for shape in fig.layout.shapes)
    assert fig.layout.uirevision=='keep-user-zoom'


def test_preview_needs_no_applied_correction_and_removing_it_restores_original_figure():
    x=np.linspace(-.2,4,500);colors={'a':'#147d92','b':'#ce5b38'}
    originals={sid:Spectrum(sid,x,np.exp(-((x-1.2)/.03)**2)*(1+1j)*(index+1),700,'synthetic',sid)
               for index,sid in enumerate(colors)}
    args=(originals,{}, {},colors,['loaded'],[-.2,4],'same-view')
    baseline=spectrum_comparison(*args)
    trial=spectrum_comparison(*args,manual_preview=dict(phase0=45,phase1=0,pivot=1.2))
    previews=[trace for trace in trial.data if trace.name.endswith(' · manual preview')]
    assert len(previews)==2
    assert [trace.line.color for trace in previews]==list(colors.values())
    assert all(np.allclose(trace.y,originals[sid].real*np.sqrt(2)) for sid,trace in zip(colors,previews))
    assert not any('phase error' in a.text or 'negative area' in a.text for a in trial.layout.annotations)
    assert baseline.to_json()==spectrum_comparison(*args,manual_preview=None).to_json()
    assert trial.layout.uirevision==baseline.layout.uirevision


def test_manual_history_labels_distinguish_pivots_and_support_older_zero_pivot_rows():
    quality=dict(reference_phase_error_deg=5.,negative_area_percent=2.,windows=[])
    settings=[dict(method='manual',phase0=30.,phase1=4.),dict(method='manual',phase0=30.,phase1=4.,pivot=1.17)]
    history=dict(load_id='one',entries=[dict(sample_id='a',settings=s,quality=quality) for s in settings])
    loaded=dict(load_id='one',sample_ids=['a'],colors={'a':'#147d92'})
    table=quality_table(history,loaded).children[2].children
    rows=table.children[1].children
    labels=[rows[0].children[1].children,rows[1].children[0].children]
    assert labels==['Manual (30°, 4°/ppm; pivot 0 ppm)','Manual (30°, 4°/ppm; pivot 1.17 ppm)']
