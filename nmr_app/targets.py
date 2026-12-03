"""Peak review catalog. Sidechain windows are diagnostic, not confirmed assignments.

DSS shifts: BMRB bmse000795 (D2O, 298 K, pH 7.4),
https://bmrb.io/metabolomics/mol_summary/show_data.php?id=bmse000795
The zero-ppm labels share one unresolved reference measurement. No chemical
identity or concentration rule is inferred from a window containing signal.
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, savgol_filter
from .analysis import SIGNALS, background, suggest, measure, automatic_window
from .multiplet_phase import fit_multiplet_phase
from .quantification import area_response
from .preparation import phase_algorithm
from .fixed_baseline import (BASELINE_WORKFLOW, UnsupportedAreaMethod, UnsupportedPeakModel,
                             BaselinePeakUnavailable, baseline_part,
                             apply_area, assemble_measurement, compatible_area_methods, measured_part_area)
from .peak_models import (PEAK_MODELS_REVISION, supports_transition_fit, supports_peak_fit,
                         transition_fit_support_reason, canonical_model_id, ZERO_REFERENCE_IDS,
                         normalize_fit_parameters)

PEAKS = {
    'ethanol_ch3': dict(label='Ethanol · CH₃ · ~1.17 ppm', region=SIGNALS['ethanol_ch3']['region']),
    'ethanol_ch2': dict(label='Ethanol · CH₂ · ~3.65 ppm', region=SIGNALS['ethanol_ch2']['region']),
    'ammonium_triplet': dict(label='Ammonium · NH₄⁺ · ~7.0 ppm', region=SIGNALS['ammonium_triplet']['region']),
    'tsp': dict(label='TSP-d₄ · Si(CH₃)₃ · 0.00 ppm', region=(-.04,.04)),
    'tsp_h0': dict(label='TSP · Si(CH₃)₃ · 0.00 ppm', region=(-.04,.04)),
    'tsp_ch2_si': dict(label='TSP · CH₂–Si · ~0.77 ppm', region=SIGNALS['tsp_ch2_si']['region']),
    'tsp_ch2_coo': dict(label='TSP · CH₂–COO · ~2.15 ppm', region=SIGNALS['tsp_ch2_coo']['region']),
    'dss_0': dict(label='DSS · Si(CH₃)₃ · 0.00 ppm', region=(-.04,.04)),
    'dss_063': dict(label='DSS · CH₂–Si · ~0.63 ppm', region=(.55,.71)),
    'dss_176': dict(label='DSS · Central CH₂ · ~1.76 ppm', region=(1.65,1.86)),
    'dss_291': dict(label='DSS · CH₂–SO₃ · ~2.91 ppm', region=(2.82,3.00)),
}
MODEL_REFERENCE_ALIASES = set(ZERO_REFERENCE_IDS)-{'tsp'}
QUANTIFIABLE = ('ethanol_ch3','ethanol_ch2','ammonium_triplet')


def default_method(signal_id):
    return 'transition_fit' if signal_id.startswith('ethanol_') else 'fit'


def window_part(spectrum, window, baseline="linear", baseline_parameters=None):
    """Explicit direct integration of a review window, without a multiplet model."""
    low,high=window;mask=(spectrum.ppm>=low)&(spectrum.ppm<=high)
    x,y=spectrum.ppm[mask],spectrum.real[mask]
    if len(x)<8: raise ValueError('The window has too few spectral points.')
    base=background(x,y,baseline,baseline_parameters)
    return dict(x=x.tolist(),observed=y.tolist(),baseline=base.tolist(),
                corrected=(y-base).tolist(),window=list(window),
                area=float(trapezoid(y-base,x=x)),fit_baseline=None,
                phase_evidence={'accepted':False},flags=[])


def signal_presence(part):
    """Screen resolved positive features using noise at the same bandwidth.

    A five-point quadratic Savitzky–Golay filter is used for detection only.
    Estimate amplitude noise from the filtered window edges, centering each
    edge separately. Do not fit away slow stochastic variation in those edges.
    Point-to-point differences overestimate this noise when fine acquisition
    ripple dominates, and noise elsewhere in the spectrum is not a local limit.
    No target template, area fit, or chemical identity enters this screen.
    """
    x=np.asarray(part['x'],float);y=np.asarray(part['corrected'],float)
    result=dict(algorithm='local-filtered-presence-v1',detected=False,
                smoothing_points=5,smoothing_order=2,height_sigma=8.,prominence_sigma=6.,
                minimum_width_points=1.5,minimum_raw_width_points=1.5,noise=None,peaks=[])
    if len(x)!=len(y) or len(y)<24 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return dict(result,reason='Insufficient finite points for local signal detection')
    smooth=savgol_filter(y,5,2)
    n=max(8,len(y)//6);edges=[]
    for indices in (slice(2,n),slice(-n,-2)):
        yy=smooth[indices]
        edges.append(yy-np.median(yy))
    residual=np.concatenate(edges)
    noise=max(float(np.median(abs(residual-np.median(residual)))/.67448975),
              float(np.max(abs(np.asarray(part.get('observed',y)))))*np.finfo(float).eps*100,1e-20)
    peaks,properties=find_peaks(smooth,prominence=6*noise,height=8*noise,width=1.5)
    # Filtering must not turn a one-point impulse into a resolved resonance.
    raw_peaks,raw_properties=find_peaks(y,width=(None,None))
    supported=[]
    for i,k in enumerate(peaks):
        neighbors=np.flatnonzero(abs(raw_peaks-k)<=2)
        if not len(neighbors): continue
        dominant=neighbors[np.argmax(y[raw_peaks[neighbors]])]
        if raw_properties['widths'][dominant]>=1.5: supported.append(i)
    result.update(detected=bool(supported),noise=noise,
                  reason='Resolved signal in window' if supported else 'No feature passes the local signal criteria',
                  peaks=[dict(ppm=float(x[k]),height_snr=float(properties['peak_heights'][i]/noise),
                              prominence_snr=float(properties['prominences'][i]/noise),
                              width_points=float(properties['widths'][i])) for i,k in enumerate(peaks) if i in supported])
    return result


def window_has_signal(spectrum, part):
    """Signal presence only, not a compound assignment or quantitative fit."""
    return signal_presence(part)['detected']


def measurement_item(measurement, method, label=None):
    signal=measurement['signal_id']
    area=measured_part_area(measurement['target'],method)
    if 'adc_overflow_recorded' in measurement['flags']: area=None
    notice='' if area is not None else 'Area withheld · signal or fit needs inspection'
    return dict(signal_id=signal,label=label or PEAKS[signal]['label'],
                window=measurement['target']['window'],part=measurement['target'],
                method=method,area=area,area_label='Area',notice=notice,
                measurement=measurement)


def reference_item(spectrum, part=None, method='transition_fit'):
    if part is None:
        bounds=PEAKS['tsp']['region']
        part=window_part(spectrum,bounds)
        if not window_has_signal(spectrum,part):
            return dict(signal_id='tsp',label=PEAKS['tsp']['label'],window=part['window'],part=part,
                        method=method,area=None,area_label='Area',notice='No peak detected')
        model=fit_multiplet_phase(spectrum.ppm,spectrum.signal,bounds,spectrum.frequency_mhz,(1,),center_guess_ppm=0)
        part['transition_fit']=model
        part['transition_area']=model.get('area') if model['accepted'] else None
    area=measured_part_area(part,method,min_snr=10)
    return dict(signal_id='tsp',label=PEAKS['tsp']['label'],window=part['window'],part=part,
                method=method,area=area,area_label='Area',
                notice='' if area is not None else 'Area withheld · reference needs inspection')


def locate_peaks(preparation, selected, calibration_standard=False):
    """Stage 3: locate peaks, retaining the phase-only observed trace and no area.

    A temporary background estimate supports detection only. It never becomes
    the displayed baseline correction or a quantitative area at this stage.
    """
    sp=preparation['phased'];items=[];by_analyte={}
    for signal in dict.fromkeys(selected or []):
        if signal not in PEAKS: raise ValueError('Unknown peak selection.')
        spec=PEAKS[signal];bounds=list(spec['region']);candidate=None
        # Detection has no integration or multiplet area fit.
        def extract(window):
            mask=(sp.ppm>=window[0])&(sp.ppm<=window[1]);x=sp.ppm[mask];y=sp.real[mask]
            return dict(x=x.tolist(),observed=y.tolist(),window=list(window),
                        corrected=(y-background(x,y,'linear')).tolist())
        detection=extract(bounds);evidence=signal_presence(detection);detected=evidence['detected']
        if signal in QUANTIFIABLE and detected:
            analyte=SIGNALS[signal]['analyte']
            if analyte not in by_analyte: by_analyte[analyte]=suggest(sp,analyte)
            candidate=next((c for c in by_analyte[analyte] if c['signal_id']==signal),None)
            if candidate:
                bounds=automatic_window(candidate,default_method(signal),calibration_standard)
                detection=extract(bounds)
            else: detected=False
        y=detection['observed']
        part=dict(x=detection['x'],observed=y,corrected=y,baseline=[0.]*len(y),
                  window=bounds,fit_baseline=None,phase_evidence={'accepted':False},flags=[])
        notice='Ready for baseline correction' if detected else 'No peak detected'
        if (signal in MODEL_REFERENCE_ALIASES or signal.startswith(('dss_', 'tsp_ch2_'))) and detected:
            notice='Shared 0 ppm signal · reference identity unconfirmed' if signal in MODEL_REFERENCE_ALIASES else 'Signal in window · identity unconfirmed'
        items.append(dict(signal_id=signal,label=spec['label'],window=bounds,part=part,
                          stage='search',detected=detected,candidate=candidate,detection=evidence,
                          area=None,area_label='Area',notice=notice))
    return items


def area_settings(method='integration', baseline='linear', baseline_params=None, fit_parameters=None):
    if method not in ('transition_fit','fit','integration'): raise ValueError('Unknown peak area method.')
    if method not in compatible_area_methods(baseline):
        raise ValueError('The area method is not compatible with the selected baseline.')
    settings=dict(area_method=method,baseline=baseline,baseline_workflow=BASELINE_WORKFLOW,
                  peak_models_revision=PEAK_MODELS_REVISION,
                  fit_parameters=normalize_fit_parameters(fit_parameters))
    if baseline in ('asls','airpls'):
        from .baselines import baseline_parameters
        settings['baseline_parameters']=baseline_parameters(baseline,**(baseline_params or {}))
    return settings


def direct_measure(spectrum, signal_id, bounds, baseline, baseline_params=None):
    """Direct integration respects stage-2 phase; no hidden local rephasing."""
    from .analysis import integrate
    from .data import fingerprint
    parts={name:integrate(spectrum,sid,window,baseline,fit=False,baseline_parameters=baseline_params)
           for name,sid,window in [('target',signal_id,bounds),('tsp','tsp',(-.04,.04))]}
    flags=[]
    for name,part in parts.items():
        part['phase_evidence']={'accepted':True,'reason':'Explicit stage-2 phase retained; no local rephasing.'}
        flags.extend((name+'_' if name=='tsp' else '')+f for f in part['flags'])
    phase=spectrum.processing.get('review_phase')
    if not phase: raise ValueError('Apply stage-2 phase correction before integrating.')
    if phase['method']=='manual': flags.append('manual_phase_requires_scientific_review')
    if phase['method']=='tsp': flags.append('zero_order_phase_only')
    if any(f.endswith('negative_lobes_or_baseline') for f in flags):
        flags.append('automatic_phase_direct_integral_unresolved')
    overflow=spectrum.processing.get('adc_overflow_log')
    if overflow and overflow['overflow_events']>0: flags.append('adc_overflow_recorded')
    m=dict(sample_id=spectrum.sample_id,signal_id=signal_id,analyte=SIGNALS[signal_id]['analyte'],
           target=parts['target'],tsp=parts['tsp'],flags=flags,area_method='integration',
           phase_method='explicit_stage2',spectrum_hash=spectrum.source_hash,source=spectrum.source,
           processing=spectrum.processing,processing_warnings=spectrum.warnings)
    m['measurement_id']=fingerprint(m)
    return m


def measure_peak_windows(preparation, found, method='integration', baseline='linear', baseline_params=None, fit_parameters=None):
    """Stage 4: estimate baseline first; all area methods keep it fixed."""
    from .data import fingerprint
    from .baselines import BaselineError
    settings=area_settings(method,baseline,baseline_params,fit_parameters);sp=preparation['phased'];items=[]
    fit_parameters=settings['fit_parameters']
    baseline_cache={};zero_reference={}

    def fixed_part(signal, bounds, detected=True):
        canonical=canonical_model_id(signal)
        key=(canonical,tuple(bounds),detected)
        if key not in baseline_cache:
            try:
                if baseline=='joint_linear' and not supports_transition_fit(canonical):
                    raise UnsupportedPeakModel(transition_fit_support_reason(canonical))
                if canonical in SIGNALS and detected:
                    part=baseline_part(sp,canonical,bounds,baseline,baseline_params,fit_parameters=fit_parameters)
                else:
                    if baseline=='joint_linear':
                        raise BaselinePeakUnavailable('No peak detected; joint background estimation was not attempted.')
                    part=window_part(sp,bounds,baseline,baseline_params)
                    part.update(baseline_fixed=True,baseline_workflow=BASELINE_WORKFLOW,
                                baseline_mode=baseline,baseline_parameters=dict(baseline_params or {}))
                    part['baseline_id']=fingerprint(dict(workflow=BASELINE_WORKFLOW,
                        spectrum=sp.source_hash,phase=preparation.get('settings',{}),window=bounds,
                        baseline=baseline,parameters=baseline_params,values=part['baseline']))
                if not np.isfinite(part['baseline']).all():
                    raise BaselineError('Baseline contains nonfinite values.')
                baseline_cache[key]={'part':part}
            except Exception as error:
                baseline_cache[key]={'error':error}
        cached=baseline_cache[key]
        if 'error' in cached: raise cached['error']
        return deepcopy(cached['part'])

    def reference_result():
        # One fixed baseline and one area measurement for both TSP variants,
        # DSS0 and every
        # analyte denominator. Cache rejection/errors without changing methods.
        if not zero_reference:
            try:
                ref_source=next((i for i in found if i['signal_id'] in ZERO_REFERENCE_IDS),None)
                detected=ref_source['detected'] if ref_source else window_has_signal(
                    sp,window_part(sp,PEAKS['tsp']['region'],'linear'))
                part=fixed_part('tsp',PEAKS['tsp']['region'],detected)
                if detected:
                    part=apply_area(part,sp,'tsp',method,fit_parameters=fit_parameters)
                else:
                    part.update(area=None,fit_area=None,transition_area=None)
                zero_reference['item']=reference_item(sp,part,method)
            except Exception as error:
                zero_reference['error']=error
        if 'error' in zero_reference: raise zero_reference['error']
        return deepcopy(zero_reference['item'])

    for source in found:
        signal=source['signal_id'];item=dict(source,stage='area',method=method,baseline_ready=False)
        try:
            part=fixed_part(signal,source['window'],source['detected'])
            item.update(part=part,area=None,baseline_ready=True)
        except Exception as error:
            kind=('unsupported_peak_model' if isinstance(error,UnsupportedPeakModel) else
                  'baseline_unavailable' if isinstance(error,BaselinePeakUnavailable) else 'baseline')
            item.update(area=None,failure_kind=kind,notice='Baseline withheld: '+str(error))
            if signal in MODEL_REFERENCE_ALIASES: item['notice']='Shared 0 ppm signal · reference identity unconfirmed · '+item['notice']
            items.append(item);continue
        canonical=canonical_model_id(signal)
        unsupported=(method=='transition_fit' and not supports_transition_fit(canonical)) or (method=='fit' and not supports_peak_fit(canonical))
        if unsupported:
            item.update(area=None,failure_kind='unsupported_peak_model',
                        notice=transition_fit_support_reason(canonical))
            items.append(item);continue
        if not source['detected']:
            # Baseline availability never promotes noise to an area estimate.
            item['part']['area']=None
            if signal in MODEL_REFERENCE_ALIASES: item['notice']='Shared 0 ppm signal · reference identity unconfirmed · '+item.get('notice','')
            items.append(item);continue
        try:
            if signal in ZERO_REFERENCE_IDS:
                item.update(reference_result())
                item.update(signal_id=signal,label=PEAKS[signal]['label'])
            else:
                target=apply_area(part,sp,signal,method,fit_parameters=fit_parameters)
                item['part']=target
                try:
                    reference=reference_result()['part']
                except Exception as error:
                    # Reference failure prevents ratios/concentration, not an
                    # otherwise valid, independently fitted target area.
                    reference=dict(window=list(PEAKS['tsp']['region']),area=None,
                        fit_area=None,transition_area=None,snr=0.,
                        flags=['reference_unavailable'],reference_error=str(error))
                m=assemble_measurement(sp,signal,target,reference,method)
                m['review_area_method']=method
                m['review_processing']=dict(phase=preparation['settings'],**settings)
                if preparation['settings']['method']=='peak_minima': m['review_processing']['phase_algorithm']=phase_algorithm(preparation['settings'])
                m['measurement_id']=fingerprint({k:v for k,v in m.items() if k!='measurement_id'})
                item.update(measurement_item(m,method))
            item['stage']='area';item['detected']=source['detected'];item['baseline_ready']=True
        except Exception as error:
            unsupported=isinstance(error,UnsupportedAreaMethod)
            item.update(area=None,notice='Area withheld: '+str(error),
                        failure_kind='unsupported_peak_model' if isinstance(error,UnsupportedPeakModel) else
                                     'unsupported_method' if unsupported else 'measurement')
            if unsupported: item['processing_status']='Unsupported area method'
        if signal in MODEL_REFERENCE_ALIASES:
            item['notice']='Shared 0 ppm signal · reference identity unconfirmed'+(' · '+item['notice'] if item['notice'] else '')
        elif signal.startswith('dss_'):
            item['notice']='Candidate DSS model · identity unconfirmed'+(' · '+item.get('notice','') if item.get('notice') else '')
        elif signal.startswith('tsp_ch2_'):
            item['notice']='TSP CH₂: model config unavailable'+(' · '+item.get('notice','') if item.get('notice') else '')
        items.append(item)
    return items
