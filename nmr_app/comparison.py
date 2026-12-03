"""Display helpers for multi-sample comparison; never alter quantitative data."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter
from .data import robust_noise
from .targets import PEAKS

GROUPS={
    'TSP (non-deuterated)':['tsp_h0','tsp_ch2_si','tsp_ch2_coo'],
    'TSP-d4':['tsp'],
    'DSS':['dss_0','dss_063','dss_176','dss_291'],
    'Ethanol':['ethanol_ch3','ethanol_ch2'],
    'Ammonium':['ammonium_triplet'],
}
PEAK_ORDER=[k for keys in GROUPS.values() for k in keys]
PALETTE=['#147d92','#ce5b38','#7456ae','#2c9166','#bb4f86','#8b7920','#4278bd','#ad6137','#57668a','#269e9b']


def peak_group_id(group):
    return {'TSP-d4':'peaks-tsp', 'TSP (non-deuterated)':'peaks-tsp-h'}.get(group,'peaks-'+group.lower())


def ordered_peaks(selected): return [k for k in PEAK_ORDER if k in (selected or [])]


def sample_colors(ids):
    return {sid:PALETTE[i] if i<len(PALETTE) else f'hsl({(i*137.508)%360:.2f},60%,42%)'
            for i,sid in enumerate(ids)}


def useful_range(spectrum):
    """Fit the initial view to detectable signal, clipped to actual nonzero data.

    Use complex magnitude so pre-phase cancellation cannot erase a peak. A
    temporary median background is used for viewing only; all spectral points
    remain available when the user pans or resets to acquired data.
    """
    x=np.asarray(spectrum.ppm);z=np.asarray(spectrum.signal)
    valid=np.isfinite(x)&np.isfinite(z)&(abs(z)>0)
    if not valid.any(): return None
    xx=x[valid];yy=abs(z[valid]);order=np.argsort(xx);xx=xx[order];yy=yy[order]
    if len(xx)<9: return [float(xx[0]),float(xx[-1])]
    dx=max(float(np.median(np.diff(xx))),1e-8)
    width=min(len(xx)//2*2-1,max(9,int(.2/dx)//2*2+1))
    residual=yy-median_filter(yy,size=width,mode='nearest')
    smooth=savgol_filter(residual,5,2)
    noise=max(robust_noise(z.real[valid]),robust_noise(z.imag[valid]),1e-20)
    peaks,_=find_peaks(smooth,prominence=8*noise,height=8*noise,width=1)
    if len(peaks):
        low,high=float(xx[peaks].min()),float(xx[peaks].max())
        pad=max(.10,.03*(high-low))
        return [max(float(xx[0]),low-pad),min(float(xx[-1]),high+pad)]
    return [float(xx[0]),float(xx[-1])]


def combined_range(spectra):
    spectra=list(spectra)
    bounds=[r for s in spectra if (r:=useful_range(s)) is not None]
    if not bounds: return None
    # Round outward for readable input fields, remaining inside acquired data.
    acquired=[]
    for sp in spectra:
        valid=np.isfinite(sp.ppm)&np.isfinite(sp.signal)&(abs(sp.signal)>0)
        if valid.any(): acquired.append((float(sp.ppm[valid].min()),float(sp.ppm[valid].max())))
    low=max(min(r[0] for r in acquired),np.floor(min(r[0] for r in bounds)*100)/100)
    high=min(max(r[1] for r in acquired),np.ceil(max(r[1] for r in bounds)*100)/100)
    return [float(low),float(high)]


def display_intensity_range(traces,view,full=False):
    """Linear display limits; exclude a dominant water band from scaling only.

    Keep every trace point unchanged. A water-only view or a spectrum without
    resolved signal outside 4.4–5.1 ppm uses the complete intensity range.
    """
    low,high=sorted(view);values=[];outside=[];resolved=False
    for x,y in traces:
        x=np.asarray(x);y=np.asarray(y)
        valid=(x>=low)&(x<=high)&np.isfinite(x)&np.isfinite(y)
        part=y[valid]
        if len(part): values.extend([float(part.min()),float(part.max())])
        part=y[valid&((x<4.4)|(x>5.1))]
        if len(part): outside.extend([float(part.min()),float(part.max())])
        if len(part)>8 and np.ptp(part)>16*robust_noise(part): resolved=True
    if not values: return None,False
    clipped=bool(not full and resolved and outside and
                 max(values)-min(values)>20*max(max(outside)-min(outside),1e-12))
    limits=outside if clipped else values
    pad=max((max(limits)-min(limits))*.06,1e-12)
    return [min(limits)-pad,max(limits)+pad],clipped


def item_status(item):
    if item.get('failure_kind')=='unsupported_peak_model': return 'Model config unavailable'
    if item.get('failure_kind')=='baseline_unavailable': return 'No peak detected'
    if item.get('failure_kind')=='unsupported_method': return 'Unsupported area method'
    if item.get('failure_kind')=='baseline': return 'Bad baseline fit'
    if not item.get('detected',True): return 'Below detection threshold'
    if item.get('stage')!='area': return ''
    if item.get('area') is not None: return ''
    measurement=item.get('measurement') or {}
    if 'adc_overflow_recorded' in measurement.get('flags',[]): return 'Acquisition overflow'
    if any(part.get('baseline_fit',{}).get('accepted') is False for part in
           (item.get('part',{}),measurement.get('tsp',{}))): return 'Joint fit rejected'
    if item.get('part',{}).get('baseline_fixed'): return 'Area fit rejected'
    return 'Bad peak/baseline fit'


def fit_rejection_summary(item):
    """Explain retained numerical checks without changing their acceptance."""
    def finite(value):
        if isinstance(value, (bool, np.bool_)): return None
        try: number=float(value)
        except (TypeError, ValueError, OverflowError): return None
        return number if np.isfinite(number) else None

    def failed_check(label,value,limit,*,scale=1.,unit='',decimals=2,minimum=False):
        value,limit=finite(value),finite(limit)
        limit_text=f'{scale*limit:g}{unit}' if limit is not None else None
        direction='minimum' if minimum else 'limit'
        if value is None:
            message=f'{label} check failed (metric unavailable)'
            return message+(f'; {limit_text} {direction}' if limit_text is not None else '; limit unavailable')
        actual=f'{scale*value:.{decimals}f}{unit}'
        if limit_text is None:
            return f'{label} {actual}; check failed (limit unavailable)'
        return f"{label} {actual} {'<' if minimum else '>'} {limit_text} {direction}"

    measurement=item.get('measurement') or {}
    parts=[('',item.get('part',{})),('reference ',measurement.get('tsp',{}))]
    messages=[]
    labels={
            'multiplet_unresolved':'multiplet unresolved',
            'rank_deficient':'parameters not identifiable',
            'parameters_not_identifiable':'parameters not identifiable',
            'multiplet_not_contained_in_window':'multiplet extends outside the selected window',
            'optimizer_failed':'optimizer did not converge'}
    for prefix,part in parts:
        if not isinstance(part,dict): continue
        for key in ('baseline_fit','transition_fit','fit_quality'):
            fit=part.get(key) or {}
            if not isinstance(fit,dict): continue
            if fit.get('accepted') is not False: continue
            limits=fit.get('fit_parameters') or {}
            if not isinstance(limits,dict): limits={}

            def recorded_limit(name,reason,code_prefix='',code_suffix='',code_scale=1.):
                """Use saved limits or their explicit reason encoding, never guess."""
                value=finite(limits.get(name))
                if value is None: value=finite(fit.get(name))
                if value is None and code_prefix and reason.startswith(code_prefix):
                    encoded=reason[len(code_prefix):]
                    if code_suffix:
                        if not encoded.endswith(code_suffix): return None
                        encoded=encoded[:-len(code_suffix)]
                    value=finite(encoded.replace('p','.'))
                    if value is not None: value/=code_scale
                return value

            for reason in fit.get('reasons') or []:
                if not isinstance(reason,str): continue
                if reason.startswith('complex_residual_above_'):
                    limit=recorded_limit('max_complex_relative_residual',reason,'complex_residual_above_')
                    message=failed_check('complex residual',fit.get('complex_relative_residual'),limit,
                                         scale=100.,unit='%',decimals=1)
                elif reason.startswith('normalized_residual_above_'):
                    limit=recorded_limit('max_real_normalized_rmse',reason,'normalized_residual_above_')
                    message=failed_check('real normalized RMSE',fit.get('normalized_rmse'),limit,
                                         scale=100.,unit='%',decimals=1)
                elif reason.startswith('peak_over_residual_rms_below_'):
                    limit=recorded_limit('min_peak_over_residual_rms',reason,'peak_over_residual_rms_below_')
                    message=failed_check('peak / residual RMS',fit.get('peak_over_residual_rms'),limit,minimum=True)
                elif reason.startswith('phase_uncertainty_above_'):
                    value=finite(fit.get('phase_uncertainty_deg'));label='phase uncertainty'
                    if value is None:
                        overall=finite(fit.get('phase_se_deg_conditional'))
                        transition=finite(fit.get('phase_increment_se_deg_conditional'))
                        if overall is not None and transition is not None: value=max(overall,transition)
                        elif overall is not None: value=overall;label='overall-phase uncertainty'
                        elif transition is not None: value=transition;label='transition-phase uncertainty'
                    limit=recorded_limit('max_phase_uncertainty_deg',reason,'phase_uncertainty_above_','_deg')
                    # A lone recorded component may pass while the missing one
                    # caused rejection; do not assert that it exceeded the limit.
                    if label!='phase uncertainty' and value is not None and (limit is None or value<=limit):
                        message=f'{label} {value:.2f}°; '+failed_check('phase uncertainty',None,limit,unit='°')
                    else: message=failed_check(label,value,limit,unit='°')
                elif reason.startswith(('relative_area_uncertainty_above_','area_uncertainty_above_')):
                    code='relative_area_uncertainty_above_' if reason.startswith('relative_') else 'area_uncertainty_above_'
                    limit=recorded_limit('max_relative_area_uncertainty',reason,code,'_percent',100.)
                    message=failed_check('relative area uncertainty',fit.get('relative_area_se_conditional'),limit,
                                         scale=100.,unit='%',decimals=1)
                elif reason=='multiplet_not_sufficiently_resolved':
                    limit=recorded_limit('max_linewidth_spacing_ratio',reason)
                    message=failed_check('linewidth / line spacing',fit.get('linewidth_spacing_ratio'),limit,
                                         scale=100.,unit='%',decimals=1)
                elif reason=='parameter_at_search_boundary':
                    limit=recorded_limit('boundary_margin_fraction',reason)
                    message=(f'parameter within {100*limit:g}% of a search bound' if limit is not None else
                             'parameter at a search bound (margin unavailable)')
                else: message=labels.get(reason,reason.replace('_',' '))
                text=prefix+message
                if text not in messages: messages.append(text)
    return '; '.join(messages)
