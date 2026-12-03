"""Independent local baseline estimation followed by fixed-background areas.

The review app uses this workflow. Legacy joint fits remain in analysis.py for
reproducing earlier diagnostics; they are never substituted here.
"""
from copy import deepcopy

import numpy as np
from lmfit import Model

from .analysis import SIGNALS, background, integrate, multiplet
from .baselines import BaselineError
from .data import fingerprint
from .multiplet_phase import fit_multiplet_phase
from .peak_models import (supports_transition_fit, transition_fit_support_reason,
                          supports_peak_fit, peak_fit_support_reason, normalize_fit_parameters,
                          fit_registered_peak, model_definition, model_metadata,
                          PEAK_MODELS_REVISION, FIT_CONSTRAINTS)

BASELINE_WORKFLOW = 'fixed-local-baseline-v1'


def compatible_area_methods(baseline):
    if baseline in ('asls', 'airpls'):
        return ('integration', 'fit')
    if baseline in ('none', 'constant', 'linear', 'joint_linear'):
        return ('integration', 'fit', 'transition_fit')
    raise ValueError('Unknown baseline method.')


class UnsupportedAreaMethod(ValueError):
    pass


class UnsupportedPeakModel(BaselineError):
    pass


class BaselinePeakUnavailable(BaselineError):
    pass


def baseline_part(spectrum, signal_id, window, baseline='linear', parameters=None,
                  fit_parameters=None):
    """Estimate each baseline once, independently of the chosen area method."""
    thresholds = normalize_fit_parameters(fit_parameters)
    joint_model = None
    if baseline == 'joint_linear':
        if not supports_transition_fit(signal_id):
            raise UnsupportedPeakModel(transition_fit_support_reason(signal_id))
        joint_model = fit_registered_peak(spectrum.ppm, spectrum.signal, window,
            spectrum.frequency_mhz, signal_id, fit_parameters=thresholds)
        if 'real_baseline' not in joint_model:
            raise BaselineError('Joint peak/background model could not estimate a baseline.')
    part = integrate(spectrum, signal_id, window, baseline, fit=False,
                     baseline_parameters=parameters,
                     baseline_values=None if joint_model is None else joint_model['real_baseline'])
    x = np.asarray(part['x'])
    low, high = sorted(window)
    imaginary = spectrum.signal[(spectrum.ppm >= low) & (spectrum.ppm <= high)].imag
    if not np.isfinite(part['baseline']).all():
        raise BaselineError('Baseline contains nonfinite values.')
    # Asymmetric positive-peak estimators are not established for the signed
    # dispersive imaginary trace. Do not invent an imaginary correction.
    imag_base = (np.asarray(joint_model['imag_baseline']) if joint_model is not None else
                 background(x, imaginary, baseline) if baseline in ('none', 'constant', 'linear') else None)
    part.update(baseline_fixed=True, baseline_workflow=BASELINE_WORKFLOW,
                peak_model_id=signal_id, peak_models_revision=PEAK_MODELS_REVISION,
                imaginary_observed=imaginary.tolist(),
                imaginary_baseline=None if imag_base is None else imag_base.tolist(),
                baseline_parameters=dict(parameters or {}),
                fit_parameters=thresholds,
                phase_evidence={'accepted':True, 'reason':'Explicit stage-2 phase retained.'})
    if joint_model is not None:
        # Retain the joint estimator's QC. Freezing its fitted background must
        # not turn a rejected joint model into an accepted concentration.
        part['baseline_fit'] = {key:value for key,value in joint_model.items() if key not in
            ('x','real_observed','imag_observed','real_model','imag_model','real_baseline','imag_baseline')}
    part['baseline_id'] = fingerprint(dict(workflow=BASELINE_WORKFLOW,
        peak_models_revision=PEAK_MODELS_REVISION,
        spectrum=spectrum.source_hash, phase=spectrum.processing.get('review_phase'),
        window=part['window'], method=baseline, parameters=part['baseline_parameters'],
        fit_parameters=thresholds,
        x=part['x'], real=part['baseline'], imaginary=part['imaginary_baseline']))
    return part


def _lorentzian_area(part, spectrum, signal_id, fit_parameters=None):
    """Fit only peak parameters to the fixed, phase-corrected real trace."""
    thresholds = normalize_fit_parameters(fit_parameters)
    if not supports_peak_fit(signal_id):
        raise UnsupportedPeakModel(peak_fit_support_reason(signal_id))
    if part['area'] <= 0 or part['snr'] < 3:
        return part
    x = np.asarray(part['x']); corrected = np.asarray(part['corrected'])
    scale = max(float(np.max(abs(corrected))), 1e-20)
    low, high = part['window']; spec = model_definition(signal_id,spectrum.frequency_mhz)
    frequency = spectrum.frequency_mhz
    template = 'template_offsets_hz' in spec
    initial_coupling = 1. if template else spec['j']
    coupling_bounds = FIT_CONSTRAINTS['template_scale_bounds'] if template else spec['j_bounds']

    def peak(x, area, center, j_hz, width_hz):
        if template:
            positions=center+np.asarray(spec['template_offsets_hz'])*j_hz/frequency
            gamma=width_hz/(2*frequency)
            weights=np.asarray(spec['weights']);weights=weights/weights.sum()
            return area*(gamma/(np.pi*((x[:,None]-positions)**2+gamma**2)))@weights
        return multiplet(x, area, center, j_hz, width_hz, 0, 0, frequency, spec['weights'])

    model = Model(peak)
    center_guess = spec.get('center_ppm',(low+high)/2)
    center_span = min(spec.get('max_center_shift_ppm', FIT_CONSTRAINTS['max_center_shift_ppm']), (high-low)/4)
    width_bounds = spec.get('width_bounds_hz', FIT_CONSTRAINTS['default_width_bounds_hz'])
    min_width = max(float(np.median(abs(np.diff(x))))*frequency*.4, width_bounds[0])
    if min_width >= width_bounds[1]:
        raise ValueError('Linewidth bounds do not span the sampled spectral resolution.')
    params = model.make_params(area=part['area']/scale, center=center_guess,
                               j_hz=initial_coupling,
                               width_hz=float(np.clip(2.,min_width+1e-8,width_bounds[1]-1e-8)))
    params['area'].set(min=0)
    params['center'].set(min=max(low,center_guess-center_span),
                         max=min(high,center_guess+center_span))
    params['width_hz'].set(min=min_width, max=width_bounds[1])
    if len(spec['weights']) == 1:
        params['j_hz'].set(vary=False)
    else:
        params['j_hz'].set(min=coupling_bounds[0], max=coupling_bounds[1])
    fitted = model.fit(corrected/scale, params, x=x, max_nfev=700)
    peak_values = fitted.best_fit*scale
    residual = corrected-peak_values
    normalized_rmse = float(np.sqrt(np.mean(residual**2))/max(float(np.ptp(corrected)), 1e-20))
    values = fitted.best_values
    offsets_hz = (np.asarray(spec['template_offsets_hz'])*values['j_hz'] if template else
                  (np.arange(len(spec['weights']))-(len(spec['weights'])-1)/2)*values['j_hz'])
    positions = values['center']+offsets_hz/frequency
    boundary_margins = {name:float(min(fitted.params[name].value-fitted.params[name].min,
        fitted.params[name].max-fitted.params[name].value)/(fitted.params[name].max-fitted.params[name].min))
        for name in ('center','width_hz','j_hz') if fitted.params[name].vary}
    boundary_parameters = [name for name,margin in boundary_margins.items()
                           if margin < thresholds['boundary_margin_fraction']]
    reasons = []
    if not fitted.success: reasons.append('optimizer_failed')
    residual_limit = thresholds['max_real_normalized_rmse']
    if normalized_rmse > residual_limit:
        label = '0p12' if residual_limit == .12 else format(residual_limit, '.12g').replace('.', 'p')
        reasons.append('normalized_residual_above_' + label)
    if boundary_parameters: reasons.append('parameter_at_search_boundary')
    if np.min(positions) <= low or np.max(positions) >= high:
        reasons.append('multiplet_not_contained_in_window')
    accepted = not reasons
    candidate_area = float(values['area']*scale)
    # Keep the rejected fit for inspection, without exposing its area as a
    # measurement. Optimizer convergence alone does not validate a bound fit.
    part.update(fit_area=candidate_area if accepted else None,
        fit_area_stderr=None if not accepted or fitted.params['area'].stderr is None else float(fitted.params['area'].stderr*scale),
        fit=(peak_values+np.asarray(part['baseline'])).tolist(),
        fit_baseline=list(part['baseline']), residual=residual.tolist(),
        fit_quality=dict(success=bool(fitted.success), accepted=accepted, reasons=reasons,
                         boundary_parameters=boundary_parameters,
                         boundary_margin_fractions=boundary_margins,
                         minimum_boundary_margin_fraction=min(boundary_margins.values()),
                         diagnostic_fit_area=candidate_area, normalized_rmse=normalized_rmse,
                         max_real_normalized_rmse=residual_limit, fit_parameters=thresholds,
                         center_ppm=float(values['center']), j_hz=None if template else float(values['j_hz']),
                         coupling_scale=float(values['j_hz']) if template else None,
                         width_hz=float(values['width_hz']), baseline_fixed=True,
                         algorithm='fixed-background-lorentzian-v1',
                         uncertainty_assumption='Conditional on the fixed baseline and step-2 phase.'))
    part['fit_quality'].update(model_metadata(spec))
    if not accepted:
        part['flags'].append('poor_multiplet_fit')
    if values['width_hz'] > 20:
        part['flags'].append('broad_signal')
    return part


def apply_area(part, spectrum, signal_id, method, fit_parameters=None):
    """Consume a baseline result without changing its background or phase."""
    result = deepcopy(part)
    thresholds = normalize_fit_parameters(fit_parameters if fit_parameters is not None else part.get('fit_parameters'))
    result['fit_parameters'] = thresholds
    if not result.get('baseline_fixed'):
        raise ValueError('A fixed baseline result is required before area measurement.')
    if method not in compatible_area_methods(result['baseline_mode']):
        raise UnsupportedAreaMethod('The area method is not compatible with the selected baseline.')
    if method in ('fit', 'transition_fit') and not supports_peak_fit(signal_id):
        raise UnsupportedPeakModel(peak_fit_support_reason(signal_id))
    if result.get('baseline_fit', {}).get('accepted') is False:
        result.update(fit_area=None, transition_area=None)
        return result
    if method == 'integration':
        return result
    if method == 'fit':
        return _lorentzian_area(result, spectrum, signal_id, thresholds)
    if method != 'transition_fit':
        raise ValueError('Unknown peak area method.')
    if not supports_transition_fit(signal_id):
        raise UnsupportedPeakModel(transition_fit_support_reason(signal_id))
    if result.get('imaginary_baseline') is None:
        raise UnsupportedAreaMethod('Complex area fitting needs a fixed imaginary baseline. AsLS/airPLS imaginary correction is not supported; the real baseline is retained.')
    observed = np.asarray(result['observed'])+1j*np.asarray(result['imaginary_observed'])
    fixed = np.asarray(result['baseline'])+1j*np.asarray(result['imaginary_baseline'])
    model = fit_registered_peak(np.asarray(result['x']), observed, result['window'],
        spectrum.frequency_mhz, signal_id, fixed_baseline=fixed, fit_parameters=thresholds)
    result.update(transition_fit=model, transition_area=model.get('area') if model['accepted'] else None)
    if 'real_model' in model:
        result.update(fit=model['real_model'], fit_baseline=list(result['baseline']),
            imaginary_fit=model['imag_model'],
            residual=(np.asarray(result['observed'])-model['real_model']).tolist(),
            fit_quality=dict(success=model['success'], accepted=model['accepted'],
                complex_relative_residual=model['complex_relative_residual'], baseline_fixed=True,
                max_complex_relative_residual=thresholds['max_complex_relative_residual'],
                fit_parameters=thresholds))
    return result


def measured_part_area(part, method, min_snr=5):
    """A peak's area is independent of availability of a ratio reference."""
    if part.get('baseline_fit',{}).get('accepted') is False:
        return None
    if method=='transition_fit':
        if not part.get('transition_fit',{}).get('accepted'):
            return None
        value=part.get('transition_area')
    else:
        if part.get('snr',min_snr) < min_snr:
            return None
        if method=='fit':
            quality=part.get('fit_quality') or {}
            limit=quality.get('max_real_normalized_rmse',
                quality.get('fit_parameters',{}).get('max_real_normalized_rmse',.12))
            if not quality.get('success') or quality.get('accepted') is False or quality.get('normalized_rmse',float('inf'))>limit:
                return None
            value=part.get('fit_area')
        elif method=='integration':
            if 'negative_lobes_or_baseline' in part.get('flags',[]):
                return None
            value=part.get('area')
        else:
            raise ValueError('Unknown peak area method.')
    return float(value) if value is not None and np.isfinite(value) and value>0 else None


def assemble_measurement(spectrum, signal_id, target, reference, method):
    """Bind independently measured target/reference areas to one workflow."""
    flags = []
    for name, part in (('target', target), ('tsp', reference)):
        prefix = 'tsp_' if name == 'tsp' else ''
        flags.extend(prefix+flag for flag in part['flags'])
        if method == 'transition_fit' and not part.get('transition_fit', {}).get('accepted'):
            flags.append('transition_fit_'+name+'_rejected')
    phase = spectrum.processing.get('review_phase')
    if not phase:
        raise ValueError('Apply stage-2 phase correction before measuring areas.')
    if method == 'transition_fit':
        flags.append('transition_phase_model_absolute_accuracy_unvalidated')
    else:
        if phase['method'] == 'manual': flags.append('manual_phase_requires_scientific_review')
        if phase['method'] == 'tsp': flags.append('zero_order_phase_only')
        if any(f.endswith('negative_lobes_or_baseline') for f in flags):
            flags.append('automatic_phase_direct_integral_unresolved')
    overflow = spectrum.processing.get('adc_overflow_log')
    if overflow and overflow['overflow_events'] > 0:
        flags.append('adc_overflow_recorded')
    measurement = dict(sample_id=spectrum.sample_id, signal_id=signal_id,
        analyte=SIGNALS[signal_id]['analyte'], target=deepcopy(target), tsp=deepcopy(reference),
        flags=list(dict.fromkeys(flags)), area_method=method, phase_method='explicit_stage2',
        baseline_workflow=BASELINE_WORKFLOW, spectrum_hash=spectrum.source_hash,
        peak_models_revision=PEAK_MODELS_REVISION,
        source=spectrum.source, processing=spectrum.processing, processing_warnings=spectrum.warnings)
    measurement['measurement_id'] = fingerprint(measurement)
    return measurement
