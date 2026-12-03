"""Peak models and their supported fitting capabilities.

Area estimators are generic algorithms. Each registered peak supplies its own
line pattern and coupling bounds. Enabling a capability is separate from merely
being able to evaluate the corresponding mathematical lineshape.
"""
import hashlib
import json
import math
from numbers import Real


from .model_config import MODEL_CONFIG
from .spin_system import DSS_MODEL_REVISION

# Preserve the public tuple-valued registry while keeping JSON authoritative.
SIGNALS = {key: {name: tuple(value) if name in
    ('region', 'weights', 'j_bounds', 'width_bounds_hz', 'template_offsets_hz') else value
    for name, value in spec.items()} for key, spec in MODEL_CONFIG['signals'].items()}
FIT_CONSTRAINTS = MODEL_CONFIG['fit_constraints']
MODEL_ALIASES = MODEL_CONFIG['aliases']
ZERO_REFERENCE_IDS = ('tsp', *(key for key,value in MODEL_ALIASES.items() if value=='tsp'))
DEFAULT_FIT_PARAMETERS = {'max_complex_relative_residual': .30,
                          'max_real_normalized_rmse': .12,
                          'min_peak_over_residual_rms': 12.,
                          'max_phase_uncertainty_deg': 5.,
                          'max_relative_area_uncertainty': .10,
                          'max_linewidth_spacing_ratio': .75,
                          'boundary_margin_fraction': .005}
FIT_PARAMETER_MAXIMA = {'max_complex_relative_residual': 1.,
                        'max_real_normalized_rmse': 1.,
                        'min_peak_over_residual_rms': 1000.,
                        'max_phase_uncertainty_deg': 180.,
                        'max_relative_area_uncertainty': 1.,
                        'max_linewidth_spacing_ratio': 2.,
                        'boundary_margin_fraction': .10}


def normalize_fit_parameters(parameters=None):
    """Validate acceptance limits without changing the model or optimization."""
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError('Fit parameters must be a mapping of acceptance thresholds.')
    unknown = set(parameters or {}) - set(DEFAULT_FIT_PARAMETERS)
    if unknown:
        raise ValueError('Unknown fit parameters: ' + ', '.join(sorted(unknown)))
    result = dict(DEFAULT_FIT_PARAMETERS, **(parameters or {}))
    for key, value in result.items():
        allow_zero = key == 'boundary_margin_fraction'
        maximum = FIT_PARAMETER_MAXIMA[key]
        if (isinstance(value, bool) or not isinstance(value, Real) or
                not math.isfinite(value) or value > maximum or
                (value < 0 if allow_zero else value <= 0)):
            lower = 'at least 0' if allow_zero else 'greater than 0'
            raise ValueError(f'{key} must be a finite number {lower} and no greater than {maximum:g}.')
        result[key] = float(value)
    return result


def canonical_model_id(signal_id):
    return MODEL_ALIASES.get(signal_id, signal_id)


def supports_peak_fit(signal_id):
    """A registered physical pattern is required for every model-based area."""
    spec = SIGNALS.get(canonical_model_id(signal_id), {})
    return bool(spec and spec.get('model_kind') != 'unconfigured' and
                spec.get('peak_fit_supported', True))


def peak_fit_support_reason(signal_id):
    spec = SIGNALS.get(canonical_model_id(signal_id), {})
    return spec.get('peak_fit_reason', spec.get('transition_fit_reason',
        'No peak model is configured for this signal.'))


def supports_transition_fit(signal_id):
    """Whether the registered peak has an enabled transition-phase model."""
    return supports_peak_fit(signal_id) and bool(SIGNALS.get(canonical_model_id(signal_id), {}).get("transition_fit_supported", False))


def transition_fit_support_reason(signal_id):
    return SIGNALS.get(canonical_model_id(signal_id), {}).get(
        "transition_fit_reason", "No transition-phase peak model is configured for this signal.")


def model_definition(signal_id, frequency_mhz):
    """Resolve the same registered pattern for both real and complex fits."""
    if not math.isfinite(frequency_mhz) or frequency_mhz <= 0:
        raise ValueError('Acquisition frequency must be a finite positive MHz value.')
    spec = SIGNALS[canonical_model_id(signal_id)]
    if spec.get('model_kind') == 'spin_system_template':
        from .spin_system import dss_transitions
        template = dss_transitions(frequency_mhz, signal_id)
        return dict(spec, weights=tuple(template['weights']),
                    template_offsets_hz=tuple(template['offsets_hz']),
                    template_provenance={k:v for k,v in template.items() if k not in ('weights','offsets_hz')})
    return dict(spec)


def model_metadata(spec):
    """Provenance that follows either real or complex fitted measurements."""
    return {key: spec[key] for key in ('model_kind', 'model_source', 'source_id',
            'model_validation_status', 'model_parameter_scope', 'template_provenance') if key in spec}


def fit_registered_peak(x, signal, window, frequency_mhz, signal_id, fixed_baseline=None,
                        fit_parameters=None):
    """Run one generic engine using the explicitly selected peak model."""
    thresholds = normalize_fit_parameters(fit_parameters)
    if not supports_transition_fit(signal_id):
        raise ValueError(transition_fit_support_reason(signal_id))
    from .multiplet_phase import fit_multiplet_phase
    spec = model_definition(signal_id, frequency_mhz)
    options = dict(weights=spec['weights'], j_initial_hz=spec.get('j',7.),
                   j_bounds_hz=spec.get('j_bounds',(5.5,8.5)),
                   center_guess_ppm=spec.get('center_ppm',sum(window)/2),
                   fixed_baseline=fixed_baseline,
                   width_bounds_hz=spec.get('width_bounds_hz', FIT_CONSTRAINTS['default_width_bounds_hz']),
                   template_scale_bounds=FIT_CONSTRAINTS['template_scale_bounds'],
                   phase_increment_bounds_deg=FIT_CONSTRAINTS['phase_increment_bounds_deg'],
                   max_center_shift_ppm=spec.get('max_center_shift_ppm', FIT_CONSTRAINTS['max_center_shift_ppm']))
    options.update({key:value for key,value in thresholds.items() if key != 'max_real_normalized_rmse'})
    if 'template_offsets_hz' in spec:
        options.update(template_offsets_hz=spec['template_offsets_hz'],
                       phase_spacing_hz=spec['phase_spacing_hz'],
                       resolution_spacing_hz=spec['resolution_spacing_hz'])
    fitted = fit_multiplet_phase(x, signal, window, frequency_mhz, **options)
    fitted.update(peak_model_id=signal_id, peak_models_revision=PEAK_MODELS_REVISION,
                  fit_parameters=thresholds)
    fitted.update(model_metadata(spec))
    return fitted


# Stable across processes; changes whenever a model or its capabilities change.
PEAK_MODELS_REVISION = "peak-models-v1:" + hashlib.sha256(
    json.dumps(dict(config=MODEL_CONFIG, spin_algorithm_revision=DSS_MODEL_REVISION),
               sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
).hexdigest()
