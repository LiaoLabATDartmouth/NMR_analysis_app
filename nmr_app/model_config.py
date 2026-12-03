"""Validated, versioned peak-model configuration for the nominal 700 MHz setup.

Published spin parameters and application search bounds are identified separately
in the JSON file. Loading a model does not validate any sample's chemical identity
or make its fitted area quantitative.
"""
from copy import deepcopy
import json
import math
from pathlib import Path


MODEL_CONFIG_PATH = Path(__file__).resolve().parent / 'models' / 'target_models_700MHz.json'


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number.')
    if positive and value <= 0:
        raise ValueError(f'{name} must be positive.')
    return float(value)


def _bounds(value, name, *, positive=False, allow_equal=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must contain two numbers.')
    low, high = (_number(v, name, positive=positive) for v in value)
    if low > high or (low == high and not allow_equal):
        raise ValueError(f'{name} must be increasing.')
    return low, high


def validate_model_config(config):
    """Validate units, dimensions and required relationships; return an isolated copy."""
    if not isinstance(config, dict) or config.get('schema_version') != 1:
        raise ValueError('The peak-model configuration requires schema_version 1.')
    _number(config.get('nominal_frequency_mhz'), 'nominal_frequency_mhz', positive=True)
    sources = config.get('sources')
    if not isinstance(sources, dict) or not sources:
        raise ValueError('At least one model source is required.')
    for source_id, source in sources.items():
        if not isinstance(source, dict) or not str(source.get('url', '')).startswith('https://'):
            raise ValueError(f'{source_id} requires an HTTPS source URL.')
        for name in ('published_frequency_mhz', 'temperature_K', 'pH'):
            if name in source:
                _number(source[name], f'{source_id}.{name}', positive=name != 'pH')

    signals = config.get('signals')
    if not isinstance(signals, dict) or not signals:
        raise ValueError('A nonempty signals mapping is required.')
    for signal_id, spec in signals.items():
        if not isinstance(spec, dict):
            raise ValueError(f'{signal_id} must contain a model definition.')
        low, high = _bounds(spec.get('region'), f'{signal_id}.region')
        _number(spec.get('protons'), f'{signal_id}.protons', positive=True)
        if not isinstance(spec.get('transition_fit_supported'), bool):
            raise ValueError(f'{signal_id}.transition_fit_supported must be boolean.')
        kind = spec.get('model_kind')
        if kind in ('spin_system_template', 'unconfigured'):
            center = _number(spec.get('center_ppm'), f'{signal_id}.center_ppm')
            if not low < center < high:
                raise ValueError(f'{signal_id} center must lie inside its search region.')
            if kind == 'spin_system_template':
                _number(spec.get('phase_spacing_hz'), f'{signal_id}.phase_spacing_hz', positive=True)
                _number(spec.get('resolution_spacing_hz'), f'{signal_id}.resolution_spacing_hz', positive=True)
            else:
                if spec.get('peak_fit_supported') is not False or spec['transition_fit_supported']:
                    raise ValueError(f'{signal_id} unconfigured model must disable both peak fitting capabilities.')
                if any(key in spec for key in ('weights', 'j', 'j_bounds', 'template_offsets_hz')):
                    raise ValueError(f'{signal_id} unconfigured model cannot contain an active line pattern.')
                if not str(spec.get('peak_fit_reason', '')).strip():
                    raise ValueError(f'{signal_id} unconfigured model requires its missing-configuration reason.')
        else:
            weights = spec.get('weights')
            if not isinstance(weights, (list, tuple)) or not weights:
                raise ValueError(f'{signal_id} requires nonempty line weights.')
            for weight in weights:
                _number(weight, f'{signal_id}.weights', positive=True)
            j = _number(spec.get('j'), f'{signal_id}.j')
            j_low, j_high = _bounds(spec.get('j_bounds'), f'{signal_id}.j_bounds', allow_equal=True)
            if j_low < 0 or not j_low <= j <= j_high:
                raise ValueError(f'{signal_id} J must lie within nonnegative coupling bounds.')
        if 'width_bounds_hz' in spec:
            _bounds(spec['width_bounds_hz'], f'{signal_id}.width_bounds_hz', positive=True)
        if 'max_center_shift_ppm' in spec:
            _number(spec['max_center_shift_ppm'], f'{signal_id}.max_center_shift_ppm', positive=True)
        if 'transition_window' in spec:
            window = spec['transition_window']
            center = _number(window.get('center_ppm'), f'{signal_id}.transition_window.center_ppm')
            half = _number(window.get('half_width_ppm'), f'{signal_id}.transition_window.half_width_ppm', positive=True)
            if center-half < low or center+half > high:
                raise ValueError(f'{signal_id} transition window must lie inside its search region.')

    aliases = config.get('aliases')
    if not isinstance(aliases, dict):
        raise ValueError('aliases must be a mapping.')
    for alias, canonical in aliases.items():
        if alias in signals or canonical not in signals:
            raise ValueError(f'Alias {alias} must name an existing canonical signal without replacing one.')

    standards = config.get('reference_standards')
    if not isinstance(standards, dict) or not standards:
        raise ValueError('reference_standards requires distinct reference formulations.')
    for standard_id, standard in standards.items():
        if not isinstance(standard, dict):
            raise ValueError(f'{standard_id} requires a reference formulation.')
        reference = standard.get('reference_signal_id')
        canonical = aliases.get(reference, reference)
        if canonical not in signals or standard.get('identity_source_id') not in sources:
            raise ValueError(f'{standard_id} requires a registered reference signal and identity source.')
        if _number(standard.get('reference_protons'), f'{standard_id}.reference_protons', positive=True) != signals[canonical]['protons']:
            raise ValueError(f'{standard_id} reference proton count disagrees with its signal.')
        diagnostic = standard.get('diagnostic_signal_ids')
        if not isinstance(diagnostic, list) or len(set(diagnostic)) != len(diagnostic) or any(key not in signals for key in diagnostic):
            raise ValueError(f'{standard_id} diagnostic signals must be distinct registered signals.')

    spin = config.get('dss_spin_system')
    if not isinstance(spin, dict) or spin.get('source') not in sources:
        raise ValueError('dss_spin_system requires a registered source.')
    shifts, matrix = spin.get('shifts_ppm'), spin.get('couplings_hz')
    if not isinstance(shifts, (list, tuple)) or len(shifts) != 6:
        raise ValueError('The DSS sidechain model requires six spin shifts.')
    for value in shifts:
        _number(value, 'dss_spin_system.shifts_ppm')
    if not isinstance(matrix, (list, tuple)) or len(matrix) != len(shifts):
        raise ValueError('DSS coupling matrix dimensions must match its shifts.')
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != len(shifts):
            raise ValueError('DSS coupling matrix dimensions must match its shifts.')
        for value in row:
            _number(value, 'dss_spin_system.couplings_hz')
    for i in range(len(shifts)):
        if abs(matrix[i][i]) > 1e-12:
            raise ValueError('DSS coupling matrix diagonal must be zero.')
        for j in range(i):
            if not math.isclose(matrix[i][j], matrix[j][i], rel_tol=0, abs_tol=1e-12):
                raise ValueError('DSS coupling matrix must be symmetric.')
    groups = spin.get('groups')
    if not isinstance(groups, dict) or len(groups) != 3:
        raise ValueError('DSS requires three sidechain signal groups.')
    for signal_id, center in groups.items():
        _number(center, f'dss_spin_system.groups.{signal_id}')
        if signal_id not in signals or signals[signal_id].get('model_kind') != 'spin_system_template':
            raise ValueError(f'DSS group {signal_id} requires a registered spin-system template.')
        if not math.isclose(center, signals[signal_id]['center_ppm'], abs_tol=1e-12, rel_tol=0):
            raise ValueError(f'DSS group {signal_id} center disagrees with the signal definition.')
    constraints = config.get('fit_constraints', {})
    for name in ('default_width_bounds_hz', 'template_scale_bounds'):
        if name in constraints:
            _bounds(constraints[name], f'fit_constraints.{name}', positive=True)
    if 'phase_increment_bounds_deg' in constraints:
        _bounds(constraints['phase_increment_bounds_deg'], 'fit_constraints.phase_increment_bounds_deg')
    if 'max_center_shift_ppm' in constraints:
        _number(constraints['max_center_shift_ppm'], 'fit_constraints.max_center_shift_ppm', positive=True)
    return deepcopy(config)


def load_model_config(path=None):
    """Read the checked-in model config or an explicitly supplied config path."""
    with Path(path or MODEL_CONFIG_PATH).open(encoding='utf-8') as handle:
        return validate_model_config(json.load(handle))


MODEL_CONFIG = load_model_config()
