"""Fixed peak-specific equations and explicitly selected calibration lifecycle.

TSP and DSS at zero ppm use the same unresolved measured area. The chosen
chemical label is retained as provenance, not inferred from that resonance.
This catalog never invents a rule for an unselected peak or substitutes an
equation when a requested calibration is unavailable.
"""
from __future__ import annotations

from copy import deepcopy
import math

from .data import fingerprint
from .quantification import validate_rule

CATALOG_VERSION = 1
REFERENCE_LABELS = {'tsp_h0':'TSP', 'tsp':'TSP-d₄', 'dss_0':'DSS'}
ETHANOL_PROTONS = {'ethanol_ch3':3, 'ethanol_ch2':2}
PEAK_LABELS = {'ethanol_ch3':'Ethanol CH₃', 'ethanol_ch2':'Ethanol CH₂',
               'ammonium_triplet':'Ammonium'}


def rule_kinds(signal_id):
    if signal_id in ETHANOL_PROTONS:
        return ('equation', 'calibration')
    if signal_id == 'ammonium_triplet':
        return ('calibration',)
    raise ValueError('Choose an ethanol or ammonium peak for quantification.')


def _reference(reference_signal_id):
    if reference_signal_id not in REFERENCE_LABELS:
        raise ValueError('Choose TSP-d₄, non-deuterated TSP, or DSS at 0 ppm as the reference.')
    return REFERENCE_LABELS[reference_signal_id]


def _concentration(value, required):
    if value is None or value == '':
        if required:
            raise ValueError('Enter a positive reference concentration in mM for the equation.')
        return None
    if isinstance(value, bool):
        raise ValueError('Reference concentration must be a positive finite number in mM.')
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('Reference concentration must be a positive finite number in mM.') from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError('Reference concentration must be a positive finite number in mM.')
    return number


def _context(processing_context):
    if not isinstance(processing_context, dict) or processing_context.get('area_method') not in ('integration','fit','transition_fit'):
        raise ValueError('Apply phase and baseline settings before choosing an active rule.')
    return deepcopy(processing_context)


def _config(config):
    if not isinstance(config, dict):
        raise ValueError('Each selected rule must be a configuration object.')
    signal = config.get('signal_id')
    if config.get('kind') not in rule_kinds(signal):
        raise ValueError('Ammonium requires a calibration.' if signal == 'ammonium_triplet' else 'Choose equation or calibration.')
    reference = config.get('reference_signal_id')
    _reference(reference)
    concentration = _concentration(config.get('reference_mM'), config['kind'] == 'equation')
    # A calibration uses area/reference area. It has no reference-molarity input.
    return dict(signal_id=signal, kind=config['kind'], reference_signal_id=reference,
                reference_mM=concentration if config['kind'] == 'equation' else None)


def fixed_equation_text(signal_id, reference_signal_id='tsp'):
    reference = _reference(reference_signal_id)
    if signal_id not in ETHANOL_PROTONS:
        raise ValueError('A fixed proton-count equation is available only for ethanol peaks.')
    n = ETHANOL_PROTONS[signal_id]
    peak = 'CH₃' if n == 3 else 'CH₂'
    return f'C_ethanol (mM) = (Area_{peak} / {n}) / (Area_{reference} / 9) × C_{reference} (mM)'


def fixed_equation_rule(signal_id, processing_context, reference_signal_id='tsp', reference_mM=None):
    config = _config(dict(signal_id=signal_id, kind='equation',
                          reference_signal_id=reference_signal_id, reference_mM=reference_mM))
    context = _context(processing_context)
    n = ETHANOL_PROTONS[signal_id]
    definition = dict(catalog_version=CATALOG_VERSION, signal_id=signal_id,
                      reference_signal_id=reference_signal_id, n_protons=n, reference_protons=9,
                      equation=f'(area/{n})/(tsp_area/9)*tsp_mM')
    rule = dict(schema_version=1, name=f'{PEAK_LABELS[signal_id]} / {_reference(reference_signal_id)} proton ratio',
                kind='equation', analyte='ethanol', signal_id=signal_id,
                area_method=context['area_method'], equation=definition['equation'],
                output_unit='mM', concentration_basis='final_nmr_tube', processing_context=context,
                reference_signal_id=reference_signal_id, reference_measurement_signal_id='tsp',
                reference_mM=config['reference_mM'], n_protons=n, reference_protons=9,
                catalog_version=CATALOG_VERSION, catalog_source='fixed_equation',
                catalog_definition_hash=fingerprint(definition))
    return validate_rule(rule)


def bind_calibration_rule(rule, config, processing_context):
    """Bind a newly built study calibration to an explicit reference choice.

    Existing bindings cannot be relabeled. Rebuild after changing the reference
    selection even though these zero-ppm labels currently share a measured area.
    """
    config = _config(config)
    context = _context(processing_context)
    if config['kind'] != 'calibration' or not isinstance(rule, dict) or rule.get('kind') != 'calibration':
        raise ValueError('An internally built calibration is required.')
    if rule.get('signal_id') != config['signal_id']:
        raise ValueError('Calibration peak does not match the selected peak.')
    if rule.get('processing_context') != context or rule.get('area_method') != context['area_method']:
        raise ValueError('Calibration processing settings differ; rebuild the calibration.')
    if rule.get('reference_signal_id') not in (None, config['reference_signal_id']):
        raise ValueError('Calibration reference differs; rebuild the calibration.')
    result = validate_rule(deepcopy(rule))
    result.update(reference_signal_id=config['reference_signal_id'], reference_measurement_signal_id='tsp',
                  reference_mM=None, reference_protons=9, catalog_version=CATALOG_VERSION,
                  catalog_source='study_calibration')
    return result


def reconcile_rules(configs, processing_context, previous_rules=None):
    """Return active rules and reasons for explicitly chosen pending rules.

    Extra UI configuration fields, such as a slot number, are ignored. Previous
    calibrations must have been bound by this module and match the selected
    signal, area method, complete processing context and reference identity.
    Inputs are never mutated. A missing selection or missing compatible curve
    remains missing; it never activates an alternate rule.
    """
    result = dict(rules={}, pending={})
    previous = previous_rules or {}
    seen = set()
    for raw in configs or []:
        signal = raw.get('signal_id') if isinstance(raw, dict) else None
        if not signal:
            continue  # An empty UI slot does not select a peak.
        if signal in seen:
            result['rules'].pop(signal, None)
            result['pending'][signal] = 'Select only one rule for each peak.'
            continue
        seen.add(signal)
        try:
            config = _config(raw)
            context = _context(processing_context)
            if config['kind'] == 'equation':
                rule = fixed_equation_rule(signal, context, config['reference_signal_id'], config['reference_mM'])
            else:
                saved = previous.get(signal)
                if not saved or saved.get('catalog_source') != 'study_calibration':
                    raise ValueError('Build a calibration for this peak and reference.')
                rule = bind_calibration_rule(saved, config, context)
            result['rules'][signal] = rule
        except (TypeError, ValueError) as error:
            result['pending'][signal] = str(error)
    return result
