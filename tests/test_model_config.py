"""Reject incompatible or internally contradictory scientific model settings."""
from copy import deepcopy
import json

import pytest

from nmr_app.model_config import MODEL_CONFIG, load_model_config, validate_model_config
from nmr_app.spin_system import DSS_MODEL_REVISION


def test_published_dss_parameters_and_numeric_revision_are_unchanged():
    config = load_model_config()
    assert config['nominal_frequency_mhz'] == 700
    assert config['sources']['dss_gissmo']['published_frequency_mhz'] == 499.84
    assert config['dss_spin_system']['shifts_ppm'] == [.626,.626,1.757,1.757,2.907,2.907]
    assert config['aliases'] == {'dss_0':'tsp','tsp_h0':'tsp'}
    assert DSS_MODEL_REVISION == 'b007a326c601712b1331f5e57d8282207d12a4143c5ae2888b366abb79414141'


def test_explicit_path_loads_and_returned_models_are_isolated(tmp_path):
    candidate = deepcopy(MODEL_CONFIG)
    candidate['nominal_frequency_mhz'] = 600
    path = tmp_path / 'models.json'
    path.write_text(json.dumps(candidate))
    result = load_model_config(path)
    assert result['nominal_frequency_mhz'] == 600
    result['signals']['tsp']['region'][0] = -1
    assert MODEL_CONFIG['signals']['tsp']['region'][0] == -.04
    validated = validate_model_config(candidate)
    validated['signals']['tsp']['protons'] = 1
    assert candidate['signals']['tsp']['protons'] == 9


@pytest.mark.parametrize('mutation, message', [
    (lambda c: c.update(schema_version=2), 'schema_version'),
    (lambda c: c.update(nominal_frequency_mhz=float('nan')), 'finite'),
    (lambda c: c.update(nominal_frequency_mhz=0), 'positive'),
    (lambda c: c['dss_spin_system']['couplings_hz'][0].__setitem__(1, 1), 'symmetric'),
    (lambda c: c['dss_spin_system']['couplings_hz'][0].__setitem__(0, 1), 'diagonal'),
    (lambda c: c['dss_spin_system']['couplings_hz'].pop(), 'dimensions'),
    (lambda c: c['dss_spin_system']['couplings_hz'][0].__setitem__(1, float('inf')), 'finite'),
    (lambda c: c['dss_spin_system']['groups'].__setitem__('dss_063', .7), 'disagrees'),
    (lambda c: c['aliases'].__setitem__('dss_0', 'unknown'), 'Alias'),
    (lambda c: c['signals']['ammonium_triplet'].update(j=100), 'coupling bounds'),
    (lambda c: c['signals']['ethanol_ch3'].update(weights=[1,-2,1]), 'positive'),
    (lambda c: c['signals']['ethanol_ch2'].update(region=[4,3]), 'increasing'),
    (lambda c: c['signals']['dss_063'].update(center_ppm=2), 'inside'),
    (lambda c: c['fit_constraints'].update(template_scale_bounds=[1.2,.8]), 'increasing'),
])
def test_invalid_config_is_rejected(mutation, message):
    candidate = deepcopy(MODEL_CONFIG)
    mutation(candidate)
    with pytest.raises(ValueError, match=message):
        validate_model_config(candidate)
