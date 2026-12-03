"""Explicit peak rules retain proton counts, reference choice and lifecycle."""
from copy import deepcopy

import pytest

from nmr_app.quantification import calibration_rule, ethanol_rule, quantify, validate_rule
from nmr_app.rule_catalog import (bind_calibration_rule, fixed_equation_rule,
                                  fixed_equation_text, reconcile_rules, rule_kinds)


def context():
    return dict(area_method='integration', baseline='linear',
                phase=dict(method='manual', phase0=0., phase1=0., pivot=0.))


def choice(signal='ethanol_ch3', kind='equation', reference='tsp', concentration=.04):
    return dict(signal_id=signal, kind=kind, reference_signal_id=reference, reference_mM=concentration)


def measurement(signal, area, reference_area=90.):
    return dict(signal_id=signal, analyte='ammonium' if signal=='ammonium_triplet' else 'ethanol',
                measurement_id='test-measurement', area_method='integration', flags=[],
                target=dict(area=area, snr=100.), tsp=dict(area=reference_area, snr=100.),
                review_processing=context())


def built_calibration(signal='ethanol_ch3', reference='tsp'):
    points=[dict(concentration_mM=c, response=10*c) for c in (.1,.2,.3)]
    rule=calibration_rule(points, signal)
    rule['processing_context']=context()
    return bind_calibration_rule(rule, choice(signal,'calibration',reference,None),context())


@pytest.mark.parametrize('reference', ['tsp','tsp_h0','dss_0'])
def test_fixed_ethanol_equations_use_literal_correct_proton_counts(reference):
    rules={signal:fixed_equation_rule(signal,context(),reference,.04)
           for signal in ('ethanol_ch3','ethanol_ch2')}
    assert rules['ethanol_ch3']['equation']=='(area/3)/(tsp_area/9)*tsp_mM'
    assert rules['ethanol_ch2']['equation']=='(area/2)/(tsp_area/9)*tsp_mM'
    results={signal:quantify(measurement(signal,30 if signal.endswith('ch3') else 20),
                            rule,.04,{'sample_type':'calibration_standard'},{})
             for signal,rule in rules.items()}
    assert results['ethanol_ch3']['tube_mM']==pytest.approx(.04)
    assert results['ethanol_ch2']['tube_mM']==pytest.approx(.04)
    for signal,rule in rules.items():
        assert rule['reference_signal_id']==reference
        assert rule['reference_measurement_signal_id']=='tsp'
        assert rule['reference_protons']==9 and rule['reference_mM']==.04
        assert rule['catalog_source']=='fixed_equation'
        assert len(rule['catalog_definition_hash'])==64
        q=results[signal]
        assert q['reference_signal_id']==reference and q['reference_mM']==.04
        assert q['reference_concentration_used']
        human=fixed_equation_text(signal,reference)
        assert (' / 3)' if signal.endswith('ch3') else ' / 2)') in human
        label={'tsp':'TSP-d₄','tsp_h0':'TSP','dss_0':'DSS'}[reference]
        assert f'Area_{label} / 9' in human


def test_same_area_requires_one_and_half_times_more_ch2_than_ch3_concentration():
    values=[]
    for signal in ('ethanol_ch3','ethanol_ch2'):
        rule=fixed_equation_rule(signal,context(),'tsp',.04)
        values.append(quantify(measurement(signal,30),rule,.04,{'sample_type':'calibration_standard'},{})['tube_mM'])
    assert values[1]/values[0]==pytest.approx(1.5)


def test_no_unselected_or_empty_slot_rules_are_generated():
    previous={'ethanol_ch3':built_calibration()}
    assert reconcile_rules([],context(),previous)==dict(rules={},pending={})
    assert reconcile_rules([{'slot':1,'signal_id':None}],context(),previous)==dict(rules={},pending={})
    selected=choice('ethanol_ch2');selected.update(slot=7,equation='area*1000')
    result=reconcile_rules([selected],context(),previous)
    assert set(result['rules'])=={'ethanol_ch2'} and not result['pending']
    assert result['rules']['ethanol_ch2']['equation']=='(area/2)/(tsp_area/9)*tsp_mM'


def test_ammonium_offers_calibration_only_and_missing_curve_never_becomes_equation():
    assert rule_kinds('ammonium_triplet')==('calibration',)
    assert rule_kinds('ethanol_ch3')==('equation','calibration')
    result=reconcile_rules([choice('ammonium_triplet','equation')],context())
    assert not result['rules'] and 'requires a calibration' in result['pending']['ammonium_triplet']
    for signal in ('ammonium_triplet','ethanol_ch3'):
        pending=reconcile_rules([choice(signal,'calibration',concentration=None)],context())
        assert not pending['rules'] and 'Build a calibration' in pending['pending'][signal]


@pytest.mark.parametrize('value', [None,'',0,-.01,float('nan'),float('inf'),True,'not a number'])
def test_equation_requires_finite_positive_reference_concentration(value):
    result=reconcile_rules([choice(concentration=value)],context())
    assert not result['rules'] and result['pending']['ethanol_ch3']


@pytest.mark.parametrize('change', ['phase','baseline','method','reference','signal'])
def test_calibration_changes_invalidate_without_substitution(change):
    prior={'ethanol_ch3':built_calibration()}
    saved=deepcopy(prior);cfg=choice(kind='calibration',concentration=None);current=context()
    if change=='phase': current['phase']['phase0']=3.
    elif change=='baseline': current['baseline']='constant'
    elif change=='method': current['area_method']='fit'
    elif change=='reference': cfg['reference_signal_id']='dss_0'
    else: cfg['signal_id']='ethanol_ch2'
    result=reconcile_rules([cfg],current,prior)
    assert not result['rules'] and cfg['signal_id'] in result['pending']
    assert prior==saved


def test_matching_calibration_survives_recalculation_without_reference_concentration():
    rule=built_calibration(reference='dss_0');prior={'ethanol_ch3':rule}
    cfg=choice(kind='calibration',reference='dss_0',concentration=None)
    result=reconcile_rules([cfg],context(),prior)
    assert not result['pending'] and result['rules']['ethanol_ch3']==rule
    assert result['rules']['ethanol_ch3'] is not rule
    assert result['rules']['ethanol_ch3']['reference_mM'] is None
    # A stale equation concentration is not an input to an area-ratio curve.
    cfg['reference_mM']=.08
    assert reconcile_rules([cfg],context(),prior)['rules']['ethanol_ch3']==rule


def test_unbound_calibration_cannot_silently_become_a_selected_rule():
    bound=built_calibration();unbound=deepcopy(bound);unbound.pop('catalog_source')
    result=reconcile_rules([choice(kind='calibration',concentration=None)],context(),{'ethanol_ch3':unbound})
    assert not result['rules'] and 'Build a calibration' in result['pending']['ethanol_ch3']


@pytest.mark.parametrize('signal', ['ethanol_ch3','ammonium_triplet'])
def test_calibration_quantifies_without_reference_molarity_and_preserves_identity(signal):
    rule=built_calibration(signal,'dss_0')
    validated=validate_rule(rule)
    for field in ('reference_signal_id','reference_measurement_signal_id','reference_mM',
                  'catalog_source','catalog_version','reference_protons'):
        assert validated[field]==rule[field]
    m=measurement(signal,20,10)
    q=quantify(m,rule,None,{'sample_type':'calibration_standard'},{})
    assert q['tube_mM']==pytest.approx(.2)
    assert q['reference_signal_id']=='dss_0'
    assert q['reference_mM'] is None and q['tsp_mM'] is None
    assert not q['reference_concentration_used']
    assert q['rule']['catalog_source']=='study_calibration'
    for optional_value in (.02,.09):
        same=quantify(m,rule,optional_value,{'sample_type':'calibration_standard'},{})
        assert same['tube_mM']==q['tube_mM'] and same['reference_mM'] is None


def test_fixed_reference_value_is_rule_specific_and_legacy_cli_rule_is_unchanged():
    rule=fixed_equation_rule('ethanol_ch3',context(),'tsp',.05)
    m=measurement('ethanol_ch3',30)
    with pytest.raises(ValueError,match='differs from the selected peak rule'):
        quantify(m,rule,.04,{'sample_type':'calibration_standard'},{})
    legacy=ethanol_rule()
    assert legacy['equation']=='(area/n_protons)/(tsp_area/tsp_protons)*tsp_mM'
    assert quantify(m,legacy,.04,{'sample_type':'calibration_standard'},{})['tube_mM']==pytest.approx(.04)


def test_duplicate_choices_are_pending_and_equations_refresh_processing_context():
    result=reconcile_rules([choice(),choice()],context())
    assert not result['rules'] and 'one rule' in result['pending']['ethanol_ch3']
    old=fixed_equation_rule('ethanol_ch3',context(),'tsp',.04)
    changed=context();changed['baseline']='constant'
    updated=reconcile_rules([choice()],changed,{'ethanol_ch3':old})['rules']['ethanol_ch3']
    assert updated['processing_context']==changed
    assert old['processing_context']==context()
    assert updated['catalog_definition_hash']==old['catalog_definition_hash']
