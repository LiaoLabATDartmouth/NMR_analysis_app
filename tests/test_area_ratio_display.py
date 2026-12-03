"""Target area ratios use same-sample measured areas, separate from display gain."""
from copy import deepcopy
import numpy as np
import pytest
from nmr_app.figures import region_comparison, target_groups


def measured(signal,area):
    return dict(signal_id=signal,area=area,stage='area',detected=True,window=[-.04,.04])


def test_ratios_use_each_samples_reference_and_are_invariant_to_receiver_gain():
    items={'a':measured('ethanol_ch3',12.),'b':measured('ethanol_ch3',30.)}
    references={'a':measured('tsp',4.),'b':measured('tsp',5.)}
    colors={'a':'#123456','b':'#654321'};saved=deepcopy((items,references))
    raw=region_comparison('ethanol_ch3',items,colors,[],reference_items=references)
    normalized=region_comparison('ethanol_ch3',items,colors,[],receiver_gains={'a':2.,'b':10.},reference_items=references)
    assert [a.text for a in raw.layout.annotations]==['a · Area: 12 · Area Ratio: 3','b · Area: 30 · Area Ratio: 6']
    assert [a.text for a in normalized.layout.annotations]==['a · Area: 6 · Area Ratio: 3','b · Area: 3 · Area Ratio: 6']
    assert (items,references)==saved


@pytest.mark.parametrize('reference',[
    None,measured('tsp',None),measured('tsp',0),measured('tsp',-1),
    measured('tsp',float('nan')),measured('tsp',float('inf')),
    dict(measured('tsp',2),detected=False),dict(measured('tsp',2),stage='search'),
    dict(measured('tsp',2),failure_kind='baseline'),
])
def test_absent_unmeasured_or_invalid_reference_does_not_create_a_ratio(reference):
    fig=region_comparison('ethanol_ch3',{'a':measured('ethanol_ch3',12)},{'a':'#123456'},[],reference_items={'a':reference})
    assert fig.layout.annotations[0].text=='a · Area: 12 · Area Ratio: NaN'


@pytest.mark.parametrize('item',[
    dict(measured('ethanol_ch3',None),stage='search'),
    dict(measured('ethanol_ch3',12),stage='search'),
    dict(measured('ethanol_ch3',12),detected=False),
    measured('ethanol_ch3',float('nan')),
    dict(measured('ethanol_ch3',12),failure_kind='baseline'),
])
def test_pending_or_rejected_target_retains_sample_legend_and_nan(item):
    fig=region_comparison('ethanol_ch3',{'a':item},{'a':'#123456'},[],reference_items={'a':measured('tsp',4)})
    text=fig.layout.annotations[0].text
    assert text.startswith('a · Area: NaN · Area Ratio: NaN')


def test_target_groups_select_reference_within_each_sample_and_keep_all_legends():
    samples={'a':[measured('tsp',4.),measured('ethanol_ch3',12.)],
             'b':[measured('ethanol_ch3',30.)]}
    colors={'a':'#123456','b':'#654321'}
    groups=target_groups(samples,['tsp','ethanol_ch3'],colors,[],ratio_reference='tsp')
    figures={group.children[0].children:group.children[1].children[0].children[1].figure for group in groups}
    ethanol=figures['Ethanol']
    assert ethanol.layout.meta['area_ratio_reference']=='tsp'
    assert [a.text for a in ethanol.layout.annotations]==['a · Area: 12 · Area Ratio: 3','b · Area: 30 · Area Ratio: NaN']
    assert len(figures['TSP-d4'].layout.annotations)==2
    assert figures['TSP-d4'].layout.annotations[0].text=='a · Area: 4 · Area Ratio: 1'
    assert figures['TSP-d4'].layout.annotations[1].text.startswith('b · Area: NaN · Area Ratio: NaN')
