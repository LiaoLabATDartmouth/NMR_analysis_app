"""Portable, read-only Bruker discovery without private study fixtures."""
from pathlib import Path

import pytest

from nmr_app.data import Study
from nmr_app.discovery import find_acquisitions
from nmr_app.navigation import samples_in_folder, update_selected_paths
from nmr_app.ui import create_app


def invoke(app, output_id, values, changed):
    """Exercise a callback through Dash without private-study test fixtures."""
    key = next(key for key in app.callback_map
               if key.startswith('..' + output_id + '.') or key.startswith(output_id + '.'))
    info = app.callback_map[key]
    outputs = info['output'] if isinstance(info['output'], list) else [info['output']]
    specification = [dict(id=output.component_id, property=output.component_property)
                     for output in outputs]
    payload = dict(output=key,
                   outputs=specification if isinstance(info['output'], list) else specification[0],
                   inputs=[{**item, 'value': values.get(item['id'] + '.' + item['property'])}
                           for item in info['inputs']],
                   state=[{**item, 'value': values.get(item['id'] + '.' + item['property'])}
                          for item in info['state']], changedPropIds=[changed])
    response = app.server.test_client().post('/_dash-update-component', json=payload)
    assert response.status_code in (200, 204), response.data.decode()
    result = response.get_json()['response'] if response.status_code == 200 else {}
    for component, properties in result.items():
        for name, value in properties.items():
            values[component + '.' + name] = value
    return result


def acquisition(path, *, nucleus='1H', dimensions=0):
    path.mkdir(parents=True, exist_ok=True)
    (path / 'fid').write_bytes(b'\0' * 1024)
    (path / 'acqus').write_text(
        f'##TITLE= Synthetic discovery fixture\n##JCAMPDX= 5.00\n'
        f'##$PARMODE= {dimensions}\n##$NUC1= <{nucleus}>\n'
        '##$BF1= 600.13\n##$RG= 16\n##END=\n')
    return path


def test_empty_workspace_starts_without_inventing_preparation(tmp_path):
    study = Study(tmp_path)
    assert not study.has_inventory
    assert study.samples == study.experiments == study.batches == {}
    assert study.settings['nmr_preparation']['final_tsp_concentration_mM'] is None
    assert study.settings['nmr_preparation']['sample_aliquot_ul'] is None
    app = create_app(tmp_path)
    response = app.server.test_client().get('/_dash-layout')
    assert response.status_code == 200
    assert '0.0397' not in response.data.decode()
    assert not (tmp_path / 'data').exists()


def test_partial_inventory_is_an_error(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'metadata.csv').write_text('sample_id\n')
    with pytest.raises(ValueError, match='Incomplete study inventory'):
        Study(tmp_path)


def test_direct_sample_and_batch_folders_register_one_identity(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    exp = acquisition(tmp_path / 'spectra' / 'sample A' / '10')
    study = Study(workspace)
    direct = study.discover(exp)
    assert len(direct) == 1
    assert study.discover(exp.parent) == direct
    assert study.discover(exp.parent.parent) == direct
    assert study.sample_path(direct[0]) == str(exp)
    assert study.path(exp / 'fid') == exp / 'fid'
    assert study.source_path(exp / 'fid') == str(exp / 'fid')
    assert Study(workspace).discover(exp) == direct
    assert study.samples[direct[0]]['sample_type'] == 'unknown'
    assert study.batch_for(direct[0])['standard_analyte'] == ''
    with pytest.raises(ValueError, match='explicitly registered'):
        study.path(exp / 'unregistered.txt')


def test_duplicate_names_and_multiple_experiments_keep_distinct_paths(tmp_path):
    study = Study(tmp_path)
    paths = [acquisition(tmp_path / folder / 'same name' / number)
             for folder, number in [('a', '10'), ('a', '20'), ('b', '10')]]
    ids = [study.register_acquisition(path) for path in paths]
    assert len(set(ids)) == 3
    assert len({study.sample_label(sid) for sid in ids}) == 3
    selection = update_selected_paths([str(paths[0])], [str(paths[2])], [str(paths[2])])
    assert selection == [str(paths[0]), str(paths[2])]
    assert update_selected_paths(selection, [str(paths[0])], []) == [str(paths[2])]


def test_only_one_dimensional_proton_data_are_registered(tmp_path):
    for name, nucleus, dimensions in [('carbon', '13C', 0), ('2d', '1H', 1), ('proton', '1H', 0)]:
        acquisition(tmp_path / name / '10', nucleus=nucleus, dimensions=dimensions)
    study = Study(tmp_path)
    ids = study.discover(tmp_path)
    assert len(ids) == 1 and ids[0].startswith('proton__')
    assert len(study.discovery_messages) == 2


def test_discovery_never_enters_hidden_backup_or_linked_folders(tmp_path, monkeypatch):
    included = acquisition(tmp_path / 'visible' / '10')
    forbidden = [tmp_path / name for name in ('backup', 'BACKUP', '.hidden')]
    for path in forbidden:
        acquisition(path / '10')
    (tmp_path / 'linked').symlink_to(included.parent, target_is_directory=True)
    original = Path.iterdir

    def checked_iterdir(path):
        assert not any(part.casefold() == 'backup' or part == '.hidden' or part == 'linked' for part in path.parts)
        return original(path)

    monkeypatch.setattr(Path, 'iterdir', checked_iterdir)
    study = Study(tmp_path)
    assert [study.sample_path(sid) for sid in study.discover(tmp_path)] == [str(included)]
    for path in forbidden + [tmp_path / 'linked']:
        with pytest.raises(ValueError, match='not browsed'):
            study.discover(path)


def test_linked_acquisition_file_is_never_read(tmp_path):
    exp = acquisition(tmp_path / 'sample' / '10')
    (exp / 'acqus').unlink()
    (exp / 'acqus').symlink_to(tmp_path / 'outside')
    study = Study(tmp_path)
    assert study.discover(tmp_path) == []
    assert 'Linked' in ' '.join(study.discovery_messages)


def test_discovery_depth_and_folder_count_are_bounded(tmp_path):
    exp = acquisition(tmp_path / 'outer' / 'sample' / '10')
    assert Study(tmp_path).discover(tmp_path) == []
    assert len(Study(tmp_path).discover(tmp_path / 'outer')) == 1
    _, visited, messages = find_acquisitions(tmp_path, max_folders=1)
    assert visited == [tmp_path]
    assert 'stopped after 1 folders' in messages[0]


def test_home_navigation_does_not_search_child_directories(tmp_path, monkeypatch):
    acquisition(tmp_path / 'sample' / '10')
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    found, visited, _ = find_acquisitions(tmp_path)
    assert found == []
    assert visited == [tmp_path]


def test_linked_inventory_is_rejected_before_reading(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'data').symlink_to(tmp_path / 'not_opened', target_is_directory=True)
    with pytest.raises(ValueError, match='Linked'):
        Study(workspace)


def test_explicit_standard_metadata_is_loaded_without_reference_default(tmp_path):
    exp = acquisition(tmp_path / 'standards' / 'known' / '10')
    sidecar = exp.parent.parent / 'metadata.csv'
    sidecar.write_text('acquisition_path,standard_analyte,standard_concentration_mM\nknown/10,ethanol,0.25\n')
    study = Study(tmp_path)
    sid, = study.discover(exp.parent.parent)
    assert study.samples[sid]['sample_type'] == 'calibration_standard'
    assert study.samples[sid]['standard_concentration_mM'] == .25
    assert study.batch_for(sid)['standard_analyte'] == 'ethanol'
    assert study.settings['nmr_preparation']['final_tsp_concentration_mM'] is None
    assert study.discover(exp) == [sid]
    assert study.samples[sid]['standard_concentration_mM'] == .25


def test_malformed_calibration_metadata_does_not_invent_concentration(tmp_path):
    exp = acquisition(tmp_path / 'sample' / '10')
    (tmp_path / 'metadata.csv').write_text(
        'acquisition_path,standard_analyte,standard_concentration_mM\nsample/10,ethanol,\n')
    study = Study(tmp_path)
    assert study.discover(tmp_path) == []
    assert 'nonnegative standard_concentration_mM' in ' '.join(study.discovery_messages)


def test_folder_callback_discovers_external_and_preserves_selections(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    a = acquisition(tmp_path / 'first' / 'sample' / '10')
    b = acquisition(tmp_path / 'second' / 'sample' / '10')
    app = create_app(workspace)
    values = {'folder.data': str(workspace), 'sample.value': [],
              'selected-sample-paths.data': [], 'folder-input.value': str(a.parent.parent),
              'open-folder.n_clicks': 1}
    invoke(app, 'folder', values, 'open-folder.n_clicks')
    assert values['sample.options'][0]['value'] == str(a)
    values['sample.value'] = [str(a)]
    invoke(app, 'folder', values, 'sample.value')
    values['folder-input.value'] = str(b.parent.parent)
    invoke(app, 'folder', values, 'open-folder.n_clicks')
    assert values['selected-sample-paths.data'] == [str(a)]
    values['sample.value'] = [str(b)]
    invoke(app, 'folder', values, 'sample.value')
    assert values['selected-sample-paths.data'] == [str(a), str(b)]
    assert values['sample.options'][0]['value'] == str(b)
    assert values['folder-path.children'] == str(b.parent.parent)


def test_imported_samples_clear_study_reference_defaults_but_keep_user_entries(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    study = Study(workspace)
    study.settings['nmr_preparation']['final_tsp_concentration_mM'] = .125
    imported = study.register_acquisition(acquisition(tmp_path / 'external' / 'sample' / '10'))
    assert study.reference_concentration_for(['inventoried']) == .125
    assert study.reference_concentration_for(['inventoried', imported]) is None
    monkeypatch.setattr('nmr_app.ui.Study', lambda root: study)
    app = create_app(workspace)
    values = {'candidates.data': {'selected': ['ethanol_ch3'], 'samples': {'inventoried': []}},
              'loaded-sample.data': {'sample_ids': ['inventoried']}, 'add-rules.n_clicks': 1}
    invoke(app, 'rule-book', values, 'add-rules.n_clicks')
    config, = values['rule-book.data']['configs']
    assert config['reference_mM'] == .125
    assert config['reference_source'] == 'study_settings'

    values['loaded-sample.data'] = {'sample_ids': [imported]}
    values['candidates.data'] = None
    invoke(app, 'rule-book', values, 'candidates.data')
    assert values['rule-book.data']['configs'][0]['reference_mM'] is None
    assert values['rule-concentration-0.value'] is None

    values['rule-concentration-0.value'] = .2
    invoke(app, 'rule-book', values, 'rule-concentration-0.value')
    config, = values['rule-book.data']['configs']
    assert config['reference_mM'] == .2
    assert config['reference_source'] == 'user'
    values['candidates.data'] = {'selected': ['ethanol_ch3'], 'samples': {imported: []}}
    invoke(app, 'rule-book', values, 'candidates.data')
    assert values['rule-book.data']['configs'][0]['reference_mM'] == .2

    # A newly created rule for external data also starts without a concentration.
    values['rule-book.data'] = None
    invoke(app, 'rule-book', values, 'add-rules.n_clicks')
    assert values['rule-book.data']['configs'][0]['reference_mM'] is None
