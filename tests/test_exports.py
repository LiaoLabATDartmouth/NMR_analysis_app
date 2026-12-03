import copy
import csv
import io
import json
import zipfile

import pytest
from openpyxl import load_workbook

from nmr_app.exports import RESULT_FIELDS, build_result_export


@pytest.fixture
def results():
    return dict(
        area_id='areas-1', phase_id='phase-1',
        phase=dict(method='manual', phase0=25., phase1=-2., pivot=0.),
        processing=dict(area_method='integration', baseline='linear'),
        rows=[
            dict(sample_id='sample, α\tA', signal_id='ethanol_ch3', tube_mM=.123456789,
                 concentration_basis='final_nmr_tube', status='Calculated',
                 area=12345.6789, tsp_area=10000., ratio=1.23456789,
                 area_method='integration', measurement_id='measurement-1', rule_hash='rule-1',
                 phase_applied_P0_deg=25., phase_applied_P1_deg_per_ppm=-2., phase_pivot_ppm=0.,
                 flags=['manual_phase_requires_scientific_review']),
            dict(sample_id='sample B', signal_id='ammonium_triplet', tube_mM=None,
                 status='Below detection threshold', reason='No signal; keep missing.\nDo not replace with zero.',
                 area=None, tsp_area=10000., ratio=None, flags=[]),
        ])


def read_text(content, delimiter):
    return list(csv.DictReader(io.StringIO(content.decode('utf-8')), delimiter=delimiter))


def test_formats_preserve_rows_numbers_missing_values_and_provenance(results):
    original = copy.deepcopy(results)
    outputs = {fmt: build_result_export(results, fmt) for fmt in ('csv', 'tsv', 'xlsx')}
    csv_rows = read_text(outputs['csv'][0], ',')
    tsv_rows = read_text(outputs['tsv'][0], '\t')
    assert csv_rows == tsv_rows
    assert tuple(csv_rows[0]) == RESULT_FIELDS
    assert csv_rows[0]['sample_id'] == 'sample, α\tA'
    assert csv_rows[1]['concentration_mM'] == csv_rows[1]['area'] == csv_rows[1]['ratio'] == ''
    assert csv_rows[1]['reason'] == results['rows'][1]['reason']
    assert json.loads(csv_rows[0]['phase_settings']) == results['phase']
    assert json.loads(csv_rows[0]['baseline_settings']) == results['processing']
    assert json.loads(csv_rows[0]['flags']) == results['rows'][0]['flags']
    book = load_workbook(io.BytesIO(outputs['xlsx'][0]), data_only=False)
    sheet = book['Results']
    assert book.sheetnames == ['Results']
    assert tuple(cell.value for cell in sheet[1]) == RESULT_FIELDS
    assert sheet.freeze_panes == 'A2'
    assert sheet.auto_filter.ref == 'A1:T3'
    assert sheet['C2'].data_type == 'n'
    assert sheet['C2'].value == .123456789
    assert sheet['C3'].value is None
    for text_row, excel_row in zip(csv_rows, sheet.iter_rows(min_row=2)):
        for name, cell in zip(RESULT_FIELDS, excel_row):
            if isinstance(cell.value, (int, float)):
                assert float(text_row[name]) == pytest.approx(cell.value)
            else:
                assert text_row[name] == ('' if cell.value is None else cell.value)
    assert results == original
    for fmt, (content, filename, mime) in outputs.items():
        assert isinstance(content, bytes)
        assert filename == f'targeted_concentrations.{fmt}'
        assert mime
    book.close()


def test_excel_identifiers_and_descriptions_are_literal_text():
    values = ['=1+1', '+SUM(1,2)', '-2+3', '@name']
    q = dict(rows=[dict(sample_id=value, reason=value, signal_id='ethanol_ch3') for value in values])
    content, _, _ = build_result_export(q, 'xlsx')
    book = load_workbook(io.BytesIO(content), data_only=False)
    sheet = book['Results']
    for index, value in enumerate(values, 2):
        for column in ('A', 'F'):
            cell = sheet[f'{column}{index}']
            assert cell.value == value
            assert cell.data_type == 's'
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        assert b'<f>' not in archive.read('xl/worksheets/sheet1.xml')
    book.close()


@pytest.mark.parametrize('fmt', ['csv', 'tsv', 'xlsx'])
def test_reference_provenance_is_per_rule_with_legacy_compatibility(fmt):
    q = dict(rows=[
        dict(sample_id='same sample', signal_id='ethanol_ch3', tube_mM=.3,
             reference_signal_id='tsp', reference_mM=.0397, tsp_mM=.0397),
        dict(sample_id='same sample', signal_id='ethanol_ch2', tube_mM=.3,
             reference_signal_id='tsp', reference_mM=.05, tsp_mM=.05),
        # Calibration uses area ratios without a supplied reference molarity.
        dict(sample_id='same sample', signal_id='ammonium_triplet', tube_mM=.3,
             reference_signal_id='tsp', reference_mM=None, tsp_mM=None),
        dict(sample_id='legacy result', signal_id='ethanol_ch3', tube_mM=.3,
             tsp_mM=.04, tsp_area=10000),
        # A missing measurement carries no invented reference provenance.
        dict(sample_id='missing result', signal_id='ethanol_ch3', tube_mM=None),
    ])
    original = copy.deepcopy(q)
    content, _, _ = build_result_export(q, fmt)
    if fmt == 'xlsx':
        book = load_workbook(io.BytesIO(content), data_only=False)
        sheet = book['Results']
        rows = [dict(zip(RESULT_FIELDS, row)) for row in sheet.iter_rows(min_row=2, values_only=True)]
        concentration_column = RESULT_FIELDS.index('reference_mM') + 1
        assert sheet.cell(2, concentration_column).data_type == 'n'
        missing = None
    else:
        rows = read_text(content, '\t' if fmt == 'tsv' else ',')
        missing = ''
    assert [r['reference_signal_id'] for r in rows] == ['tsp'] * 4 + [missing]
    assert float(rows[0]['reference_mM']) == pytest.approx(.0397)
    assert float(rows[1]['reference_mM']) == pytest.approx(.05)
    assert rows[2]['reference_mM'] == missing
    assert float(rows[3]['reference_mM']) == pytest.approx(.04)
    assert rows[4]['reference_mM'] == missing
    assert q == original
    if fmt == 'xlsx': book.close()


@pytest.mark.parametrize('fmt', ['csv', 'tsv', 'xlsx'])
def test_nonfinite_measurements_export_as_blank(fmt):
    content, _, _ = build_result_export(dict(rows=[dict(tube_mM=float('nan'), area=float('inf'))]), fmt)
    if fmt == 'xlsx':
        book = load_workbook(io.BytesIO(content))
        assert book['Results']['C2'].value is None
        assert book['Results']['G2'].value is None
        book.close()
    else:
        row = read_text(content, '\t' if fmt == 'tsv' else ',')[0]
        assert row['concentration_mM'] == row['area'] == ''


@pytest.mark.parametrize('format', ['pdf', 'xls', '', None])
def test_invalid_format_rejected(results, format):
    with pytest.raises(ValueError, match='Choose CSV'):
        build_result_export(results, format)


def test_excel_long_text_is_not_silently_truncated():
    q = dict(rows=[dict(sample_id='sample', reason='a'*32768)])
    with pytest.raises(ValueError, match='cell limit'):
        build_result_export(q, 'xlsx')
    assert read_text(build_result_export(q, 'csv')[0], ',')[0]['reason'] == q['rows'][0]['reason']
