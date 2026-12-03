"""Export the current result rows with identical columns and provenance."""
from __future__ import annotations

import csv
import io
import json
import math


RESULT_FIELDS = (
    'sample_id', 'signal_id', 'concentration_mM', 'concentration_basis',
    'status', 'reason', 'area', 'tsp_area', 'reference_signal_id',
    'reference_mM', 'ratio', 'area_method',
    'measurement_id', 'rule_hash', 'flags', 'phase_settings',
    'phase_applied_P0_deg', 'phase_applied_P1_deg_per_ppm',
    'phase_pivot_ppm', 'baseline_settings',
)
MIME_TYPES = {
    'csv': 'text/csv; charset=utf-8',
    'tsv': 'text/tab-separated-values; charset=utf-8',
    'xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
}


def _export_rows(quantification):
    """Flatten without changing the saved result or recomputing concentrations."""
    if not isinstance(quantification, dict) or not isinstance(quantification.get('rows'), list):
        raise ValueError('Calculate concentrations before exporting results.')
    phase = json.dumps(quantification.get('phase', {}), ensure_ascii=False)
    baseline = json.dumps(quantification.get('processing', {}), ensure_ascii=False)
    rows = []
    for result in quantification['rows']:
        row = {key: result.get(key) for key in RESULT_FIELDS}
        row.update(concentration_mM=result.get('tube_mM'),
                   flags=json.dumps(result.get('flags', []), ensure_ascii=False),
                   phase_settings=phase, baseline_settings=baseline)
        # Older saved results name the reference concentration tsp_mM. Keep
        # per-result values; exporting never reads current form controls.
        if 'reference_mM' not in result:
            row['reference_mM'] = result.get('tsp_mM')
        if 'reference_signal_id' not in result and any(
                key in result for key in ('tsp_mM', 'tsp_area')):
            row['reference_signal_id'] = 'tsp'
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = None
        rows.append(row)
    return rows


def _xlsx_bytes(rows):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Results'
    sheet.append(RESULT_FIELDS)
    for row_number, row in enumerate(rows, 2):
        for column_number, name in enumerate(RESULT_FIELDS, 1):
            value = row[name]
            if isinstance(value, str) and len(value) > 32767:
                raise ValueError('An exported text value exceeds Excel’s cell limit; choose CSV or TSV.')
            cell = sheet.cell(row=row_number, column=column_number, value=value)
            if isinstance(value, str):
                # Identifiers and user-entered descriptions are literal text,
                # including values beginning with '=' or other formula syntax.
                cell.data_type = 's'
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                cell.number_format = '0.00000' if name in ('concentration_mM', 'ratio') else '0.#####'
            cell.alignment = Alignment(vertical='top')
    for cell in sheet[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill(fill_type='solid', fgColor='157F83')
        cell.alignment = Alignment(vertical='center')
    sheet.row_dimensions[1].height = 24
    sheet.freeze_panes = 'A2'
    sheet.auto_filter.ref = sheet.dimensions
    for column_number, name in enumerate(RESULT_FIELDS, 1):
        width = 23
        if name == 'sample_id': width = 48
        elif name in ('reason', 'flags'): width = 58
        elif name in ('phase_settings', 'baseline_settings'): width = 48
        elif name in ('measurement_id', 'rule_hash'): width = 28
        sheet.column_dimensions[get_column_letter(column_number)].width = width
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


def build_result_export(quantification, format='csv'):
    """Return (file bytes, filename, MIME type) for CSV, TSV, or Excel."""
    if format not in MIME_TYPES:
        raise ValueError('Choose CSV, Excel (.xlsx), or TSV for the result export.')
    rows = _export_rows(quantification)
    if format == 'xlsx':
        content = _xlsx_bytes(rows)
    else:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS,
                                delimiter='\t' if format == 'tsv' else ',', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue().encode('utf-8')
    return content, f'targeted_concentrations.{format}', MIME_TYPES[format]
