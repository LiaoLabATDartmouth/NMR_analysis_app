"""Independent synthetic FID through the same stages exposed by the app.

The Bruker files are generated in pytest's temporary directory. No laboratory
spectra, metadata tables, reference concentrations, or study layout are needed.
"""
import csv
import io
from copy import deepcopy

import nmrglue as ng
import numpy as np
import pytest
from openpyxl import load_workbook

from nmr_app.data import Study
from nmr_app.exports import RESULT_FIELDS, build_result_export
from nmr_app.preparation import prepare_phase
from nmr_app.quantification import ethanol_rule, quantify
from nmr_app.targets import locate_peaks, measure_peak_windows


@pytest.fixture(scope="module")
def synthetic_acquisition(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic Bruker")
    acquisition = root / "outside-project" / "sample" / "10"
    acquisition.mkdir(parents=True)
    points, sweep, field, carrier = 65536, 10000.0, 700.0, 4.0
    time = np.arange(points) / sweep
    fid = np.zeros(points, dtype=complex)
    # Independent decaying complex sinusoids, with a 3:2 ethanol area ratio.
    # TSP is explicitly 0.04 mM (nine equivalent protons), ethanol is 1 mM.
    for center, area, weights in (
        (0.0, 9 * 0.04, (1,)),
        (1.171, 3.0, (1, 2, 1)),
        (3.647, 2.0, (1, 3, 3, 1)),
    ):
        weights = np.asarray(weights, dtype=float)
        for index, weight in enumerate(weights / weights.sum()):
            ppm = center + (index - (len(weights) - 1) / 2) * 7 / field
            phase = np.deg2rad(27 - 2.5 * ppm)
            fid += area * weight * np.exp(-np.pi * 1.4 * time) * np.exp(
                1j * (2 * np.pi * (ppm - carrier) * field * time + phase)
            )
    fid[0] *= 0.5  # Half weight for one-sided quadrature.
    fid *= 1e6
    universal = ng.fileiobase.create_blank_udic(1)
    universal[0].update(size=points, complex=True, sw=sweep, obs=field, car=carrier * field)
    dictionary = ng.bruker.create_dic(universal)
    dictionary["acqus"].update(
        SW_h=sweep, SW=sweep / field, SFO1=field, BF1=field, O1=carrier * field,
        NUC1="1H", PARMODE=0, AQ_mod=3, DECIM=1, DSPFVS=20, GRPDLY=0.0,
        BYTORDA=0, DTYPA=0, RG=32.0, NS=1, DS=0,
    )
    ng.bruker.write(str(acquisition), dictionary, fid, write_prog=False,
                    big=False, isfloat=False)
    return root, acquisition


@pytest.fixture(scope="module")
def loaded_study(synthetic_acquisition):
    root, acquisition = synthetic_acquisition
    study = Study(root / "empty-project")
    sample_id = study.register_acquisition(acquisition)
    return study, sample_id


def test_raw_bruker_phase_search_area_quantification_and_all_exports(loaded_study):
    study, sample_id = loaded_study
    original = study.load(sample_id, "raw", apply_reference_phase=False)
    original_signal = original.signal.copy()
    assert original.processing["source_mode"] == "raw_fid"
    assert np.all(np.diff(original.ppm) > 0)
    assert np.isfinite(original.signal).all()
    assert len(original.processing["file_sha256"]) >= 2

    prepared = prepare_phase(study, sample_id, "reference")
    assert prepared["phase_evidence"]["status"] == "identified"
    assert prepared["phase_evidence"]["phase0_at_tsp_deg"] == pytest.approx(27, abs=1)
    assert prepared["phase_evidence"]["phase_slope_deg_per_ppm"] == pytest.approx(-2.5, abs=0.5)
    assert np.array_equal(original.signal, original_signal)
    found = locate_peaks(prepared, ["tsp", "ethanol_ch3", "ethanol_ch2"], True)
    assert all(item["detected"] and item["area"] is None for item in found)
    saved_search = deepcopy(found)
    items = measure_peak_windows(prepared, found, "integration", "linear")
    assert found == saved_search
    assert all(item["area"] > 0 for item in items)
    rows = []
    for item in items[1:]:
        result = quantify(item["measurement"], ethanol_rule(item["signal_id"]),
                          0.04, {"sample_type": "calibration_standard"}, study.settings)
        # Independent direct integration has finite windows and a local baseline.
        assert result["tube_mM"] == pytest.approx(1.0, rel=0.05)
        assert result["measurement_id"] == item["measurement"]["measurement_id"]
        rows.append(dict(result, sample_id=sample_id, signal_id=item["signal_id"],
                         status="Calculated"))
    results = dict(rows=rows, phase=prepared["settings"],
                   processing=dict(area_method="integration", baseline="linear"))
    for format in ("csv", "tsv", "xlsx"):
        content, filename, _ = build_result_export(results, format)
        assert filename.endswith("." + format)
        if format == "xlsx":
            workbook = load_workbook(io.BytesIO(content), data_only=True)
            exported = [dict(zip(RESULT_FIELDS, row)) for row in
                        workbook["Results"].iter_rows(min_row=2, values_only=True)]
            workbook.close()
        else:
            exported = list(csv.DictReader(io.StringIO(content.decode("utf-8")),
                                           delimiter="\t" if format == "tsv" else ","))
        assert [row["signal_id"] for row in exported] == ["ethanol_ch3", "ethanol_ch2"]
        assert all(float(row["concentration_mM"]) == pytest.approx(1.0, rel=0.05)
                   for row in exported)


def test_recorded_adc_overflow_blocks_even_manually_reviewed_result(loaded_study):
    study, sample_id = loaded_study
    prepared = prepare_phase(study, sample_id, "reference")
    prepared = deepcopy(prepared)
    prepared["phased"].processing["adc_overflow_log"] = {"overflow_events": 3}
    found = locate_peaks(prepared, ["ethanol_ch3"], True)
    item = measure_peak_windows(prepared, found, "integration", "linear")[0]
    assert item["area"] is None
    with pytest.raises(ValueError, match="ADC overflow"):
        quantify(item["measurement"], ethanol_rule(), 0.04,
                 {"sample_type": "calibration_standard"}, study.settings, phase_reviewed=True)
