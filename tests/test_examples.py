"""Exercise the shipped real data without treating nominal labels as ground truth."""
import hashlib
import json
from pathlib import Path

import numpy as np

from nmr_app.data import Study
from nmr_app.preparation import prepare_phase
from nmr_app.targets import locate_peaks, measure_peak_windows


ROOT = Path(__file__).resolve().parents[1]


def test_example_files_match_release_manifest():
    hashes = json.loads((ROOT / 'SHA256SUMS.json').read_text())
    inputs = {name: digest for name, digest in hashes.items() if name.startswith('examples/ethanol/')}
    assert sum(name.endswith('/fid') for name in inputs) == 6
    for name, digest in inputs.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest


def test_six_real_examples_load_phase_and_measure_without_source_changes():
    study = Study(ROOT)
    ids = study.discover(ROOT / 'examples' / 'ethanol')
    assert len(ids) == 6
    assert sorted(study.samples[sid]['standard_concentration_mM'] for sid in ids) == [.1,.2,.3,.4,.5,.6]
    for sid in ids:
        spectrum = study.load(sid, 'raw', apply_reference_phase=False)
        assert np.isfinite(spectrum.signal).all()
        assert spectrum.frequency_mhz > 699
        prepared = prepare_phase(study, sid, method='reference')
        found = locate_peaks(prepared, ['tsp','ethanol_ch3','ethanol_ch2'], calibration_standard=True)
        assert all(row['detected'] for row in found if row['signal_id'] != 'ethanol_ch2')
        measured = measure_peak_windows(prepared, found, 'transition_fit', 'joint_linear')
        ch3 = next(row for row in measured if row['signal_id'] == 'ethanol_ch3')
        assert ch3['area'] is not None and ch3['area'] > 0
    # Reading/processing must not rewrite raw files or the acquisition parameters.
    test_example_files_match_release_manifest()
