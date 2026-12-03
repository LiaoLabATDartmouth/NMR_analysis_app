from __future__ import annotations

import csv
import hashlib
import json
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import nmrglue as ng
import numpy as np
from scipy.signal import hilbert
from .phasing import reference_phase
from .discovery import safe_path, child_folders, acquisition_parameters, find_acquisitions


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value, default=None):
    if value in (None, ""):
        return default
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("A finite number is required.")
    return number


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_overflow_log(path):
    """A missing console log is unknown, not proof that no overflow occurred."""
    path=Path(path)
    if not path.exists():
        return None
    rows=[]
    for line in path.read_text().splitlines():
        parts=line.split()
        if len(parts)>=3 and all(v.isdigit() for v in parts[:3]):
            rows.append(dict(scans=int(parts[0]),experiment=int(parts[1]),overflows=int(parts[2])))
    return dict(rows=rows,overflow_events=sum(r["overflows"] for r in rows))


@dataclass
class Spectrum:
    sample_id: str
    ppm: np.ndarray
    signal: np.ndarray
    frequency_mhz: float
    source: str
    source_hash: str
    processing: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def real(self):
        return self.signal.real


class Study:
    """An optional study inventory plus explicitly discovered acquisitions.

    Importing registers paths in memory; raw files and metadata are never written.
    """

    INVENTORY_FILES = ('metadata.csv', 'batches.csv', 'study_settings.json',
                       'acquisition_parameters.csv', 'experiments.csv')

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.data_root = safe_path(self.root / "data")
        self._external_paths = set()
        self._acquisition_ids = {}
        self._imported_ids = set()
        self.discovery_messages = []
        present = [name for name in self.INVENTORY_FILES if safe_path(self.data_root / name).exists()]
        self.has_inventory = bool(present)
        if not present:
            self.samples, self.batches, self.experiments = {}, {}, {}
            self.settings = dict(nmr_preparation=dict(sample_aliquot_ul=None,
                d2o_tsp_mix_volume_ul=None, internal_standard=None,
                final_tsp_concentration_mM=None),
                ph_adjustment=dict(nominal_starting_volume={}),
                unresolved_for_analysis=['Sample preparation and concentrations have not been supplied.'])
            return
        missing = sorted(set(self.INVENTORY_FILES) - set(present))
        if missing:
            raise ValueError('Incomplete study inventory in data/. Missing: ' + ', '.join(missing))
        self.samples = {r["sample_id"]: r for r in read_csv(self.data_root / "metadata.csv")}
        self.batches = {r["batch_id"]: r for r in read_csv(self.data_root / "batches.csv")}
        self.settings = json.loads((self.data_root / "study_settings.json").read_text())
        parameters = {r["experiment_id"]: r for r in read_csv(self.data_root / "acquisition_parameters.csv")}
        self.experiments = {}
        for row in read_csv(self.data_root / "experiments.csv"):
            if row["include_for_targeted_processing"] != "True":
                continue
            if row["sample_id"] in self.experiments:
                raise ValueError("More than one selected acquisition for " + row["sample_id"])
            self.experiments[row["sample_id"]] = {**parameters[row["experiment_id"]], **row}
        if set(self.samples) != set(self.experiments):
            raise ValueError("Sample metadata and selected acquisitions do not match.")
        for sid, exp in self.experiments.items():
            self._acquisition_ids[str(self.path(exp['raw_fid_path']).parent)] = sid

    def path(self, relative):
        path = safe_path(self.root / relative)
        if not path.is_relative_to(self.data_root) and str(path) not in self._external_paths:
            raise ValueError('Input must be inside data/ or an explicitly registered acquisition.')
        return path

    def source_path(self, path):
        path = Path(path)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def sample_path(self, sample_id):
        acquisition = self.path(self.experiments[sample_id]['raw_fid_path']).parent
        return str(acquisition if sample_id in self._imported_ids else acquisition.parent)

    def sample_label(self, sample_id):
        if sample_id not in self._imported_ids:
            return sample_id
        path = Path(self.sample_path(sample_id))
        return f'{path.parent.name} / {path.name} · {path.parent.parent}'

    def reference_concentration_for(self, sample_ids):
        """A study preparation applies only to its inventoried acquisitions."""
        if any(sid in self._imported_ids for sid in sample_ids):
            return None
        return self.settings.get('nmr_preparation', {}).get('final_tsp_concentration_mM')

    def register_acquisition(self, folder, metadata=None):
        folder = safe_path(folder)
        key = str(folder)
        existing = self._acquisition_ids.get(key)
        if existing and existing not in self._imported_ids:
            return existing
        if existing and metadata is None:
            return existing
        parameters = acquisition_parameters(folder)
        frequency = finite_number(parameters.get('BF1', parameters.get('SFO1')))
        if frequency is None or frequency <= 0:
            raise ValueError('Acquisition has no positive BF1 or SFO1 frequency.')
        processed = None
        pdata = safe_path(folder / 'pdata')
        if pdata.is_dir():
            for candidate in sorted(child_folders(pdata), key=lambda p: (p.name != '1', p.name)):
                real, procs = safe_path(candidate / '1r'), safe_path(candidate / 'procs')
                if real.is_file() and procs.is_file():
                    processed = candidate
                    break
        identity = hashlib.sha256(key.encode()).hexdigest()[:12]
        sid = existing or f'{folder.parent.name}__exp{folder.name}__{identity}'
        batch_id = 'imported_' + identity
        sample = dict(sample_id=sid, sample_type='unknown', replicate_label='',
                      ph_adjustment_volume_ul='', standard_concentration_mM='', notes='')
        analyte = ''
        if metadata:
            sample.update({key: metadata[key] for key in sample if key != 'sample_id' and key in metadata})
            analyte = metadata.get('standard_analyte', '')
            concentration = finite_number(metadata.get('standard_concentration_mM'))
            if analyte or concentration is not None or sample['sample_type'] == 'calibration_standard':
                if analyte not in ('ethanol', 'ammonium') or concentration is None or concentration < 0:
                    raise ValueError('Calibration metadata needs standard_analyte ethanol or ammonium and a nonnegative standard_concentration_mM in the NMR tube.')
                sample.update(sample_type='calibration_standard', standard_concentration_mM=concentration)
        exp = dict(experiment_id=sid, sample_id=sid, batch_id=batch_id,
                   raw_fid_path=str(folder / 'fid'), acqus_path=str(folder / 'acqus'),
                   processed_1r_path=str(processed / '1r') if processed else '',
                   procs_path=str(processed / 'procs') if processed else '',
                   base_frequency_mhz=frequency, receiver_gain=parameters.get('RG'),
                   nucleus='1H', dimension_count=1, expno=folder.name)
        allowed = [folder / 'fid', folder / 'acqus', folder / 'overflow_log_dru1.txt']
        if processed:
            allowed.extend(processed / name for name in ('1r', '1i', 'procs'))
        self._external_paths.update(str(path) for path in allowed)
        self.samples[sid], self.experiments[sid] = sample, exp
        self.batches[batch_id] = dict(batch_id=batch_id, batch_folder=str(folder.parent), standard_analyte=analyte)
        self._acquisition_ids[key] = sid
        self._imported_ids.add(sid)
        return sid

    def discover(self, folder, max_depth=2):
        acquisitions, visited, messages = find_acquisitions(folder, max_depth=max_depth)
        self.discovery_messages = messages
        metadata = {}
        for directory in visited:
            if self.has_inventory and directory.is_relative_to(self.data_root):
                continue
            sidecar = safe_path(directory / 'metadata.csv')
            if not sidecar.is_file():
                continue
            for row in read_csv(sidecar):
                relative = row.get('acquisition_path')
                if not relative:
                    raise ValueError(f'{sidecar}: metadata.csv needs an acquisition_path column with a path for each row.')
                target = safe_path(directory / relative)
                if not target.is_relative_to(directory):
                    raise ValueError(f'{sidecar}: acquisition_path must name a folder inside its metadata folder.')
                if str(target) in metadata:
                    raise ValueError(f'{sidecar}: duplicate metadata for {relative}.')
                metadata[str(target)] = row
        result = []
        for acquisition in acquisitions:
            if self.has_inventory and acquisition.is_relative_to(self.data_root):
                sid = self._acquisition_ids.get(str(acquisition))
                if sid:
                    result.append(sid)
                continue
            try:
                result.append(self.register_acquisition(acquisition, metadata.get(str(acquisition))))
            except (OSError, ValueError, KeyError) as error:
                self.discovery_messages.append(f'{acquisition}: {error}')
        return result

    def batch_for(self, sample_id):
        return self.batches[self.experiments[sample_id]["batch_id"]]

    @lru_cache(maxsize=200)
    def load(self, sample_id, mode="processed", phase0=0.0, phase1=0.0, apply_reference_phase=True):
        if mode not in ("processed", "raw"):
            raise ValueError("Unknown processing mode.")
        exp = self.experiments[sample_id]
        processing = {"requested_mode": mode, "phase0_adjustment_deg": float(phase0),
                      "phase1_adjustment_deg": float(phase1)}
        messages = []
        overflow_path=self.path(self.path(exp["raw_fid_path"]).with_name("overflow_log_dru1.txt"))
        overflow=read_overflow_log(overflow_path)
        processing["adc_overflow_log"]=overflow
        if overflow and overflow["overflow_events"]>0:
            messages.append(f"Bruker recorded {overflow['overflow_events']} ADC overflow events; absolute quantification is blocked.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if mode == "processed" and exp["processed_1r_path"]:
                path = self.path(exp["processed_1r_path"])
                reader_options = dict(acqus_files=[str(self.path(exp['acqus_path']))],
                                      procs_files=['procs'], scale_data=True)
                dictionary, real = ng.bruker.read_pdata(str(path.parent), bin_files=['1r'], **reader_options)
                if real.ndim != 1:
                    raise ValueError("Only 1D proton spectra are supported.")
                imag_path = self.path(path.with_name("1i"))
                if imag_path.exists():
                    _, imaginary = ng.bruker.read_pdata(str(path.parent), bin_files=["1i"], **reader_options)
                    # Canonical convention on ascending ppm: imaginary Lorentzian
                    # is negative to the right of a positive absorptive peak.
                    # Bruker 1i uses the opposite sign to FFT(fid)[::-1].
                    signal = real.astype(float) - 1j * imaginary
                    paths = [path, imag_path, self.path(exp["procs_path"])]
                else:
                    signal = hilbert(real.astype(float))
                    paths = [path, self.path(exp["procs_path"])]
                    messages.append("Imaginary spectrum unavailable; phase adjustment uses a Hilbert reconstruction.")
                ppm = ng.fileiobase.uc_from_udic(ng.bruker.guess_udic(dictionary, real)).ppm_scale()
                processing.update(source_mode="bruker_processed", nc_proc=dictionary["procs"].get("NC_proc"),
                                  imaginary_convention="minus Bruker 1i; canonical descending-ppm complex spectrum",
                                  scaling="nmrglue read_pdata(scale_data=True)")
                source = self.source_path(path)
            else:
                path = self.path(exp["raw_fid_path"])
                procs = self.path(exp['procs_path']) if exp.get('procs_path') else None
                dictionary, fid = ng.bruker.read(str(path.parent), bin_file='fid',
                    acqus_files=['acqus'], procs_files=[str(procs)] if procs else [],
                    read_procs=procs is not None, read_pulseprogram=False)
                if fid.ndim != 1:
                    raise ValueError("Only 1D FIDs are supported.")
                if np.max(np.abs(np.r_[fid.real, fid.imag])) >= 2**31 - 2:
                    messages.append("Raw FID reaches the stored integer limit; possible clipping requires review.")
                corrected = ng.bruker.remove_digital_filter(dictionary, fid, truncate=False)
                corrected = ng.proc_base.em(corrected, lb=0.3 / float(dictionary["acqus"]["SW_h"]))
                size = max(32768, 2 ** int(np.ceil(np.log2(len(corrected)))))
                # Positive-exponential transform matches the Bruker descending
                # ppm order without the one-bin offset of FFT(...)[::-1].
                signal = ng.proc_base.fft_positive(ng.proc_base.zf_size(corrected, size))
                ppm = ng.fileiobase.uc_from_udic(ng.bruker.guess_udic(dictionary, signal)).ppm_scale()
                paths = [path, self.path(exp["acqus_path"])]
                if procs:
                    paths.append(procs)
                source = self.source_path(path)
                processing.update(source_mode="raw_fid", digital_filter="nmrglue",
                                  line_broadening_hz=0.3, zero_fill_points=size,
                                  digital_filter_truncate=False, fft="positive exponential (nmrglue fft_positive)")
                if mode == "processed":
                    messages.append("Processed 1r is absent; raw-FID processing was used.")
        phased_signal, phase_evidence = reference_phase(ppm, signal, float(exp["base_frequency_mhz"]))
        if apply_reference_phase:
            signal = phased_signal
        processing["reference_phase_applied"] = bool(apply_reference_phase)
        processing["phase_evidence"] = phase_evidence
        if phase_evidence["status"] != "identified":
            messages.append("Automatic reference phasing is unavailable: " + phase_evidence["reason"])
        signal = ng.proc_base.ps(signal, p0=float(phase0), p1=float(phase1))
        order = np.argsort(ppm)
        ppm, signal = np.asarray(ppm[order], float), np.asarray(signal[order], complex)
        if not np.all(np.isfinite(signal)):
            raise ValueError("Spectrum contains non-finite values.")
        # Position comes from the complex TSP fit, independent of peak sign.
        shift = 0.0
        tsp_anchor=phase_evidence["anchors"][0]
        if tsp_anchor["accepted"]:
            shift=float(tsp_anchor["center_ppm"])
            ppm=ppm-shift
        else:
            messages.append("Complex TSP reference fit is unreliable; chemical shift was not adjusted.")
        processing["tsp_reference_shift_ppm"] = shift
        acqus = self.path(exp["acqus_path"])
        if acqus not in paths:
            paths.append(acqus)
        if overflow is not None:
            paths.append(overflow_path)
        processing["file_sha256"] = {self.source_path(p): sha256(p) for p in paths}
        digest = fingerprint(processing)
        return Spectrum(sample_id, ppm, signal, float(exp["base_frequency_mhz"]), source,
                        digest, processing, messages)


def robust_noise(y):
    differences = np.diff(np.asarray(y, float))
    sigma = np.median(np.abs(differences - np.median(differences))) / (0.67448975 * np.sqrt(2))
    return float(max(sigma, np.finfo(float).eps))
