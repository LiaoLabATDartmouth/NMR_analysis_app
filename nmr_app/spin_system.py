"""Exact isotropic, homonuclear spin-1/2 transition templates.

Hamiltonian entries and transition frequencies are in Hz (not rad/s):
H = sum(nu_i Iz_i) + sum(J_ij (Ix_i Ix_j + Iy_i Iy_j + Iz_i Iz_j)).
The high-temperature, uniform-excitation detection operator is sum(I+_i).
Its squared transition moments are divided by 2**(n-1), so the complete
transition list has integrated intensity n in proton units. This is a model
normalization, not an experimental relaxation or pulse-response correction.

DSS parameters come from the six coupled sidechain protons in GISSMO
bmse000795/simulation_1 (298 K, pH 7.4, D2O). The nine uncoupled 0-ppm reference
protons are intentionally excluded from this sidechain template.
https://gissmo.bmrb.io/entry/bmse000795/simulation_1
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
import hashlib
import json

import numpy as np

from .model_config import MODEL_CONFIG

_DSS_CONFIG = MODEL_CONFIG['dss_spin_system']
DSS_SOURCE = MODEL_CONFIG['sources'][_DSS_CONFIG['source']]['url']
DSS_SHIFTS_PPM = tuple(float(value) for value in _DSS_CONFIG['shifts_ppm'])
DSS_COUPLINGS_HZ = {(i, j): float(value)
                    for i, row in enumerate(_DSS_CONFIG['couplings_hz'])
                    for j, value in enumerate(row) if j > i and value != 0}
DSS_GROUPS = {key: float(value) for key, value in _DSS_CONFIG['groups'].items()}
MERGE_TOLERANCE_HZ = 1e-7
MINIMUM_INTENSITY_FRACTION = 1e-10
DSS_MODEL_REVISION = hashlib.sha256(json.dumps(dict(
    algorithm='exact-isotropic-spin-half-v1', shifts_ppm=DSS_SHIFTS_PPM,
    couplings_hz=[(i, j, value) for (i, j), value in sorted(DSS_COUPLINGS_HZ.items())],
    groups=DSS_GROUPS, merge_tolerance_hz=MERGE_TOLERANCE_HZ,
    minimum_intensity_fraction=MINIMUM_INTENSITY_FRACTION,
    frequency_convention='signed-raising-operator; nonnegative-output',
), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _coupling_matrix(couplings, n):
    if isinstance(couplings, Mapping):
        matrix = np.zeros((n, n), dtype=float)
        assigned = set()
        for pair, value in couplings.items():
            if len(pair) != 2 or any(not isinstance(i, (int, np.integer)) for i in pair):
                raise ValueError('Coupling keys must be pairs of zero-based spin indices.')
            i, j = pair
            if i == j or not (0 <= i < n and 0 <= j < n):
                raise ValueError('Coupling indices must name two distinct existing spins.')
            canonical = tuple(sorted((i, j)))
            if canonical in assigned:
                raise ValueError('Specify each coupling pair only once.')
            assigned.add(canonical)
            matrix[i, j] = matrix[j, i] = float(value)
    else:
        matrix = np.asarray(couplings, dtype=float)
        if matrix.shape != (n, n):
            raise ValueError('The coupling matrix must have one row and column per spin.')
        if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0):
            raise ValueError('The coupling matrix must be symmetric.')
        if not np.allclose(np.diag(matrix), 0, atol=1e-12, rtol=0):
            raise ValueError('The coupling matrix diagonal must be zero.')
        matrix = matrix.copy()
    if not np.isfinite(matrix).all():
        raise ValueError('All couplings must be finite.')
    return matrix


def _embedded_operator(single, index, count):
    result = np.ones((1, 1), dtype=complex)
    for spin in range(count):
        result = np.kron(result, single if spin == index else np.eye(2))
    return result


def _merge_lines(frequencies, strengths, tolerance):
    order = np.argsort(frequencies)
    frequencies, strengths = frequencies[order], strengths[order]
    merged_frequency = []; merged_strength = []
    start = 0
    while start < len(frequencies):
        end = start + 1
        while end < len(frequencies) and frequencies[end]-frequencies[start] <= tolerance:
            end += 1
        strength = float(np.sum(strengths[start:end]))
        if strength > 0:
            merged_frequency.append(float(np.dot(frequencies[start:end], strengths[start:end])/strength))
            merged_strength.append(strength)
        start = end
    return np.asarray(merged_frequency), np.asarray(merged_strength)


def spin_half_transitions(shifts_ppm, couplings_hz, frequency_mhz):
    """Return exact positive-frequency transition strengths for up to 8 spins.

    Couplings may be a symmetric matrix with zero diagonal or a mapping from
    (i, j) to J in Hz. Intensities are proton-equivalent integrated strengths;
    weights normalize the retained strengths to one. The raising operator gives
    signed rotating-frame frequency differences. This helper returns nonnegative
    frequencies, including zero at the reference; negative-offset strength is
    excluded and recorded rather than incorrectly folded to positive frequency.

    Degenerate lines are merged within 1e-7 Hz before removing lines carrying
    at most 1e-10 of the total strength. Both the discarded fraction and the
    unfiltered merged list are retained to make loss and regional grouping
    auditable. Relative Boltzmann population/receiver-response effects are not
    modeled.
    """
    shifts = np.asarray(shifts_ppm, dtype=float)
    frequency = float(frequency_mhz)
    if shifts.ndim != 1 or not 1 <= len(shifts) <= 8 or not np.isfinite(shifts).all():
        raise ValueError('Provide one to eight finite proton chemical shifts.')
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Spectrometer frequency must be positive and finite in MHz.')
    n = len(shifts); couplings = _coupling_matrix(couplings_hz, n)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)/2
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)/2
    sz = np.diag([.5, -.5]).astype(complex)
    ix = [_embedded_operator(sx, i, n) for i in range(n)]
    iy = [_embedded_operator(sy, i, n) for i in range(n)]
    iz = [_embedded_operator(sz, i, n) for i in range(n)]
    dimension = 2**n
    hamiltonian = np.zeros((dimension, dimension), dtype=complex)
    raising = np.zeros_like(hamiltonian)
    for i in range(n):
        hamiltonian += frequency*shifts[i]*iz[i]
        raising += ix[i]+1j*iy[i]
        for j in range(i):
            hamiltonian += couplings[i, j]*(ix[i]@ix[j] + iy[i]@iy[j] + iz[i]@iz[j])
    energies, vectors = np.linalg.eigh(hamiltonian)
    moments = vectors.conj().T @ raising @ vectors
    strengths = np.abs(moments)**2 / 2**(n-1)
    frequencies = energies[:, None]-energies[None, :]
    nonzero = strengths > 0
    raw_frequency, raw_strength = _merge_lines(frequencies[nonzero], strengths[nonzero],
                                               MERGE_TOLERANCE_HZ)
    raw_total = float(np.sum(raw_strength))
    positive = raw_frequency >= -MERGE_TOLERANCE_HZ
    retained = (raw_strength > MINIMUM_INTENSITY_FRACTION*raw_total) & positive
    kept_frequency = np.maximum(raw_frequency[retained], 0.); kept_strength = raw_strength[retained]
    kept_total = float(np.sum(kept_strength))
    lost = float(np.sum(raw_strength[~retained]))
    negative_area = float(np.sum(raw_strength[~positive]))
    if kept_total <= 0:
        raise ValueError('The spin system has no retained nonnegative-frequency transitions.')
    return dict(frequencies_hz=kept_frequency.tolist(), intensities=kept_strength.tolist(),
                weights=(kept_strength/kept_total).tolist(),
                raw_frequencies_hz=raw_frequency.tolist(), raw_intensities=raw_strength.tolist(),
                raw_total_area_protons=raw_total, retained_total_area_protons=kept_total,
                discarded_area_protons=lost, discarded_fraction=lost/raw_total,
                excluded_negative_area_protons=negative_area,
                excluded_negative_fraction=negative_area/raw_total,
                spin_count=n, frequency_mhz=frequency, hamiltonian_dimension=dimension,
                merge_tolerance_hz=MERGE_TOLERANCE_HZ,
                minimum_intensity_fraction=MINIMUM_INTENSITY_FRACTION,
                algorithm='exact-isotropic-spin-half-v1',
                intensity_convention='Uniform high-temperature excitation; total strength equals spin count.')


@lru_cache(maxsize=32)
def _dss_templates(frequency_mhz):
    transitions = spin_half_transitions(DSS_SHIFTS_PPM, DSS_COUPLINGS_HZ, frequency_mhz)
    centers = np.asarray(list(DSS_GROUPS.values()))
    frequencies = np.asarray(transitions['frequencies_hz'])
    intensities = np.asarray(transitions['intensities'])
    raw_frequency = np.asarray(transitions['raw_frequencies_hz'])
    raw_intensity = np.asarray(transitions['raw_intensities'])
    groups = np.argmin(abs(frequencies[:, None]/frequency_mhz-centers[None, :]), axis=1)
    raw_groups = np.argmin(abs(raw_frequency[:, None]/frequency_mhz-centers[None, :]), axis=1)
    result = {}
    for index, (signal, center) in enumerate(DSS_GROUPS.items()):
        keep = groups == index
        area = float(np.sum(intensities[keep])); raw_area = float(np.sum(raw_intensity[raw_groups == index]))
        result[signal] = dict(center_ppm=center,
            offsets_hz=(frequencies[keep]-center*frequency_mhz).tolist(),
            frequencies_hz=frequencies[keep].tolist(), weights=(intensities[keep]/area).tolist(),
            intensities=intensities[keep].tolist(), raw_area_protons=raw_area,
            retained_area_protons=area, discarded_area_protons=max(0., raw_area-area),
            discarded_fraction=max(0., raw_area-area)/raw_area,
            system_raw_area_protons=transitions['raw_total_area_protons'],
            system_retained_area_protons=transitions['retained_total_area_protons'],
            system_discarded_fraction=transitions['discarded_fraction'],
            nominal_group_protons=2, frequency_mhz=frequency_mhz,
            merge_tolerance_hz=MERGE_TOLERANCE_HZ,
            minimum_intensity_fraction=MINIMUM_INTENSITY_FRACTION,
            algorithm=transitions['algorithm'], source=DSS_SOURCE,
            model_revision=DSS_MODEL_REVISION,
            group_assignment='Nearest published CH2 chemical-shift center; all retained transitions assigned once.')
    return result


def dss_transitions(frequency_mhz, signal_id):
    """Return a frequency-specific DSS sidechain template, safe to modify."""
    frequency = float(frequency_mhz)
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Spectrometer frequency must be positive and finite in MHz.')
    if signal_id not in DSS_GROUPS:
        raise ValueError('Choose a configured DSS sidechain window.')
    return deepcopy(_dss_templates(frequency)[signal_id])
