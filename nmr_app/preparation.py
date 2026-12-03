"""Explicit phase-only preparation and local baseline display helpers.

Phase anchors fit nuisance background terms internally, but stage 2 never
subtracts a baseline from the displayed spectrum. Baseline subtraction and
quantitative peak measurement are separate stage-4 operations.
"""
from __future__ import annotations
import numpy as np
from .data import fingerprint


def phase_algorithm(settings):
    return 'peak-minima-zero-order-v1' if settings['method']=='peak_minima' else 'explicit-phase-stage-v1'


def baseline_ready(item):
    """Baseline display availability is separate from peak/area availability."""
    return bool(item.get('stage')=='area' and item.get('part') and
                item.get('failure_kind')!='baseline' and
                item.get('baseline_ready',item.get('detected',False)))


def correction_trace(part):
    """Common-phase, local-baseline display; transition areas remain model-based."""
    if part.get('baseline_fixed'):
        return dict(x=np.asarray(part['x']),phased=np.asarray(part['observed']),
                    baseline=np.asarray(part['baseline']),corrected=np.asarray(part['corrected']),
                    accepted=True)
    model = part.get("transition_fit")
    if model and "x" in model:
        x = np.asarray(model["x"])
        y = np.asarray(model["real_observed"]) + 1j*np.asarray(model["imag_observed"])
        base = np.asarray(model["real_baseline"]) + 1j*np.asarray(model["imag_baseline"])
        rotation = np.exp(-1j*np.deg2rad(model["phase_deg"]))
        return dict(x=x, phased=(y*rotation).real, baseline=(base*rotation).real,
                    corrected=((y-base)*rotation).real, accepted=model["accepted"])
    baseline = part.get("fit_baseline") if part.get("fit_baseline") is not None else part["baseline"]
    quality = part.get("fit_quality") or {}
    accepted = bool(part.get("phase_evidence", {}).get("accepted")) and not any(
        f in part.get("flags", []) for f in ("poor_multiplet_fit", "negative_lobes_or_baseline"))
    return dict(x=np.asarray(part["x"]), phased=np.asarray(part["observed"]),
                baseline=np.asarray(baseline), corrected=np.asarray(part["observed"])-baseline,
                accepted=accepted and quality.get("success", True))


def phase_settings(method='reference', phase0=0, phase1=0, pivot=0):
    if method not in ('reference','tsp','manual','acme','peak_minima'):
        raise ValueError('Choose a supported phase method.')
    if method!='manual': return dict(method=method,phase0=0.,phase1=0.)
    p0,p1,origin=float(phase0),float(phase1),float(pivot)
    if not np.isfinite([p0,p1,origin]).all() or abs(p0)>360 or abs(p1)>180:
        raise ValueError('Use a finite pivot, P0 within ±360°, and P1 within ±180°/ppm.')
    return dict(method=method,phase0=p0,phase1=p1,pivot=origin)


def prepare_phase(study, sample_id, method='reference', phase0=0, phase1=0, pivot=0):
    """Stage 2: rotate the complex spectrum only; do not subtract a baseline.

    Baseline nuisance terms used to estimate phase anchors are not subtracted
    from the spectrum. Failed automatic estimation never switches methods.
    """
    from copy import deepcopy
    from dataclasses import replace
    settings=phase_settings(method,phase0,phase1,pivot)
    original=study.load(sample_id,'raw',apply_reference_phase=False)
    evidence=deepcopy(original.processing['phase_evidence'])
    optimizer=None
    # Pivots use the displayed, TSP-referenced ppm coordinates. Automatic
    # methods already express P0 at 0 ppm and retain their existing settings.
    origin=settings.get('pivot',0.)
    if method=='reference':
        if evidence['status']!='identified':
            raise ValueError('Automatic reference phase is not established. '+evidence['reason']+
                             ' Select TSP-only or manual phasing explicitly if appropriate.')
        phased=study.load(sample_id,'raw')
        p0,p1=evidence['phase0_at_tsp_deg'],evidence['phase_slope_deg_per_ppm']
    else:
        if method=='tsp':
            anchor=evidence['anchors'][0]
            if not anchor['accepted']: raise ValueError('TSP phase anchor failed; no correction applied.')
            p0,p1=anchor['phase_deg'],0.
        elif method in ('acme','peak_minima'):
            from .automatic_phase import automatic_phase
            p0,p1,optimizer=automatic_phase(original,method)
        else: p0,p1=settings['phase0'],settings['phase1']
        phased=replace(original,signal=original.signal*np.exp(-1j*np.deg2rad(p0+p1*(original.ppm-origin))))
    processing=deepcopy(phased.processing)
    processing['review_phase']=dict(**settings,applied_phase0=p0,applied_phase1=p1,pivot_ppm=origin)
    from .phase_quality import phase_quality
    # The quality evaluator's intercept is always at displayed 0 ppm.
    quality=phase_quality(original,p0-p1*origin,p1)
    processing['review_phase']['optimizer']=optimizer
    processing['phase_quality']=quality
    token=fingerprint(dict(source=original.source_hash,phase=settings,algorithm=phase_algorithm(settings)))
    phased=replace(phased,processing=processing,source_hash=token)
    return dict(original=original,phased=phased,regions={},preparation_id=token,
                settings=settings,phase_evidence=evidence,quality=quality,
                phase_summary=f'Phase applied: P0 {p0:.2f}°; P1 {p1:.3f}°/ppm (pivot {origin:g} ppm).')
