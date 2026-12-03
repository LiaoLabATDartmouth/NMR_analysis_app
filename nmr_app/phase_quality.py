"""Method-neutral diagnostics on fixed reference windows, not a validated ranking.

Anchor selection and shape fits come from the uncorrected complex spectrum.
Rotation does not change which windows are scored. Reference phase error is an
in-sample consistency check for reference phasing, not independent validation.
Imaginary intensity is NOT a phase error: correct complex spectra have dispersion.
"""
import numpy as np
from scipy.integrate import trapezoid
from .data import fingerprint

METHOD_LABELS={'reference':'Reference anchors','tsp':'TSP only','acme':'ACME',
               'peak_minima':'Peak minima (zero-order)','manual':'Manual'}


def phase_quality(original, p0=0., p1=0.):
    evidence=original.processing.get('phase_evidence',{})
    shift=original.processing.get('tsp_reference_shift_ppm',0.)
    rows=[]; excluded=[]
    for a in evidence.get('anchors',[]):
        if a.get('name')=='ammonium_triplet': continue  # exchange/pulse dependent
        if not a.get('accepted'):
            excluded.append(a.get('name','unknown')); continue
        center=a['center_ppm']-shift
        error=float((a['phase_deg']-p0-p1*center+180)%360-180)
        lo,hi=np.asarray(a['fit_window'])-shift
        mask=(original.ppm>=lo)&(original.ppm<=hi)
        x=original.ppm[mask];z=original.signal[mask]
        # One fixed complex edge background, rotated with each trial phase.
        n=max(2,len(x)//8)
        edge=np.r_[np.arange(n),np.arange(len(x)-n,len(x))]
        design=np.column_stack([np.ones(len(x)),x-center])
        base=design@np.linalg.lstsq(design[edge],z[edge],rcond=None)[0]
        y=((z-base)*np.exp(-1j*np.deg2rad(p0+p1*x))).real
        total=trapezoid(abs(y),x=x)
        neg=float(100*trapezoid(np.maximum(-y,0),x=x)/total) if total>0 else None
        rows.append(dict(name=a['name'],center_ppm=float(center),window=[float(lo),float(hi)],
                         phase_error_deg=error,phase_se_deg=a['phase_se_deg'],
                         negative_area_percent=neg,relative_fit_residual=a['relative_residual']))
    rms=float(np.sqrt(np.mean([r['phase_error_deg']**2 for r in rows]))) if rows else None
    neg=[r['negative_area_percent'] for r in rows if r['negative_area_percent'] is not None]
    return dict(reference_phase_error_deg=rms,negative_area_percent=float(np.mean(neg)) if neg else None,
                windows=rows,excluded=excluded,window_count=len(rows),
                comparison_id=fingerprint(dict(source=original.source_hash,windows=[(r['name'],r['window']) for r in rows])),
                scope='Reference-window diagnostic; not independent validation.',
                coverage='One window: first-order phase is not assessed.' if len(rows)==1 else '')
