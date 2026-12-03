"""Bounded, explicit alternatives to reference phasing. No algorithm fallback.

ACME uses nmrglue's Chen et al. objective on acquired -0.2..4.4 and 5..10 ppm
segments, with residual water excluded. Peak-minima uses the same implementation
around the strongest magnitude feature in those segments, estimating P0 only.
One feature does not establish a global slope. ACME estimates P0 and P1, with
P0 at 0 ppm and P1 bounds ±18 deg/ppm (= ±180 deg across 10 ppm). Both use one
deterministic bounded global optimizer; their objective values differ.
"""
import numpy as np
from scipy.optimize import differential_evolution
from nmrglue.process.proc_autophase import _ps_peak_minima_score
from .data import robust_noise


def automatic_phase(spectrum, method):
    if method not in ('acme','peak_minima'): raise ValueError('Unknown automatic phase objective.')
    x=spectrum.ppm;z=spectrum.signal
    segments=[]
    for low,high in ((-.2,4.4),(5.,10.)):
        mask=(x>=low)&(x<=high)&np.isfinite(z)
        xx,yy=x[mask],z[mask]
        if len(xx)>=30: segments.append((xx,yy))
    if not segments: raise ValueError('No acquired signal in the automatic phase windows.')
    scale=max(float(abs(yy).max()) for xx,yy in segments)
    noise=max(robust_noise(z.real),robust_noise(z.imag),1e-30)
    if scale<12*noise: raise ValueError('Automatic phasing requires a resolved signal above noise.')
    segments=[(xx,yy/scale) for xx,yy in segments]
    selected_peak=None
    if method=='peak_minima':
        xx,yy=max(segments,key=lambda v:float(abs(v[1]).max()))
        center=int(abs(yy).argmax());dx=float(np.median(np.diff(xx)))
        selected_peak=float(xx[center])
        half=max(6,int(.06/dx));start=max(0,center-half*2);stop=min(len(xx),center+half*2+1)
        xx,yy=xx[start:stop],yy[start:stop]
        segments=[(xx,yy)]
        width=min(half,max(3,len(xx)//4))
    def objective(angles):
        p0=angles[0];p1=angles[1] if method=='acme' else 0.
        scores=[];real_segments=[]
        for xx,yy in segments:
            rotated=yy*np.exp(-1j*np.deg2rad(p0+p1*xx))
            if max(rotated.real)<=1e-12: return 1e12
            if method=='acme':
                real_segments.append(rotated.real)
                continue
            else:
                peak=int(rotated.real.argmax())
                if peak<width or peak+width>=len(rotated): return 1e12
                score=_ps_peak_minima_score((0,0),rotated,width)
            if not np.isfinite(score): return 1e12
            scores.append(float(score))
        if method=='acme':
            # Chen/nmrglue entropy + negative-intensity penalty, evaluated once
            # over all included points. Do not equal-weight near-empty segments
            # or take derivatives across the excluded water gap.
            values=np.concatenate(real_segments)
            derivative=np.concatenate([abs(np.diff(r))/2 for r in real_segments])
            total=derivative.sum()
            if total<=0: return 1e12
            probabilities=derivative[derivative>0]/total
            entropy=-np.sum(probabilities*np.log(probabilities))
            penalty=1000*np.sum(np.minimum(values,0)**2)
            return float((entropy+penalty)/len(values)/np.max(values))
        return float(np.mean(scores))
    bounds=[(-180,180),(-18,18)] if method=='acme' else [(-180,180)]
    fit=differential_evolution(objective,bounds,rng=np.random.default_rng(20261202),
                               maxiter=180,popsize=12,tol=1e-6,atol=1e-10,polish=True)
    if not fit.success or not np.isfinite(fit.fun) or fit.fun>=1e11:
        raise ValueError(f'{method} optimization did not converge; no phase correction applied.')
    p0=float(fit.x[0]);p1=float(fit.x[1]) if method=='acme' else 0.
    return p0,p1,dict(objective=method,value=float(fit.fun),converged=True,
                     at_bound=bool(abs(p0)>179.5 or abs(p1)>17.95),
                     phase0_bounds=[-180,180],phase1_bounds=[-18,18] if method=='acme' else [0,0],
                     selected_peak_ppm=selected_peak,estimated_parameters=['P0','P1'] if method=='acme' else ['P0'])
