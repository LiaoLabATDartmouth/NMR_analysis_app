"""Explicit smoothing baselines with convergence checking; no substitutions."""
import numpy as np
from pybaselines import Baseline

class BaselineError(ValueError): pass


def baseline_parameters(method, lam=1e6, p=.01):
    if method not in ('asls','airpls'): return {}
    lam=float(lam)
    if not np.isfinite(lam) or not 1<=lam<=1e12: raise BaselineError('Baseline smoothing λ must be between 1 and 1e12.')
    result={'lam':lam}
    if method=='asls':
        p=float(p)
        if not np.isfinite(p) or not 0<p<.5: raise BaselineError('AsLS asymmetry p must be between 0 and 0.5.')
        result['p']=p
    return result


def smooth_baseline(x,y,method,parameters=None):
    params=baseline_parameters(method,**(parameters or {}))
    values=np.asarray(y,float);scale=max(float(np.max(abs(values))),1e-30)
    try:
        fitted,details=getattr(Baseline(x_data=x,check_finite=True),method)(values/scale,**params,max_iter=100,tol=1e-3)
    except Exception as error: raise BaselineError(str(error)) from error
    history=details.get('tol_history',[])
    if not len(history) or not np.isfinite(history[-1]) or history[-1]>1e-3 or not np.isfinite(fitted).all():
        raise BaselineError(f'{method} did not converge; area withheld.')
    return fitted*scale
