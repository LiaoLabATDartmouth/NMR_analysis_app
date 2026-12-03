"""Reference-driven phase estimation using complex absorptive/dispersive lineshapes.

Residual water is deliberately excluded from phase estimation. A complex local
baseline is fitted simultaneously, so a solvent pedestal is not treated as a
phase error. Two separated accepted anchors are needed to identify a phase ramp.
No entropy optimizer, silent algorithm switch, or magnitude integration is used.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import find_peaks


def complex_lineshape(x, center, width_hz, j_hz, frequency, weights):
    weights=np.asarray(weights,dtype=float);weights/=weights.sum()
    offsets=(np.arange(len(weights))-(len(weights)-1)/2)*j_hz/frequency
    gamma=width_hz/(2*frequency)
    return sum(w/(np.pi*(gamma+1j*(x-center-off))) for off,w in zip(offsets,weights))


def complex_anchor(x,y,region,frequency,weights=(1,),j_hz=0,j_bounds=(0,0)):
    mask=(x>=region[0])&(x<=region[1]);xx=x[mask];yy=y[mask]
    if len(xx)<20:
        return dict(accepted=False,reason="Insufficient points in the phase anchor.")
    n=max(3,len(xx)//8)
    left=np.median(yy[:n].real)+1j*np.median(yy[:n].imag)
    right=np.median(yy[-n:].real)+1j*np.median(yy[-n:].imag)
    provisional=yy-np.linspace(left,right,len(yy))
    peaks,_=find_peaks(abs(provisional),distance=3)
    if not len(peaks):
        return dict(accepted=False,reason="No resolved feature in the phase anchor.")
    peaks=peaks[np.argsort(abs(provisional[peaks]))[-3:]]
    offsets=(np.arange(len(weights))-(len(weights)-1)/2)*j_hz/frequency
    centers=np.unique([xx[k]-offset for k in peaks for offset in offsets])
    # Fit a local window; wide solvent ripples must not swamp the reference fit.
    half=max(abs(offsets))+.025
    fits=[]
    for initial_center in centers:
        local=abs(xx-initial_center)<=half
        local_x,local_y=xx[local],yy[local]
        if len(local_x)<20 or initial_center<xx[0]+max(abs(offsets)) or initial_center>xx[-1]-max(abs(offsets)):
            continue
        scale=max(float(abs(local_y).max()),1e-30)
        scaled=local_y/scale
        z=(local_x-initial_center)/half
        def solve(params,details=False):
            center,width,coupling=params
            shape=complex_lineshape(local_x,center,width,coupling,frequency,weights)
            design=np.column_stack([shape,np.ones(len(z)),z])
            coefficients=np.linalg.lstsq(design,scaled,rcond=None)[0]
            fitted=design@coefficients
            residual=scaled-fitted
            if details:
                return coefficients,shape*coefficients[0],residual,design
            return float(np.mean(abs(residual)**2))
        min_width=max(.25,np.median(np.diff(x))*frequency*.4)
        bounds=[(initial_center-.006,initial_center+.006),(min_width,20),j_bounds if len(weights)>1 else (0,0)]
        result=minimize(solve,[initial_center,2,j_hz],method="Nelder-Mead",bounds=bounds,
                        options={"maxiter":350,"xatol":1e-8,"fatol":1e-13})
        coefficients,signal,residual,design=solve(result.x,True)
        relative_residual=float(np.linalg.norm(residual)/max(np.linalg.norm(signal),1e-30))
        noise=float(np.sqrt(np.mean(abs(residual)**2)))
        snr=float(abs(signal).max()/max(noise,1e-30))
        covariance=np.linalg.pinv(design.conj().T@design)*np.sum(abs(residual)**2)/max(len(z)-6,1)
        phase_se=float(np.degrees(np.sqrt(max(float(covariance[0,0].real),0)/2)/max(abs(coefficients[0]),1e-30)))
        accepted=bool(result.success and relative_residual<=.30 and snr>=12 and result.x[1]<18 and phase_se<=5)
        reason="accepted" if accepted else "Complex lineshape, residual, S/N or phase uncertainty failed the anchor criteria."
        fits.append(dict(accepted=accepted,reason=reason,center_ppm=float(result.x[0]),width_hz=float(result.x[1]),
                         j_hz=float(result.x[2]),phase_deg=float(np.angle(coefficients[0],deg=True)),
                         phase_se_deg=phase_se,relative_residual=relative_residual,snr=snr,
                         area=float(abs(coefficients[0])*scale),fit_window=[float(local_x[0]),float(local_x[-1])]))
    if not fits:
        return dict(accepted=False,reason="No complete phase anchor could be fitted.")
    return min(fits,key=lambda r:(not r["accepted"],r["relative_residual"]))


def reference_phase(ppm,signal,frequency):
    """Return the phased spectrum and evidence; underdetermination is explicit."""
    order=np.argsort(ppm);x=np.asarray(ppm)[order];y=np.asarray(signal)[order]
    tsp=complex_anchor(x,y,(-.15,.15),frequency)
    anchors=[dict(name="tsp",**tsp)]
    shift=tsp.get("center_ppm",0) if tsp["accepted"] else 0
    targets=[("ethanol_ch3",(1.06,1.28),(1,2,1),7,(5.5,8.5)),
             ("ethanol_ch2",(3.48,3.82),(1,3,3,1),7,(5.5,8.5)),
             ("ammonium_triplet",(6.65,7.45),(1,1,1),52.4,(43,61))]
    for name,region,weights,j,jbounds in targets:
        anchors.append(dict(name=name,**complex_anchor(x,y,(region[0]+shift,region[1]+shift),frequency,weights,j,jbounds)))
    # The exchangeable ammonium resonance is a diagnostic, not a reference for
    # the global phase of nonexchangeable TSP/ethanol in a suppression experiment.
    accepted=[a for a in anchors if a["accepted"] and a["name"]!="ammonium_triplet"]
    evidence=dict(algorithm="complex-reference phase v1",digital_filter="full fractional GRPDLY",
                  water_used=False,anchors=anchors,phase0_at_tsp_deg=None,phase_slope_deg_per_ppm=None,
                  supported_range_ppm=None,status="undetermined",reason="TSP phase anchor did not pass its fit checks.")
    if not tsp["accepted"]:
        return signal.copy(),evidence
    origin=tsp["center_ppm"]
    reference=tsp["phase_deg"]
    if len(accepted)<2:
        # Display the measured zero-order correction, explicitly without a slope.
        # This is an incomplete estimate, not a substitute automatic solution.
        evidence.update(status="zero_order_only",phase0_at_tsp_deg=reference,
                        reason="Only one accepted phase anchor; first-order phase is not identifiable.")
        return signal*np.exp(-1j*np.deg2rad(reference)),evidence
    positions=np.array([a["center_ppm"]-origin for a in accepted])
    angles=np.array([reference+(a["phase_deg"]-reference+180)%360-180 for a in accepted])
    # A 1-degree floor avoids treating a high-S/N but imperfect lineshape as exact.
    uncertainty=np.array([max(a["phase_se_deg"],1) for a in accepted])
    matrix=np.column_stack([np.ones(len(positions)),positions])
    coefficients=np.linalg.lstsq(matrix/uncertainty[:,None],angles/uncertainty,rcond=None)[0]
    residual=angles-matrix@coefficients
    span=float(np.ptp(positions))
    evidence.update(phase0_at_tsp_deg=float(coefficients[0]),phase_slope_deg_per_ppm=float(coefficients[1]),
                    anchor_phase_residual_deg=residual.tolist(),
                    supported_range_ppm=[float(min(positions)+origin),float(max(positions)+origin)])
    if span<1 or max(abs(residual))>12:
        evidence.update(status="inconsistent",reason="Phase anchors do not support one linear correction; inspect phase manually.")
        return signal.copy(),evidence
    evidence.update(status="identified",reason="Separated complex lineshape anchors support a linear phase correction.")
    phase=coefficients[0]+coefficients[1]*(np.asarray(ppm)-origin)
    return signal*np.exp(-1j*np.deg2rad(phase)),evidence
