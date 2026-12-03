from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from lmfit import Model
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, savgol_filter

from .data import Spectrum, fingerprint, robust_noise
from .phasing import complex_anchor
from .multiplet_phase import fit_multiplet_phase
from .peak_models import (SIGNALS, supports_transition_fit, transition_fit_support_reason,
                          fit_registered_peak)


def background(x, y, mode="linear", parameters=None):
    if mode in ('asls','airpls'):
        from .baselines import smooth_baseline
        return smooth_baseline(x,y,mode,parameters)
    if mode == "none":
        return np.zeros_like(y)
    n = max(2, int(len(x) * .12))
    left, right = np.median(y[:n]), np.median(y[-n:])
    if mode == "constant":
        return np.full_like(y, (left + right) / 2)
    if mode != "linear":
        raise ValueError("Unknown baseline mode.")
    return left + (right - left) * (x - np.mean(x[:n])) / (np.mean(x[-n:]) - np.mean(x[:n]))


def multiplet(x, area, center, j_hz, width_hz, offset, slope, frequency, weights):
    weights = np.asarray(weights, float)
    weights /= weights.sum()
    positions = center + (np.arange(len(weights)) - (len(weights) - 1) / 2) * j_hz / frequency
    halfwidth = width_hz / (2 * frequency)
    y = np.zeros_like(x, dtype=float)
    for weight, position in zip(weights, positions):
        y += area * weight * halfwidth / (np.pi * ((x - position) ** 2 + halfwidth**2))
    return y + offset + slope * (x - center)


def suggest(spectrum: Spectrum, analyte: str):
    """Heuristic candidates, never calibrated identification probabilities."""
    if analyte not in {s["analyte"] for s in SIGNALS.values() if s["analyte"] != "tsp"}:
        raise ValueError("Unsupported target compound.")
    results = []
    noise = robust_noise(spectrum.real)
    dx = float(np.median(np.diff(spectrum.ppm)))
    for signal_id, spec in SIGNALS.items():
        if spec["analyte"] != analyte or spec.get('model_kind') in ('spin_system_template', 'empirical_transition_template', 'unconfigured'):
            continue
        mask = (spectrum.ppm >= spec["region"][0]) & (spectrum.ppm <= spec["region"][1])
        x, y = spectrum.ppm[mask], spectrum.real[mask]
        if len(x) < 12:
            continue
        corrected = y - background(x, y)
        smooth = savgol_filter(corrected, 5, 2)
        peaks, properties = find_peaks(smooth, prominence=max(noise * 3, np.max(smooth) * .015), distance=2)
        if not len(peaks) or np.max(smooth) < noise * 4:
            continue
        offsets = np.arange(len(spec["weights"])) - (len(spec["weights"]) - 1) / 2
        trials = []
        for peak in peaks:
            for offset in offsets:
                center = x[peak] - offset * spec["j"] / spectrum.frequency_mhz
                if not spec["region"][0] + .01 < center < spec["region"][1] - .01:
                    continue
                for coupling in [spec["j"] * .96, spec["j"], spec["j"] * 1.04]:
                    positions = center + offsets * coupling / spectrum.frequency_mhz
                    if positions[0] < x[0] or positions[-1] > x[-1]:
                        continue
                    distances = np.array([np.min(abs(x[peaks] - pos)) for pos in positions])
                    matched = int(np.sum(distances < max(2 * dx, 2.2 / spectrum.frequency_mhz)))
                    halfwindow = max(abs(offsets)) * coupling / spectrum.frequency_mhz + .018
                    fitmask = abs(x - center) < halfwindow
                    yy = corrected[fitmask]
                    for width in [1.0, 2.5, 5.0, 10.0]:
                        template = multiplet(x[fitmask], 1, center, coupling, width, 0, 0,
                                             spectrum.frequency_mhz, spec["weights"])
                        norm = np.linalg.norm(template) * np.linalg.norm(yy)
                        correlation = float(np.dot(template, yy) / norm) if norm > 0 else 0
                        snr = float(np.max(yy) / noise)
                        score = .5 * max(0, correlation) + .35 * matched / len(offsets) + .15 * min(snr / 30, 1)
                        trials.append((score, correlation, matched, snr, center, coupling, width, halfwindow))
        if not trials:
            continue
        ranked = sorted(trials, reverse=True)
        accepted_centers = []
        for score, corr, matched, snr, center, coupling, width, halfwindow in ranked:
            if any(abs(center - prior) < .035 for prior in accepted_centers):
                continue
            accepted_centers.append(center)
            halfwindow = max(halfwindow, max(abs(offsets)) * coupling / spectrum.frequency_mhz + 4 * width / spectrum.frequency_mhz)
            likely = corr >= .75 and matched == len(offsets) and snr >= 8
            status = "likely" if likely else "weak candidate"
            results.append(dict(id=f"{signal_id}:{len(accepted_centers)}", signal_id=signal_id,
                                analyte=analyte, label=spec["label"], center_ppm=float(center),
                                window=[float(center - halfwindow), float(center + halfwindow)],
                                score=round(float(score) * 100, 1), correlation=round(corr, 3),
                                matched_lines=matched, expected_lines=len(offsets), snr=round(snr, 1),
                                status=status, j_hz=float(coupling), sample_id=spectrum.sample_id,
                                spectrum_hash=spectrum.source_hash))
            if len(accepted_centers) == 2:
                break
    return sorted(results, key=lambda r: (r["status"] == "likely", r["score"]), reverse=True)


def integrate(spectrum, signal_id, window, baseline="linear", fit=True, baseline_parameters=None,
              baseline_values=None):
    if signal_id not in SIGNALS:
        raise ValueError("Unknown target signal.")
    if fit and SIGNALS[signal_id].get('model_kind') in ('spin_system_template', 'empirical_transition_template', 'unconfigured'):
        raise ValueError('Transition-template areas use the separate fixed-baseline fitting workflow.')
    low, high = sorted(map(float, window))
    if not np.isfinite([low, high]).all() or low == high or high - low > 2:
        raise ValueError("Choose a finite integration window narrower than 2 ppm.")
    mask = (spectrum.ppm >= low) & (spectrum.ppm <= high)
    x, y = spectrum.ppm[mask], spectrum.real[mask]
    if len(x) < 8:
        raise ValueError("The integration window contains too few spectral points.")
    if fit and baseline in ('asls','airpls'):
        raise ValueError('Smoothing baselines require explicit direct integration.')
    if baseline_values is not None:
        if fit:
            raise ValueError('A supplied baseline must be held fixed; use the separate area fitting stage.')
        base = np.asarray(baseline_values, dtype=float).copy()
        if base.shape != y.shape or not np.isfinite(base).all():
            raise ValueError('The supplied baseline must be finite and match the selected window.')
    else:
        base = background(x, y, baseline, baseline_parameters)
    corrected = y - base
    noise = robust_noise(spectrum.real)
    area = float(trapezoid(corrected, x=x))
    snr = float(max(np.max(corrected), 0) / noise)
    spec = SIGNALS[signal_id]
    flags = []
    if snr < 5:
        flags.append("low_signal_to_noise")
    if area <= 0:
        flags.append("nonpositive_integral")
    if np.min(corrected) < -.25 * max(np.max(corrected), noise):
        flags.append("negative_lobes_or_baseline")
    edge = max(abs(np.mean(corrected[:3])), abs(np.mean(corrected[-3:])))
    if edge > .1 * max(np.max(corrected), noise):
        flags.append("signal_at_window_edge")
    output = dict(signal_id=signal_id, window=[low, high], baseline_mode=baseline, area=area,
                  snr=snr, flags=flags, x=x.tolist(), observed=y.tolist(), baseline=base.tolist(),
                  corrected=corrected.tolist(), fit_area=None, fit_area_stderr=None, fit=None,
                  fit_baseline=None, residual=None, fit_quality=None)
    if fit and area > 0 and snr >= 3:
        scale = max(np.max(np.abs(y)), 1e-20)
        frequency = spectrum.frequency_mhz
        weights = spec["weights"]
        def model_func(x, area, center, j_hz, width_hz, offset, slope):
            return multiplet(x, area, center, j_hz, width_hz, offset, slope, frequency, weights)
        model = Model(model_func)
        params = model.make_params(area=max(area / scale, 1e-10), center=(low + high) / 2,
                                   j_hz=spec["j"], width_hz=2, offset=float(np.median(base) / scale), slope=0)
        params["area"].set(min=0)
        outer = (len(weights) - 1) / 2 * spec["j"] / frequency
        if high - low > 2 * outer + .002:
            params["center"].set(min=low + outer, max=high - outer)
        else:
            params["center"].set(min=low, max=high)
            flags.append("window_may_cut_multiplet")
        params["width_hz"].set(min=max(np.median(np.diff(x)) * frequency * .4, .1), max=40)
        if len(weights) == 1:
            params["j_hz"].set(vary=False)
        else:
            params["j_hz"].set(min=spec["j_bounds"][0], max=spec["j_bounds"][1])
        if baseline == "none":
            params["offset"].set(value=0, vary=False); params["slope"].set(value=0, vary=False)
        elif baseline == "constant":
            params["slope"].set(vary=False)
        result = model.fit(y / scale, params, x=x, max_nfev=700)
        values = result.best_values
        fitted = result.best_fit * scale
        fitted_base = (values["offset"] + values["slope"] * (x - values["center"])) * scale
        residual = y - fitted
        normalized_rmse = float(np.sqrt(np.mean(residual**2)) / max(np.ptp(y), noise))
        output.update(fit_area=float(values["area"] * scale),
                      fit_area_stderr=None if result.params["area"].stderr is None else float(result.params["area"].stderr * scale),
                      fit=fitted.tolist(), fit_baseline=fitted_base.tolist(), residual=residual.tolist(),
                      fit_quality=dict(success=bool(result.success), normalized_rmse=normalized_rmse,
                                       center_ppm=float(values["center"]), j_hz=float(values["j_hz"]),
                                       width_hz=float(values["width_hz"])))
        if not result.success or normalized_rmse > .12:
            flags.append("poor_multiplet_fit")
        if values["width_hz"] > 20:
            flags.append("broad_signal")
    return output


def automatic_window(candidate, area_method=None, calibration_standard=False):
    """The transition model uses explicit wider windows; manual bounds are untouched."""
    if area_method != "transition_fit":
        return candidate["window"]
    signal_id = candidate["signal_id"]
    if not supports_transition_fit(signal_id):
        raise ValueError(transition_fit_support_reason(signal_id))
    recipe = SIGNALS[signal_id].get("transition_window")
    if recipe is None:
        return candidate['window']
    expected, half = recipe["center_ppm"], recipe["half_width_ppm"]
    center = expected if calibration_standard else candidate["center_ppm"]
    return [center-half, center+half]


def _measure_transition(spectrum, signal_id, window, baseline, tsp_window, local_phase):
    if not supports_transition_fit(signal_id):
        raise ValueError(transition_fit_support_reason(signal_id))
    if baseline != "linear" or not local_phase:
        raise ValueError("Transition-phase fitting jointly estimates line phases and a complex linear baseline. Select local phase and linear baseline.")
    parts = {}; flags = []
    for name, sid, bounds in (("target", signal_id, window), ("tsp", "tsp", tsp_window)):
        spec = SIGNALS[sid]
        part = integrate(spectrum, sid, bounds, baseline, fit=False)
        model = fit_registered_peak(spectrum.ppm, spectrum.signal, sorted(bounds),
                                    spectrum.frequency_mhz, sid)
        # Preserve observed quadratures and show the fitted complex model. There
        # is no per-region rotation or alternate area method after a failed fit.
        part["transition_fit"] = model
        part["transition_area"] = model.get("area") if model["accepted"] else None
        part["phase_evidence"] = {k:v for k,v in model.items() if k not in
            ("x", "real_observed", "imag_observed", "real_model", "imag_model", "real_baseline", "imag_baseline")}
        part["flags"] = ["display_integral_" + f for f in part["flags"]]
        if "real_model" in model:
            part.update(fit=model["real_model"], fit_baseline=model["real_baseline"],
                        residual=(np.array(model["real_observed"])-np.array(model["real_model"])).tolist(),
                        imaginary_observed=model["imag_observed"], imaginary_fit=model["imag_model"],
                        fit_quality={"success":model["success"],"accepted":model["accepted"],
                                     "complex_relative_residual":model["complex_relative_residual"]})
        if not model["accepted"]:
            flags.append("transition_fit_"+name+"_rejected")
        parts[name] = part
    overflow = spectrum.processing.get("adc_overflow_log")
    if overflow and overflow["overflow_events"] > 0:
        flags.append("adc_overflow_recorded")
    flags.append("transition_phase_model_absolute_accuracy_unvalidated")
    payload = dict(sample_id=spectrum.sample_id, signal_id=signal_id, analyte=SIGNALS[signal_id]["analyte"],
                   target=parts["target"], tsp=parts["tsp"], flags=flags,
                   area_method="transition_fit", phase_method="linear_transition_phase",
                   spectrum_hash=spectrum.source_hash, source=spectrum.source,
                   processing=spectrum.processing, processing_warnings=spectrum.warnings)
    payload["measurement_id"] = fingerprint(payload)
    return payload


def measure(spectrum, signal_id, window, baseline="linear", tsp_window=(-.04, .04), local_phase=True, area_method=None):
    if area_method == "transition_fit":
        return _measure_transition(spectrum, signal_id, window, baseline, tsp_window, local_phase)
    parts={}
    phase_flags=[]
    for name,sid,bounds in (("target",signal_id,window),("tsp","tsp",tsp_window)):
        spec=SIGNALS[sid]
        if local_phase:
            anchor=complex_anchor(spectrum.ppm,spectrum.signal,sorted(bounds),spectrum.frequency_mhz,
                                  spec["weights"],spec["j"],spec["j_bounds"])
            if anchor["accepted"]:
                adjusted=Spectrum(spectrum.sample_id,spectrum.ppm,
                                  spectrum.signal*np.exp(-1j*np.deg2rad(anchor["phase_deg"])),
                                  spectrum.frequency_mhz,spectrum.source,spectrum.source_hash)
            else:
                adjusted=spectrum
                phase_flags.append("automatic_phase_"+name+"_unresolved")
        else:
            adjusted=spectrum
            anchor={"accepted":False,"reason":"Manual phase selected; operator review is required."}
            phase_flags.append("automatic_phase_manual_review_required")
        parts[name]=integrate(adjusted,sid,bounds,baseline)
        parts[name]["phase_evidence"]=anchor
        parts[name]["unadjusted_observed"]=spectrum.real[(spectrum.ppm>=min(bounds))&(spectrum.ppm<=max(bounds))].tolist()
    analyte,tsp=parts["target"],parts["tsp"]
    flags = list(analyte["flags"]) + ["tsp_" + flag for flag in tsp["flags"]]
    if tsp["snr"] < 10:
        flags.append("tsp_reference_unreliable")
    flags+=phase_flags
    overflow=spectrum.processing.get("adc_overflow_log")
    if overflow and overflow["overflow_events"]>0:
        flags.append("adc_overflow_recorded")
    if analyte["area"]>0 and tsp["area"]>0 and analyte["fit_area"] and tsp["fit_area"]:
        integral_ratio=analyte["area"]/tsp["area"]
        fitted_ratio=analyte["fit_area"]/tsp["fit_area"]
        if abs(fitted_ratio/integral_ratio-1)>.15:
            flags.append("integration_and_fit_disagree_over_15_percent")
    payload = dict(sample_id=spectrum.sample_id, signal_id=signal_id,
                   analyte=SIGNALS[signal_id]["analyte"], target=analyte, tsp=tsp,
                   flags=list(dict.fromkeys(flags)), spectrum_hash=spectrum.source_hash,
                   source=spectrum.source, processing=spectrum.processing,
                   processing_warnings=spectrum.warnings)
    payload["phase_method"]="local_complex_lineshape" if local_phase else "manual"
    payload["measurement_id"] = fingerprint(payload)
    return payload
