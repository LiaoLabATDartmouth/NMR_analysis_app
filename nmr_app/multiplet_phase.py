"""Complex multiplet fit with transition-specific, linearly evolving phase.

The model has specified relative line weights, a common Lorentzian linewidth,
and phase evolving across the transitions. It fits both quadratures. The
regular-multiplet branch uses equally spaced lines; the template branch accepts
arbitrary transition offsets and intensities, with one fitted frequency scale.
By default it fits a complex linear baseline simultaneously, preserving the
legacy diagnostic model. An explicitly supplied complex baseline is held fixed.
The inferred area is |A|, the sum of
absorptive transition areas before their fitted phase evolution; it is not the
absolute integral of the measured spectrum. No nominal concentration is used.

A failed fit is returned as rejected diagnostic evidence. No alternate model or
numerical integration is selected automatically. Fixed weights require an
appropriate line model. Any spin-system simulation needed to generate a template
must be performed before calling this fitter.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def phased_multiplet_lineshape(x, center_ppm, width_hz, coupling_hz,
                               frequency_mhz, weights, phase_increment_deg):
    """Unit-area transitions with fixed weights and a linear phase increment."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    offsets = np.arange(len(weights)) - (len(weights) - 1) / 2
    gamma = width_hz / (2 * frequency_mhz)
    lines = 1 / (np.pi * (gamma + 1j * (
        np.asarray(x)[:, None] - center_ppm - offsets * coupling_hz / frequency_mhz)))
    return lines @ (weights * np.exp(1j * np.deg2rad(offsets * phase_increment_deg)))


def phased_template_lineshape(x, center_ppm, width_hz, coupling_scale,
                              frequency_mhz, weights, template_offsets_hz,
                              phase_spacing_hz, phase_increment_deg):
    """Unit-area arbitrary transitions with phase linear in nominal offset.

    The template describes offsets in Hz at the requested spectrometer frequency.
    The fitted scale adjusts those offsets together; it does not change their
    relative intensities. The phase increment is degrees per phase_spacing_hz of
    nominal template offset, not degrees per line index.
    """
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    offsets = np.asarray(template_offsets_hz, dtype=float)
    gamma = width_hz / (2 * frequency_mhz)
    lines = 1 / (np.pi * (gamma + 1j * (
        np.asarray(x)[:, None] - center_ppm - offsets * coupling_scale / frequency_mhz)))
    phases = offsets / phase_spacing_hz * phase_increment_deg
    return lines @ (weights * np.exp(1j * np.deg2rad(phases)))


def fit_multiplet_phase(x, signal, region, frequency_mhz, weights=(1, 2, 1),
                        j_initial_hz=7.0, j_bounds_hz=(5.5, 8.5), center_guess_ppm=None,
                        fixed_baseline=None, template_offsets_hz=None,
                        phase_spacing_hz=None, template_scale_bounds=(.85, 1.15),
                        width_bounds_hz=(.25, 20.), phase_increment_bounds_deg=(-90., 90.),
                        max_center_shift_ppm=.008, resolution_spacing_hz=None,
                        max_complex_relative_residual=.30,
                        min_peak_over_residual_rms=12., max_phase_uncertainty_deg=5.,
                        max_relative_area_uncertainty=.10, max_linewidth_spacing_ratio=.75,
                        boundary_margin_fraction=.005):
    """Fit one specified multiplet, returning model, uncertainty, and QC evidence.

    Conditional covariance assumes independent, equal-variance Gaussian noise in
    the real and imaginary points and a correct lineshape/baseline. Real NMR
    residuals can violate those assumptions; uncertainties are diagnostics, not
    measurement uncertainty budgets. Phase increments default to +/-90 deg,
    excluding long-evolution alias solutions; a boundary solution is rejected.

    fixed_baseline, when provided, must match the original x array and contain
    the real and imaginary background estimates. It is sliced and sorted with
    the spectrum, subtracted once, and never refitted. In this branch covariance
    is conditional on that background; its estimation uncertainty is excluded.

    template_offsets_hz selects an arbitrary transition template. It must have
    one finite offset per positive weight, and phase_spacing_hz must be positive.
    In that branch the third fitted shape parameter is a dimensionless scale
    (initially 1, within template_scale_bounds); j_initial_hz/j_bounds_hz are not
    used. Phase is linear in the nominal transition offsets. A regular multiplet
    is unchanged when template_offsets_hz is omitted.
    """
    # These values are read only after optimization for acceptance decisions;
    # they never alter shape bounds, starting points or the fitted objective.
    from .peak_models import normalize_fit_parameters
    thresholds = normalize_fit_parameters(dict(
        max_complex_relative_residual=max_complex_relative_residual,
        min_peak_over_residual_rms=min_peak_over_residual_rms,
        max_phase_uncertainty_deg=max_phase_uncertainty_deg,
        max_relative_area_uncertainty=max_relative_area_uncertainty,
        max_linewidth_spacing_ratio=max_linewidth_spacing_ratio,
        boundary_margin_fraction=boundary_margin_fraction))
    residual_limit = thresholds['max_complex_relative_residual']
    x = np.asarray(x, dtype=float)
    y = np.asarray(signal, dtype=complex)
    weights = np.asarray(weights, dtype=float)
    template = None if template_offsets_hz is None else np.asarray(template_offsets_hz, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError('A finite, one-dimensional complex spectrum and matching ppm axis are required.')
    fixed = None if fixed_baseline is None else np.asarray(fixed_baseline, dtype=complex)
    if fixed is not None and (fixed.shape != x.shape or not np.all(np.isfinite(fixed))):
        raise ValueError('The fixed complex baseline must be finite and match the original ppm axis.')
    baseline_mode = 'joint_linear' if fixed is None else 'fixed'
    algorithm = 'linear-transition-phase v1' if fixed is None else 'fixed-background-transition-phase v1'
    if (not np.isfinite(frequency_mhz) or frequency_mhz <= 0 or weights.ndim != 1
            or len(weights) < 1 or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError('Frequency and all multiplet weights must be positive.')
    width_bounds = np.asarray(width_bounds_hz, dtype=float)
    if width_bounds.shape != (2,) or not np.isfinite(width_bounds).all() or not 0 < width_bounds[0] < width_bounds[1]:
        raise ValueError('Linewidth bounds must be two increasing positive values.')
    phase_bounds = np.asarray(phase_increment_bounds_deg, dtype=float)
    if (phase_bounds.shape != (2,) or not np.isfinite(phase_bounds).all()
            or not phase_bounds[0] < phase_bounds[1]):
        raise ValueError('Phase increment bounds must be two increasing finite values.')
    if not np.isfinite(max_center_shift_ppm) or max_center_shift_ppm <= 0:
        raise ValueError('Maximum center shift must be positive and finite.')
    if template is not None:
        if template.shape != weights.shape or not np.isfinite(template).all():
            raise ValueError('Template offsets must be finite and match the line weights.')
        if len(template) > 1 and np.ptp(template) <= 0:
            raise ValueError('A multiplet template must contain distinct transition offsets.')
        if phase_spacing_hz is None or not np.isfinite(phase_spacing_hz) or phase_spacing_hz <= 0:
            raise ValueError('A positive phase_spacing_hz is required for a transition template.')
        if resolution_spacing_hz is None:
            resolution_spacing_hz = phase_spacing_hz
        if not np.isfinite(resolution_spacing_hz) or resolution_spacing_hz <= 0:
            raise ValueError('A positive resolution spacing is required for a transition template.')
        bounds = np.asarray(template_scale_bounds, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            raise ValueError('Template scale bounds must be two increasing positive values.')
        algorithm = 'template-transition-phase v1' if fixed is None else 'fixed-background-template-transition-phase v1'
    weights = weights / weights.sum()
    low, high = sorted(float(v) for v in region)
    keep = (x >= low) & (x <= high)
    x, y = x[keep], y[keep]
    if fixed is not None:
        fixed = fixed[keep]
    order = np.argsort(x)
    x, y = x[order], y[order]
    if fixed is not None:
        fixed = fixed[order]
    if len(x) < 40:
        return dict(accepted=False, success=False, reasons=['insufficient_points'],
                    algorithm=algorithm, baseline_mode=baseline_mode,
                    max_complex_relative_residual=residual_limit,
                    fit_parameters=thresholds)
    center = float((low + high) / 2 if center_guess_ppm is None else center_guess_ppm)
    if not low < center < high:
        raise ValueError('Center guess must lie inside the fitting region.')
    half = (high - low) / 2
    z = (x - center) / half
    baseline_columns = np.column_stack([np.ones(len(x)), z])
    corrected = y if fixed is None else y - fixed
    scale = max(float(np.max(np.abs(corrected))), 1e-30)
    ys = corrected / scale
    is_multiplet = len(weights) > 1
    active = [0, 1, 2, 3] if is_multiplet else [0, 1]
    min_width = max(width_bounds[0], float(np.median(np.diff(x))) * frequency_mhz * .4)
    if min_width >= width_bounds[1]:
        raise ValueError('Linewidth bounds do not span the sampled spectral resolution.')
    center_span_hz = min(max_center_shift_ppm, half / 2) * frequency_mhz
    coupling_bounds = j_bounds_hz if template is None else template_scale_bounds
    lower = np.array([-center_span_hz, min_width, coupling_bounds[0], phase_bounds[0]])
    upper = np.array([center_span_hz, width_bounds[1], coupling_bounds[1], phase_bounds[1]])

    def full_parameters(parameters):
        result = np.zeros(4)
        if template is not None:
            result[2] = 1.0
        result[active] = parameters
        return result

    def shape(parameters):
        dc, width, coupling, increment = parameters
        if template is not None:
            return phased_template_lineshape(x, center + dc / frequency_mhz, width,
                coupling, frequency_mhz, weights, template, phase_spacing_hz, increment)
        return phased_multiplet_lineshape(x, center + dc / frequency_mhz, width,
                                         coupling, frequency_mhz, weights, increment)

    def solve(parameters, details=False):
        full = full_parameters(parameters)
        line = shape(full)
        design = np.column_stack([line, baseline_columns]) if fixed is None else line[:, None]
        coefficients = np.linalg.lstsq(design, ys, rcond=None)[0]
        residual = ys - design @ coefficients
        if details:
            return full, line, design, coefficients, residual
        return np.r_[residual.real, residual.imag]

    starts = [(w, inc) for w in (1., 3.) for inc in (-45., 0., 45.)] if is_multiplet else [(1., 0.), (3., 0.)]
    optimizations = []
    for width, increment in starts:
        initial = np.array([0., max(width, min_width * 1.1),
                            j_initial_hz if template is None else 1., increment])[active]
        initial = np.clip(initial, lower[active] + 1e-8, upper[active] - 1e-8)
        result = least_squares(solve, initial, bounds=(lower[active], upper[active]),
                               jac='3-point', x_scale='jac', ftol=1e-11, xtol=1e-11,
                               gtol=1e-11, max_nfev=600)
        optimizations.append(result)
    result = min(optimizations, key=lambda r: np.dot(r.fun, r.fun))
    parameters, line, design, coefficients, residual = solve(result.x, True)
    dc, width, coupling, increment = parameters
    fitted_signal = coefficients[0] * line
    norm = max(float(np.linalg.norm(fitted_signal)), 1e-30)
    relative_residual = float(np.linalg.norm(residual) / norm)
    residual_rms = float(np.sqrt(np.mean(np.abs(residual) ** 2)))
    snr = float(np.max(np.abs(fitted_signal)) / max(residual_rms, 1e-30))

    # Full local covariance includes the variable-projection dependence on shape.
    # A fixed background adds no fitted parameters and contributes no covariance.
    shape_scale = max(float(np.max(np.abs(line))), 1e-30)
    normalized_a = coefficients[0] * shape_scale
    columns = []
    steps = np.array([1e-4, 1e-4, 1e-4, 1e-3])
    for index in active:
        plus, minus = parameters.copy(), parameters.copy()
        plus[index] += steps[index]
        minus[index] -= steps[index]
        derivative = normalized_a * (shape(plus) - shape(minus)) / (2 * steps[index] * shape_scale)
        columns.append(derivative)
    linear_columns = (line / shape_scale, np.ones(len(x)), z) if fixed is None else (line / shape_scale,)
    for column in linear_columns:
        columns.extend([column, 1j * column])
    complex_jacobian = np.column_stack(columns)
    jacobian = np.r_[complex_jacobian.real, complex_jacobian.imag]
    _, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1e-10))
    parameter_count = jacobian.shape[1]
    dof = max(2 * len(x) - parameter_count, 1)
    variance = float(np.sum(np.abs(residual) ** 2) / dof)
    inverse = (vt.T * np.where(singular > singular[0] * 1e-10, 1 / np.maximum(singular, 1e-30) ** 2, 0)) @ vt
    covariance = inverse * variance
    a_index = len(active)
    a_abs = max(float(abs(normalized_a)), 1e-30)
    area_gradient = np.array([normalized_a.real, normalized_a.imag]) / a_abs
    phase_gradient = np.array([-normalized_a.imag, normalized_a.real]) / a_abs ** 2 * 180 / np.pi
    acov = covariance[a_index:a_index + 2, a_index:a_index + 2]
    area = float(abs(coefficients[0]) * scale)
    area_se = float(np.sqrt(max(float(area_gradient @ acov @ area_gradient), 0)) / shape_scale * scale)
    phase_se = float(np.sqrt(max(float(phase_gradient @ acov @ phase_gradient), 0)))
    increment_se = float(np.sqrt(max(float(covariance[3, 3]), 0))) if is_multiplet else 0.
    offsets = (np.arange(len(weights)) - (len(weights) - 1) / 2
               if template is None else template / phase_spacing_hz)
    effective_coupling = coupling if template is None else phase_spacing_hz * coupling
    positions_hz = offsets * coupling if template is None else template * coupling
    phase = float(np.angle(coefficients[0], deg=True))
    parameter_names = ('center_ppm', 'width_hz',
                       'coupling_scale' if template is not None else 'j_hz', 'phase_increment_deg')
    boundary_margins = {parameter_names[index]:float(min(result.x[k]-lower[index],
        upper[index]-result.x[k])/(upper[index]-lower[index])) for k,index in enumerate(active)}
    boundary_parameters = [name for name,margin in boundary_margins.items()
                           if margin < thresholds['boundary_margin_fraction']]
    phase_uncertainty = max(phase_se, increment_se)
    relative_area_uncertainty = area_se / max(area, 1e-30)
    reasons = []
    if not result.success:
        reasons.append('optimizer_failed')
    if rank < parameter_count:
        reasons.append('parameters_not_identifiable')
    if relative_residual > residual_limit:
        label = '0p30' if residual_limit == .30 else format(residual_limit, '.12g').replace('.', 'p')
        reasons.append('complex_residual_above_' + label)
    if snr < thresholds['min_peak_over_residual_rms']:
        label = format(thresholds['min_peak_over_residual_rms'], '.12g').replace('.', 'p')
        reasons.append('peak_over_residual_rms_below_' + label)
    if phase_uncertainty > thresholds['max_phase_uncertainty_deg']:
        label = format(thresholds['max_phase_uncertainty_deg'], '.12g').replace('.', 'p')
        reasons.append('phase_uncertainty_above_' + label + '_deg')
    if relative_area_uncertainty > thresholds['max_relative_area_uncertainty']:
        label = format(100*thresholds['max_relative_area_uncertainty'], '.12g').replace('.', 'p')
        reasons.append('relative_area_uncertainty_above_' + label + '_percent')
    if boundary_parameters:
        reasons.append('parameter_at_search_boundary')
    resolution_spacing = coupling if template is None else resolution_spacing_hz * coupling
    linewidth_spacing_ratio = float(width/resolution_spacing) if is_multiplet else None
    if is_multiplet and linewidth_spacing_ratio > thresholds['max_linewidth_spacing_ratio']:
        reasons.append('multiplet_not_sufficiently_resolved')
    if (center + (dc + min(positions_hz)) / frequency_mhz <= low
            or center + (dc + max(positions_hz)) / frequency_mhz >= high):
        reasons.append('multiplet_not_contained_in_window')
    background = baseline_columns @ coefficients[1:] * scale if fixed is None else fixed
    model = design @ coefficients * scale
    if fixed is not None:
        model = model + fixed
    uncertainty = 'Local covariance; independent Gaussian quadrature noise and correct model. Not an accuracy estimate.'
    if fixed is not None:
        uncertainty += ' Conditional on the fixed baseline; baseline-estimation uncertainty is excluded.'
    output = dict(algorithm=algorithm, baseline_mode=baseline_mode, accepted=not reasons, success=bool(result.success),
                reasons=reasons, center_ppm=float(center + dc / frequency_mhz), width_hz=float(width),
                j_hz=float(coupling) if template is None else None, phase_deg=phase, phase_increment_deg=float(increment),
                effective_evolution_ms=float(increment / (360 * effective_coupling) * 1000) if is_multiplet else None,
                line_phases_deg=(phase + offsets * increment).tolist(), line_weights=weights.tolist(),
                area=area, area_se_conditional=area_se, relative_area_se_conditional=float(relative_area_uncertainty),
                phase_se_deg_conditional=phase_se, phase_increment_se_deg_conditional=increment_se,
                phase_uncertainty_deg=float(phase_uncertainty),
                complex_relative_residual=relative_residual, peak_over_residual_rms=snr,
                max_complex_relative_residual=residual_limit,
                fit_parameters=thresholds, linewidth_spacing_ratio=linewidth_spacing_ratio,
                boundary_margin_fractions=boundary_margins,
                minimum_boundary_margin_fraction=min(boundary_margins.values()),
                boundary_parameters=boundary_parameters,
                jacobian_rank=rank, fitted_parameter_count=parameter_count,
                uncertainty_assumption=uncertainty,
                x=x.tolist(), real_observed=y.real.tolist(), imag_observed=y.imag.tolist(),
                real_model=model.real.tolist(),
                imag_model=model.imag.tolist(),
                real_baseline=background.real.tolist(),
                imag_baseline=background.imag.tolist())
    if template is not None:
        output.update(coupling_scale=float(coupling), phase_basis='frequency_offset',
                      template_offsets_hz=template.tolist(), phase_spacing_hz=float(phase_spacing_hz),
                      resolution_spacing_hz=float(resolution_spacing_hz))
    return output
