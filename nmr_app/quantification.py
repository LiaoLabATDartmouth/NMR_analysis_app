"""Explicit, serializable concentration rules. Never execute imported Python code."""
from __future__ import annotations

import ast
import math
import operator
import numpy as np

from .analysis import SIGNALS
from .data import finite_number, fingerprint
from .peak_models import supports_transition_fit, transition_fit_support_reason

VARIABLES = {"area", "tsp_area", "tsp_mM", "n_protons", "tsp_protons", "ratio"}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Pow: operator.pow}
FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs}


def equation_value(expression, variables):
    if not isinstance(expression, str) or len(expression) > 1000:
        raise ValueError("Equation must contain at most 1,000 characters.")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 120:
        raise ValueError("Equation is too complex.")
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.Name) and node.id in VARIABLES and node.id in variables:
            value = float(variables[node.id])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Equation exponent must be between -12 and 12.")
            value = OPERATORS[type(node.op)](left, right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords:
            value = FUNCTIONS[node.func.id](visit(node.args[0]))
        else:
            raise ValueError("Only arithmetic, named area variables, sqrt, log, exp and abs are allowed.")
        if isinstance(value, complex) or not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError("Equation returned an invalid or excessive value.")
        return value
    try:
        return float(visit(tree))
    except (ZeroDivisionError, OverflowError, TypeError) as error:
        raise ValueError("Equation could not be evaluated: " + str(error)) from error


def ethanol_rule(signal_id="ethanol_ch3", area_method="integration"):
    if signal_id not in ("ethanol_ch3", "ethanol_ch2"):
        raise ValueError("Choose an ethanol signal for the ethanol rule.")
    return dict(schema_version=1, name="Ethanol / TSP proton ratio", kind="equation",
                analyte="ethanol", signal_id=signal_id, area_method=area_method,
                equation="(area/n_protons)/(tsp_area/tsp_protons)*tsp_mM",
                output_unit="mM", concentration_basis="final_nmr_tube")


def calibration_rule(points, signal_id, area_method="integration", name="TSP-normalized calibration", force_zero=False):
    if area_method not in ("integration", "fit", "transition_fit"):
        raise ValueError("Unknown area method.")
    if area_method == "transition_fit" and not supports_transition_fit(signal_id):
        raise ValueError(transition_fit_support_reason(signal_id))
    if signal_id not in SIGNALS or signal_id == "tsp":
        raise ValueError("Choose a target signal.")
    clean = []
    for point in points:
        x, y = finite_number(point.get("concentration_mM")), finite_number(point.get("response"))
        if x is None or y is None or x < 0 or y < 0:
            raise ValueError("Calibration concentrations and responses must be finite and nonnegative.")
        clean.append({**point, "concentration_mM": x, "response": y})
    if len(clean) < 3 or len({p["concentration_mM"] for p in clean}) < 3:
        raise ValueError("At least three distinct calibration concentrations are required.")
    x = np.array([p["concentration_mM"] for p in clean]); y = np.array([p["response"] for p in clean])
    if force_zero:
        slope, intercept = float(x @ y / (x @ x)), 0.0
    else:
        slope, intercept = map(float, np.polyfit(x, y, 1))
    if slope <= 0:
        raise ValueError("Calibration slope must be positive.")
    prediction = slope * x + intercept
    total = np.sum((y - np.mean(y))**2)
    r_squared = float(1 - np.sum((y - prediction)**2) / total) if total else 0.0
    for point, predicted in zip(clean, prediction):
        recovered = (point["response"] - intercept) / slope
        point.update(predicted_response=float(predicted), recovered_mM=float(recovered),
                     recovery_percent=None if point["concentration_mM"] == 0 else float(100 * recovered / point["concentration_mM"]))
    return dict(schema_version=1, name=name, kind="calibration", analyte=SIGNALS[signal_id]["analyte"],
                signal_id=signal_id, area_method=area_method, output_unit="mM", concentration_basis="final_nmr_tube",
                response="area/tsp_area", points=clean, force_zero=bool(force_zero), slope=slope,
                intercept=intercept, r_squared=r_squared, range_mM=[float(x.min()), float(x.max())],
                validation_status="provisional", allow_extrapolation=False)


def validate_rule(rule):
    if not isinstance(rule, dict) or rule.get("schema_version") != 1:
        raise ValueError("Expected a version 1 rule JSON object.")
    signal = SIGNALS.get(rule.get("signal_id"))
    if not signal or rule.get("signal_id") == "tsp" or rule.get("analyte") != signal["analyte"]:
        raise ValueError("Rule compound and signal must match.")
    if rule.get("area_method") not in ("integration", "fit", "transition_fit"):
        raise ValueError("Rule area_method must be integration, fit or transition_fit.")
    if rule.get("area_method") == "transition_fit" and not supports_transition_fit(rule.get('signal_id')):
        raise ValueError(transition_fit_support_reason(rule.get('signal_id')))
    if rule.get("output_unit") != "mM" or rule.get("concentration_basis") != "final_nmr_tube":
        raise ValueError("Rules must return final NMR-tube concentration in mM.")
    if rule.get("kind") == "equation":
        if rule.get('analyte')=='ammonium':
            raise ValueError('Ammonium requires a calibration rule.')
        equation_value(rule.get("equation"), dict(area=1, tsp_area=1, tsp_mM=.0397,
                                                n_protons=signal["protons"], tsp_protons=9, ratio=1))
        return dict(rule)
    if rule.get("kind") == "calibration":
        # Refit the supplied points; do not trust imported coefficients or claimed validation.
        result = calibration_rule(rule.get("points", []), rule["signal_id"], rule["area_method"],
                                  rule.get("name", "Imported calibration"), rule.get("force_zero", False))
        result["allow_extrapolation"] = rule.get("allow_extrapolation") is True
        if "preparation_context" in rule:
            result["preparation_context"] = rule["preparation_context"]
        if "processing_context" in rule:
            result["processing_context"] = rule["processing_context"]
        # Catalog reference choices are provenance. Refit imported/built points
        # as before without discarding the explicit reference identity.
        for key in ("reference_signal_id", "reference_measurement_signal_id", "reference_mM",
                    "reference_protons", "catalog_version", "catalog_source", "catalog_definition_hash"):
            if key in rule:
                result[key] = rule[key]
        return result
    raise ValueError("Rule kind must be equation or calibration.")


def area_response(measurement, method, phase_reviewed=False):
    if method not in ("integration", "fit", "transition_fit"):
        raise ValueError("Unknown area method.")
    if measurement.get("area_method") == "transition_fit" and method != "transition_fit":
        raise ValueError("Measurement and rule area methods differ; remeasure using the chosen method.")
    if "adc_overflow_recorded" in measurement["flags"]:
        raise ValueError("Bruker recorded ADC overflows in this acquisition. Peak review cannot restore lost receiver information; concentration is withheld.")
    if any(measurement[part].get('baseline_fit',{}).get('accepted') is False for part in ('target','tsp')):
        raise ValueError('Joint peak/baseline estimation failed its checks; area and concentration are withheld.')
    if method == "transition_fit":
        if measurement.get("area_method") != method or not supports_transition_fit(measurement.get('signal_id')):
            raise ValueError("A matching configured transition-phase measurement is required.")
        for part in ("target", "tsp"):
            model = measurement[part].get("transition_fit")
            if not model or not model.get("accepted"):
                raise ValueError("Transition-phase " + part + " fit failed its checks; concentration is withheld. Manual review cannot override a failed model.")
        area = finite_number(measurement["target"].get("transition_area"))
        tsp = finite_number(measurement["tsp"].get("transition_area"))
        if area is None or tsp is None or area <= 0 or tsp <= 0:
            raise ValueError("Positive accepted transition and reference areas are required.")
        return area, tsp, area / tsp
    if not phase_reviewed and any(f.startswith("automatic_phase_") or f=="target_outside_phase_anchor_range" for f in measurement["flags"]):
        raise ValueError("Automatic phase is not established for this target; inspect and explicitly review the phase before quantification.")
    key = "area" if method == "integration" else "fit_area"
    area = finite_number(measurement["target"].get(key))
    tsp = finite_number(measurement["tsp"].get(key))
    if area is None or tsp is None or area <= 0 or tsp <= 0:
        raise ValueError("Positive target and TSP areas are required; missing signals are not zero concentrations.")
    if measurement["target"]["snr"] < 5 or measurement["tsp"]["snr"] < 10:
        raise ValueError("Target or TSP signal is too weak for automatic quantification.")
    if method == "fit":
        for part in ("target", "tsp"):
            quality = measurement[part].get("fit_quality")
            if (not quality or not quality["success"] or quality.get('accepted') is False or
                    quality["normalized_rmse"] > quality.get('max_real_normalized_rmse', .12)):
                raise ValueError("Multiplet fit needs review; use a corrected window or direct integration.")
    return area, tsp, area / tsp


def dilution_values(tube_mM, sample, settings, use_nominal=False):
    if sample["sample_type"] == "calibration_standard":
        return dict(after_ph_mM=None, before_ph_mM=None, dilution_factor=None, dilution_notes=[])
    prep = settings.get("nmr_preparation", {})
    aliquot = finite_number(prep.get("sample_aliquot_ul"))
    mixture = finite_number(prep.get("d2o_tsp_mix_volume_ul"))
    if aliquot is None or mixture is None:
        notes = ["Preparation volumes unknown; only the final NMR-tube concentration is available."]
        if sample.get("notes"):
            notes.append(sample["notes"])
        return dict(after_ph_mM=None, before_ph_mM=None, dilution_factor=None, dilution_notes=notes)
    if aliquot <= 0 or mixture < 0:
        raise ValueError("Sample aliquot must be positive and added preparation volume nonnegative.")
    factor = (aliquot + mixture) / aliquot
    after = tube_mM * factor
    added = finite_number(sample.get("ph_adjustment_volume_ul"))
    notes = []
    before = None
    if added == 0:
        before = after
    elif added is None:
        notes.append("pH-adjustment volume unknown; original concentration unavailable.")
    elif use_nominal:
        nominal = settings["ph_adjustment"]["nominal_starting_volume"]
        start = nominal["pooled_P_ul" if sample["replicate_label"] == "P" else "replicate_A_B_C_ul"]
        before = after * (start + added) / start
        notes.append("Original concentration uses protocol-nominal starting volume; historical volume unverified.")
    else:
        notes.append("Original concentration requires a starting volume; nominal correction was not selected.")
    if sample.get("notes"):
        notes.append(sample["notes"])
    return dict(after_ph_mM=after, before_ph_mM=before, dilution_factor=factor, dilution_notes=notes)


def quantify(measurement, rule, tsp_mM, sample, settings, use_nominal=False, phase_reviewed=False):
    rule = validate_rule(rule)
    if rule["signal_id"] != measurement["signal_id"]:
        raise ValueError("Rule signal does not match the selected measurement.")
    if rule.get("processing_context") is not None and rule["processing_context"] != measurement.get("review_processing"):
        raise ValueError("Rule processing settings do not match this measurement. Rebuild or reload the rule.")
    tsp_mM = finite_number(tsp_mM)
    if rule["kind"] == "equation":
        if tsp_mM is None or tsp_mM <= 0:
            raise ValueError("Enter a positive reference concentration in mM.")
        if rule.get("catalog_source") == "fixed_equation" and tsp_mM != rule.get("reference_mM"):
            raise ValueError("Reference concentration differs from the selected peak rule.")
    elif tsp_mM is not None and tsp_mM <= 0:
        raise ValueError("Reference concentration must be positive when provided.")
    area, tsp_area, ratio = area_response(measurement, rule["area_method"], phase_reviewed)
    flags = list(measurement["flags"])
    if rule["kind"] == "equation":
        concentration = equation_value(rule["equation"], dict(area=area, tsp_area=tsp_area, tsp_mM=tsp_mM,
                                      n_protons=SIGNALS[measurement["signal_id"]]["protons"], tsp_protons=9, ratio=ratio))
    else:
        concentration = (ratio - rule["intercept"]) / rule["slope"]
        lower, upper = rule["range_mM"]
        if concentration < lower - 1e-9 or concentration > upper + 1e-9:
            if not rule.get("allow_extrapolation"):
                raise ValueError(f"Response is outside the calibration range ({lower:g}–{upper:g} mM); concentration withheld.")
            flags.append("calibration_extrapolation")
        if rule["r_squared"] < .98:
            flags.append("calibration_linearity_requires_review")
    if concentration < 0 or not math.isfinite(concentration):
        raise ValueError("Rule returned a negative or non-finite concentration.")
    if measurement["analyte"] == "ammonium":
        flags.append("ammonium_pH_exchange_and_pulse_response_not_validated")
    result = dict(tube_mM=float(concentration), ratio=ratio, area=area, tsp_area=tsp_area,
                  tsp_mM=tsp_mM, area_method=rule["area_method"], measurement_id=measurement["measurement_id"],
                  reference_signal_id=rule.get("reference_signal_id", "tsp"),
                  reference_mM=tsp_mM if rule["kind"] == "equation" else None,
                  reference_concentration_used=rule["kind"] == "equation",
                  rule=rule, rule_hash=fingerprint(rule), validation_status="provisional", review_status="unreviewed",
                  flags=flags, **dilution_values(concentration, sample, settings, use_nominal))
    result["phase_reviewed_by_operator"] = bool(phase_reviewed)
    return result
