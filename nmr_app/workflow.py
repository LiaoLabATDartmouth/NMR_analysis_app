from __future__ import annotations

import csv
import importlib.metadata
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .analysis import suggest, measure, automatic_window
from .data import Study, finite_number, fingerprint, sha256
from .quantification import area_response, calibration_rule, ethanol_rule, quantify


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def versions():
    return {name: importlib.metadata.version(name) for name in ("nmrglue", "numpy", "scipy", "lmfit", "dash", "plotly")}


def best_candidate(candidates, signal_id):
    return next((c for c in candidates if c["signal_id"] == signal_id), None)


def build_calibration(study, signal_id="ammonium_triplet", method="integration", mode="processed"):
    analyte = "ammonium" if signal_id.startswith("ammonium") else "ethanol"
    points, audit = [], []
    for sid, sample in study.samples.items():
        if study.batch_for(sid)["standard_analyte"] != analyte:
            continue
        row = dict(sample_id=sid, concentration_mM=finite_number(sample["standard_concentration_mM"]),
                   response=None, candidate_status="not_found", included=False, reason="", measurement_id=None)
        try:
            spectrum = study.load(sid, mode)
            candidate = best_candidate(suggest(spectrum, analyte), signal_id)
            if candidate is None:
                raise ValueError("No candidate in the expected region.")
            row["candidate_status"] = candidate["status"]
            m = measure(spectrum, signal_id, automatic_window(candidate, method, calibration_standard=True), area_method=method)
            row["measurement_id"] = m["measurement_id"]
            _, _, row["response"] = area_response(m, method)
            if candidate["status"] != "likely":
                raise ValueError("Multiplet pattern is weak; standard requires manual review.")
            if method != "transition_fit" and any(f in m["flags"] for f in ("negative_lobes_or_baseline", "tsp_negative_lobes_or_baseline", "signal_at_window_edge", "tsp_signal_at_window_edge")):
                raise ValueError("Phase, baseline or window needs review.")
            row["included"] = True
            points.append({k: row[k] for k in ("sample_id", "concentration_mM", "response", "measurement_id")})
        except Exception as error:
            row["reason"] = str(error)
        audit.append(row)
    rule = None
    try:
        rule = calibration_rule(points, signal_id, method, f"Study {analyte} standards · {mode}")
        rule["preparation_context"] = "Standard pH and final-tube pH unmeasured; transfer to sample matrix/pH is unvalidated."
    except ValueError:
        pass
    return rule, audit


def save_review(study, measurement, result, reviewer, decision, note):
    if decision not in ("reviewed", "rejected") or not reviewer.strip():
        raise ValueError("Enter the reviewer name and a review decision.")
    if result and result["measurement_id"] != measurement["measurement_id"]:
        raise ValueError("The quantification is stale; calculate again before saving.")
    for relative, digest in measurement["processing"]["file_sha256"].items():
        if sha256(study.path(relative)) != digest:
            raise ValueError("Source data changed; reload the app before saving.")
    now = datetime.now(timezone.utc)
    record = dict(created_utc=now.isoformat(), reviewer=reviewer.strip(), review_status=decision,
                  note=note or "", sample=study.samples[measurement["sample_id"]], measurement=measurement,
                  quantification=result, software_versions=versions())
    filename = now.strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:10] + ".json"
    path = study.root / "outputs" / "targeted_nmr" / "reviews" / filename
    write_json(path, record)
    return path


def run_batch(study, output, mode="processed", method="integration", progress=print, analyte="both"):
    if analyte not in ("both", "ethanol", "ammonium"):
        raise ValueError("Choose ethanol, ammonium or both.")
    targets = [(a,s) for a,s in (("ethanol","ethanol_ch3"),("ammonium","ammonium_triplet")) if analyte == "both" or a == analyte]
    output = Path(output).resolve()
    protected = [study.root / "data", study.root / "backup", study.root / "pipeline"]
    if output == study.root or any(output.is_relative_to(p) for p in protected):
        raise ValueError("Save analysis to an outputs directory outside data, backup and pipeline.")
    output.mkdir(parents=True, exist_ok=True)
    rules, calibration_audits = {}, {}
    for _, signal_id in targets:
        rule, audit = build_calibration(study, signal_id, method, mode)
        calibration_audits[signal_id] = audit
        write_csv(output / (signal_id + "_calibration_points.csv"), audit)
        if rule:
            write_json(output / (signal_id + "_calibration_rule.json"), rule)
            rules[signal_id] = rule
    if analyte in ("both", "ethanol"):
        rules["ethanol_ch3_equation"] = ethanol_rule("ethanol_ch3", method)
        write_json(output / "ethanol_equation_rule.json", rules["ethanol_ch3_equation"])
    rows, records = [], []
    for index, (sid, sample) in enumerate(study.samples.items(), 1):
        progress(f"[{index}/{len(study.samples)}] {sid}")
        try:
            spectrum = study.load(sid, mode)
            load_error = None
        except Exception as error:
            load_error = str(error)
        for target_analyte, signal_id in targets:
            row = dict(sample_id=sid, batch_id=study.experiments[sid]["batch_id"], analyte=target_analyte,
                       signal_id=signal_id, status="not_quantified", review_status="unreviewed",
                       area_method=method,
                       validation_status="provisional", candidate_status="not_found", center_ppm=None,
                       window_low_ppm=None, window_high_ppm=None, area=None, tsp_area=None, ratio=None,
                       tube_mM=None, after_ph_mM=None, before_ph_mM=None,
                       standard_concentration_mM=sample["standard_concentration_mM"] if study.batch_for(sid)["standard_analyte"] == target_analyte else "",
                       recovery_percent=None, source_mode=None, flags="", notes=sample["notes"], error="")
            record = dict(sample=sample, candidates=[], measurement=None, quantification=None)
            try:
                if load_error:
                    raise ValueError(load_error)
                row["source_mode"] = spectrum.processing["source_mode"]
                candidates = suggest(spectrum, target_analyte)
                record["candidates"] = candidates
                candidate = best_candidate(candidates, signal_id)
                if candidate is None:
                    row["status"] = "no_candidate"
                    raise ValueError("No candidate in the expected window; absence is not a zero concentration.")
                window = automatic_window(candidate, method, sample["sample_type"] == "calibration_standard")
                row.update(candidate_status=candidate["status"], center_ppm=candidate["center_ppm"],
                           window_low_ppm=window[0], window_high_ppm=window[1])
                measurement = measure(spectrum, signal_id, window, area_method=method)
                record["measurement"] = measurement
                row["flags"] = "; ".join(measurement["flags"] + spectrum.warnings)
                try:
                    row["area"], row["tsp_area"], row["ratio"] = area_response(measurement, method)
                except ValueError:
                    if method != "transition_fit":
                        row["area"] = measurement["target"]["area"]; row["tsp_area"] = measurement["tsp"]["area"]
                    raise
                if candidate["status"] != "likely":
                    row["status"] = "needs_peak_review"
                    raise ValueError("Weak multiplet assignment; automatic concentration withheld.")
                if method != "transition_fit" and any(f in measurement["flags"] for f in ("negative_lobes_or_baseline", "tsp_negative_lobes_or_baseline", "signal_at_window_edge", "tsp_signal_at_window_edge")):
                    row["status"] = "needs_spectral_review"
                    raise ValueError("Phase, baseline or window needs review before automatic quantification.")
                rule = rules.get("ethanol_ch3_equation" if target_analyte == "ethanol" else signal_id)
                if rule is None:
                    row["status"] = "calibration_unavailable"
                    raise ValueError("Fewer than three acceptable standards; build or load a reviewed calibration.")
                result = quantify(measurement, rule, study.settings["nmr_preparation"]["final_tsp_concentration_mM"],
                                  sample, study.settings, use_nominal=False)
                record["quantification"] = result
                row.update(status="provisional_estimate", **{k: result[k] for k in ("tube_mM", "after_ph_mM", "before_ph_mM")})
                row["flags"] = "; ".join(result["flags"] + spectrum.warnings)
                row["notes"] = "; ".join(result["dilution_notes"])
                known = finite_number(row["standard_concentration_mM"])
                if known:
                    row["recovery_percent"] = result["tube_mM"] / known * 100
            except Exception as error:
                row["error"] = str(error)
            if row["batch_id"] in study.settings.get("batch_quality_notes", {}):
                row["flags"] += "; possible_overloading_reported_unverified"
            record["summary"] = row
            rows.append(row); records.append(record)
            write_json(output / "records" / f"{sid}__{target_analyte}.json", record)
    write_csv(output / "results.csv", rows)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), acquisition_count=len(study.samples),
                    result_count=len(rows), mode=mode, area_method=method, analyte=analyte, software_versions=versions(),
                    status_counts=dict(Counter(r["status"] for r in rows)), review_status="unreviewed",
                    code_sha256={str(p.relative_to(study.root)): sha256(p) for p in (study.root / "pipeline" / "nmr_app").glob("*.py")},
                    metadata_sha256={name: sha256(study.data_root / name) for name in
                                     ("metadata.csv", "experiments.csv", "acquisition_parameters.csv", "study_settings.json", "batches.csv")},
                    limitations=study.settings["unresolved_for_analysis"],
                    output_basis="Final NMR-tube mM; sample after-pH mM uses 5× dilution. No nominal starting-volume correction in this run.")
    write_json(output / "run_manifest.json", manifest)
    return manifest, rows
