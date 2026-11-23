#!/usr/bin/env python3
"""Independent Audit Script for Phase 2.8 Pilot Run.

Independently inspects artifacts in a run directory and verifies:
1. Code commit and git working-tree cleanliness.
2. Rwandan window boundaries, usable audio, sample consistency, and padding.
3. Zero-duration and empty intersection guards in alignment.
4. Taxonomy integrity (Bee-eaters, environmental whitelist, unassigned handling).
5. Acoustic scene consistency and candidate evidence preservation.
6. Independent recalculation of evaluator metrics directly from automated_annotations.csv:
   - Unique total intervals.
   - Valid intervals.
   - Insufficient-audio intervals.
   - Inference-failure intervals.
   - Assigned and unassigned valid intervals.
   - Assignment coverage and abstention rate.
   - Verification against evaluation_report.json.
7. Effective threshold provenance matching RuleEngine.
"""

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Tuple

ALLOWED_TAXONOMY_CLASSES = {
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
    "environment_sounds",
    "",  # unassigned
}


def audit_pilot_run(run_dir: str, expected_commit: str = None) -> Tuple[bool, Dict]:
    run_dir = os.path.abspath(run_dir)
    print(f"=== INDEPENDENT AUDIT OF PILOT RUN: {run_dir} ===")
    results = {
        "run_dir": run_dir,
        "is_valid": True,
        "checks": {},
        "errors": [],
        "independently_calculated_metrics": {},
    }

    def fail(check_name: str, msg: str):
        results["is_valid"] = False
        results["errors"].append(f"[{check_name}] {msg}")
        if check_name not in results["checks"]:
            results["checks"][check_name] = {"passed": False, "status": "failed", "messages": []}
        results["checks"][check_name]["passed"] = False
        results["checks"][check_name]["status"] = "failed"
        results["checks"][check_name]["messages"].append(msg)
        print(f"  FAILED: [{check_name}] {msg}")

    def pass_check(check_name: str, msg: str):
        if check_name not in results["checks"]:
            results["checks"][check_name] = {"passed": True, "status": "passed", "messages": []}
        results["checks"][check_name]["messages"].append(msg)
        print(f"  PASSED: [{check_name}] {msg}")

    def not_exercised(check_name: str, msg: str):
        if check_name not in results["checks"]:
            results["checks"][check_name] = {"passed": None, "status": "not_exercised", "messages": []}
        results["checks"][check_name]["status"] = "not_exercised"
        results["checks"][check_name]["messages"].append(msg)
        print(f"  NOT EXERCISED: [{check_name}] {msg}")

    # 1. Check artifact existence
    inv_path = os.path.join(run_dir, "inventory", "inventory.csv")
    r_path = os.path.join(run_dir, "rwandan", "rwandan_model_predictions.csv")
    b_path = os.path.join(run_dir, "birdnet", "birdnet_predictions.csv")
    c_path = os.path.join(run_dir, "comparison", "model_comparison.csv")
    a_path = os.path.join(run_dir, "final", "automated_annotations.csv")
    eval_path = os.path.join(run_dir, "final", "evaluation_report.json")
    val_path = os.path.join(run_dir, "final", "validation_report.json")

    for p in [inv_path, r_path, b_path, c_path, a_path, eval_path, val_path]:
        if not os.path.exists(p):
            fail("artifacts_exist", f"Missing artifact: {p}")
            return False, results
    pass_check("artifacts_exist", "All 7 required pipeline artifact files exist.")

    # 2. Check evaluation report and git provenance
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    prov = eval_report.get("provenance", {})
    recorded_commit = prov.get("code_commit", "")
    is_clean = prov.get("git_working_tree_clean", False)
    dirty_files = prov.get("dirty_files", [])

    if expected_commit:
        if recorded_commit != expected_commit:
            fail("git_provenance", f"Recorded commit {recorded_commit} does not match expected {expected_commit}")
        else:
            pass_check("git_provenance", f"Recorded code commit matches expected implementation commit: {recorded_commit}")
    else:
        if not recorded_commit or recorded_commit == "unknown":
            fail("git_provenance", "Recorded code commit is unknown or missing")
        else:
            pass_check("git_provenance", f"Recorded code commit present: {recorded_commit}")

    if not is_clean:
        fail("git_provenance", f"Working tree was NOT clean when pilot executed! Dirty files: {dirty_files}")
    else:
        pass_check("git_provenance", "Working tree was confirmed clean when pilot executed.")

    # 3. Check effective threshold provenance
    thresh = prov.get("threshold_values", {})
    expected_thresh = {
        "agreement_target_threshold": 0.40,
        "strong_agreement_threshold": 0.70,
        "single_model_target_threshold": 0.70,
        "environment_sound_threshold": 0.40,
        "both_models_target_threshold": 0.40,
    }
    for k, expected_v in expected_thresh.items():
        actual_v = thresh.get(k)
        if actual_v is None or abs(actual_v - expected_v) > 1e-5:
            fail("threshold_provenance", f"Threshold {k}: expected {expected_v}, got {actual_v}")
        else:
            pass_check("threshold_provenance", f"Threshold {k} matches canonical value: {actual_v}")

    # Held out protection status
    held_out = eval_report.get("held_out_test_protection", {})
    if held_out.get("status") != "strictly_protected":
        fail("held_out_protection", f"Held out protection status is {held_out.get('status')}")
    elif held_out.get("rules_or_thresholds_tuned_on_held_out_test") != "not_verifiable_from_run_artifacts":
        fail("held_out_protection", "Held out tuning verification is not 'not_verifiable_from_run_artifacts'")
    else:
        pass_check("held_out_protection", "Held-out test partition is strictly protected with verified unverifiable status.")

    # 4. Check Rwandan window boundaries and usable audio
    with open(r_path, "r", encoding="utf-8-sig") as f:
        r_rows = list(csv.DictReader(f))

    underfilled_ok = 0
    inconsistent_samples = 0
    inconsistent_durations = 0
    inconsistent_fractions = 0
    insufficient_windows = 0
    valid_r_windows = 0

    for idx, r in enumerate(r_rows):
        status = r.get("status", "")
        real = int(r.get("real_samples", 0))
        pad = int(r.get("padding_samples", 0))
        win_dur = float(r.get("window_real_duration_sec", 0.0))
        valid_frac = float(r.get("valid_audio_fraction", 0.0))

        if status == "insufficient_audio":
            insufficient_windows += 1
            score = float(r.get("winning_score", 0.0))
            if score > 0.0:
                fail("rwandan_window_quality", f"Row {idx}: insufficient_audio has non-zero score {score}")
        else:
            valid_r_windows += 1
            if real + pad != 48000:
                inconsistent_samples += 1
            if abs(win_dur - (real / 32000.0)) > 1e-4:
                inconsistent_durations += 1
            if abs(valid_frac - (real / 48000.0)) > 1e-4:
                inconsistent_fractions += 1
            if win_dur < 0.50 or real < 16000:
                underfilled_ok += 1

    if underfilled_ok > 0:
        fail("rwandan_window_quality", f"Found {underfilled_ok} windows < 0.50s marked as ok!")
    else:
        pass_check("rwandan_window_quality", f"All {valid_r_windows} inferred windows contain >= 0.50s of real audio.")

    if inconsistent_samples > 0 or inconsistent_durations > 0 or inconsistent_fractions > 0:
        fail("rwandan_window_quality", f"Sample/duration inconsistencies: samples={inconsistent_samples}, dur={inconsistent_durations}, frac={inconsistent_fractions}")
    else:
        pass_check("rwandan_window_quality", "All Rwandan window integer samples, durations, and fractions are mathematically consistent.")

    # 5. Check model comparison
    with open(c_path, "r", encoding="utf-8-sig") as f:
        c_rows = list(csv.DictReader(f))

    zero_dur_intervals = 0
    empty_intersections_with_iou = 0
    for idx, c in enumerate(c_rows):
        s = float(c.get("overlap_start_sec", 0.0))
        e = float(c.get("overlap_end_sec", 0.0))
        overlap = float(c.get("temporal_overlap_sec", 0.0))
        iou = float(c.get("temporal_iou", 0.0))
        if e <= s:
            zero_dur_intervals += 1
        if overlap == 0.0 and iou > 0.0:
            empty_intersections_with_iou += 1

    if zero_dur_intervals > 0:
        fail("comparison_intervals", f"Found {zero_dur_intervals} zero-duration intervals in comparison!")
    else:
        pass_check("comparison_intervals", "Zero zero-duration intervals found in model comparison.")

    if empty_intersections_with_iou > 0:
        fail("comparison_intervals", f"Found {empty_intersections_with_iou} empty intersections with IoU > 0!")
    else:
        pass_check("comparison_intervals", "All empty intersections have exact IoU = 0.0.")

    # 6. Check automated annotations, taxonomy, and acoustic scene consistency
    with open(a_path, "r", encoding="utf-8-sig") as f:
        a_rows = list(csv.DictReader(f))

    bee_eaters_nontarget = 0
    bee_eaters_misclassified = 0
    demoted_scenes = 0
    invalid_taxonomy_classes = []

    for idx, a in enumerate(a_rows):
        common = a.get("birdnet_common_name", "")
        mapped = a.get("assigned_target_class", "").strip()
        rule = a.get("rule_applied", "")
        b_mapped = a.get("birdnet_mapped_class", "")
        scene = a.get("acoustic_scene_type", "")
        has_bird = a.get("has_bird_evidence", "") == "True"

        if mapped and mapped not in ALLOWED_TAXONOMY_CLASSES:
            invalid_taxonomy_classes.append(mapped)

        if "Bee-eater" in common:
            if b_mapped == "non_target_bird":
                bee_eaters_nontarget += 1
            else:
                bee_eaters_misclassified += 1

        if has_bird and scene == "quiet_background":
            demoted_scenes += 1

    if invalid_taxonomy_classes:
        fail("taxonomy_integrity", f"Found invalid taxonomy classes in annotations: {set(invalid_taxonomy_classes)}")
    else:
        pass_check("taxonomy_integrity", f"All {len(a_rows)} annotation records adhere to 5-class target taxonomy.")

    if bee_eaters_misclassified > 0:
        fail("bee_eater_audit", f"Found {bee_eaters_misclassified} Bee-eater records misclassified!")
    elif bee_eaters_nontarget > 0:
        pass_check("bee_eater_audit", f"All {bee_eaters_nontarget} Bee-eater records correctly mapped to non_target_bird.")
    else:
        not_exercised("bee_eater_audit", "Zero Bee-eater examples present in pilot dataset; check NOT EXERCISED in this run.")

    if demoted_scenes > 0:
        fail("scene_consistency", f"Found {demoted_scenes} intervals with bird evidence demoted to quiet_background!")
    else:
        pass_check("scene_consistency", "Zero intervals with candidate bird evidence demoted to quiet_background.")

    # 7. Independent metric recalculation directly from automated_annotations.csv
    intervals: Dict[str, Dict] = {}
    for a in a_rows:
        rec_id = a.get("recording_id", "")
        comp_id = a.get("comparison_id", "").strip()
        if comp_id:
            interval_key = comp_id
        else:
            try:
                s_val = float(a.get("interval_start_sec", 0.0))
                e_val = float(a.get("interval_end_sec", 0.0))
                interval_key = f"{rec_id}:{s_val:.3f}-{e_val:.3f}"
            except (ValueError, TypeError):
                interval_key = f"{rec_id}:{a.get('interval_start_sec')}-{a.get('interval_end_sec')}"

        if interval_key not in intervals:
            intervals[interval_key] = {
                "recording_id": rec_id,
                "interval_key": interval_key,
                "comparison_status": a.get("comparison_status", ""),
                "assigned_target_class": a.get("assigned_target_class", "").strip(),
                "unassigned_reason": a.get("unassigned_reason", "").strip(),
                "rule_applied": a.get("rule_applied", "").strip(),
                "model_exposure": a.get("model_exposure", "").strip(),
            }
        else:
            if not intervals[interval_key]["assigned_target_class"] and a.get("assigned_target_class", "").strip():
                intervals[interval_key]["assigned_target_class"] = a.get("assigned_target_class", "").strip()
                intervals[interval_key]["rule_applied"] = a.get("rule_applied", "").strip()

    indep_total = len(intervals)
    indep_insuff = 0
    indep_failures = 0
    for info in intervals.values():
        is_insuff = (
            info["comparison_status"] == "insufficient_audio"
            or info["rule_applied"] == "RULE_INSUFFICIENT_AUDIO"
            or "insufficient usable audio" in info["unassigned_reason"].lower()
            or info["assigned_target_class"] == "insufficient_audio"
        )
        is_fail = (
            info["comparison_status"] == "inference_failed"
            or info["rule_applied"] == "RULE_INFERENCE_FAILURE"
            or "inference_error" in info["unassigned_reason"].lower()
            or info["assigned_target_class"] == "inference_failed"
        )
        if is_insuff:
            indep_insuff += 1
        elif is_fail:
            indep_failures += 1

    indep_valid = indep_total - indep_insuff - indep_failures
    indep_assigned = sum(
        1 for info in intervals.values()
        if not (
            info["comparison_status"] == "insufficient_audio"
            or info["rule_applied"] == "RULE_INSUFFICIENT_AUDIO"
            or "insufficient usable audio" in info["unassigned_reason"].lower()
            or info["assigned_target_class"] == "insufficient_audio"
        )
        and not (
            info["comparison_status"] == "inference_failed"
            or info["rule_applied"] == "RULE_INFERENCE_FAILURE"
            or "inference_error" in info["unassigned_reason"].lower()
            or info["assigned_target_class"] == "inference_failed"
        )
        and bool(info["assigned_target_class"])
    )
    indep_unassigned = indep_valid - indep_assigned
    indep_coverage = round(indep_assigned / indep_valid, 4) if indep_valid > 0 else 0.0
    indep_abstention = round(indep_unassigned / indep_valid, 4) if indep_valid > 0 else 0.0

    indep_metrics = {
        "total_intervals": indep_total,
        "valid_processed_intervals": indep_valid,
        "excluded_insufficient_audio_intervals": indep_insuff,
        "inference_failure_intervals": indep_failures,
        "assigned_valid_intervals": indep_assigned,
        "unassigned_valid_intervals": indep_unassigned,
        "target_assignment_coverage": indep_coverage,
        "abstention_rate": indep_abstention,
    }
    results["independently_calculated_metrics"] = indep_metrics

    # Compare independent calculations against evaluation_report.json
    total_eval = eval_report.get("total_intervals_evaluated", 0)
    valid_proc = eval_report.get("valid_processed_intervals", 0)
    excl_insuff = eval_report.get("excluded_insufficient_audio_intervals", 0)
    failures = eval_report.get("inference_failure_intervals", 0)
    assigned_valid = eval_report.get("assigned_valid_intervals", 0)
    unassigned_valid = eval_report.get("unassigned_valid_intervals", 0)
    cov = eval_report.get("target_assignment_coverage", 0.0)
    overall = eval_report.get("overall_metrics", {})
    abst = overall.get("abstention_rate", 0.0)

    metric_comparisons = [
        ("total_intervals", indep_total, total_eval),
        ("valid_processed_intervals", indep_valid, valid_proc),
        ("excluded_insufficient_audio_intervals", indep_insuff, excl_insuff),
        ("inference_failure_intervals", indep_failures, failures),
        ("assigned_valid_intervals", indep_assigned, assigned_valid),
        ("unassigned_valid_intervals", indep_unassigned, unassigned_valid),
        ("target_assignment_coverage", indep_coverage, cov),
        ("abstention_rate", indep_abstention, abst),
    ]

    mismatches = []
    for name, indep_val, rep_val in metric_comparisons:
        if isinstance(indep_val, float):
            if abs(indep_val - rep_val) > 1e-4:
                mismatches.append(f"{name}: calculated {indep_val} != reported {rep_val}")
        else:
            if indep_val != rep_val:
                mismatches.append(f"{name}: calculated {indep_val} != reported {rep_val}")

    if mismatches:
        fail("independent_metric_recalculation", f"Independent recalculation detected metric mismatches: {'; '.join(mismatches)}")
    else:
        pass_check(
            "independent_metric_recalculation",
            f"Independently recalculated all 8 evaluation metrics directly from automated_annotations.csv; "
            f"exact match with evaluation_report.json (valid={indep_valid}, assigned={indep_assigned}, coverage={indep_coverage:.4f})."
        )

    # 8. Check validation report
    with open(val_path, "r", encoding="utf-8") as f:
        val_report = json.load(f)
    if not val_report.get("is_valid", False):
        fail("pipeline_validator", f"Validator reported failures: {val_report.get('details')}")
    else:
        pass_check("pipeline_validator", f"All {val_report.get('total_checks')} validator checks passed cleanly.")

    # Write audit summary JSON into run_dir
    audit_out_path = os.path.join(run_dir, "final", "audit_summary.json")
    with open(audit_out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Audit summary exported to: {audit_out_path}")

    if results["is_valid"]:
        print("\n=== ALL INDEPENDENT AUDIT CHECKS PASSED WITH ZERO ERRORS ===")
    else:
        print(f"\n=== AUDIT FAILED WITH {len(results['errors'])} ERRORS ===")

    return results["is_valid"], results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Phase 2.8 Pilot Run")
    parser.add_argument("--run-dir", required=True, help="Path to pilot run directory")
    parser.add_argument("--expected-commit", required=False, help="Expected Git commit SHA")
    args = parser.parse_args()

    success, _ = audit_pilot_run(args.run_dir, args.expected_commit)
    sys.exit(0 if success else 1)
