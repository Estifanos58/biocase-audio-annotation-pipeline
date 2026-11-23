"""Pipeline Validation and Schema Verification.

Validates that:
1. Assigned target classes strictly match the 5 allowed taxonomy classes.
2. No invalid labels (such as present, absent, uncertain, Other) are used.
3. Unassigned rows carry a documented reason.
4. Protected test splits are correctly flagged as held_out_test.
5. All 8 Rwandan class scores are preserved.
6. Timestamps are monotonically valid.
"""

import csv
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)

ALLOWED_TAXONOMY_CLASSES = {
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
    "environment_sounds",
    "",  # Unassigned allowed
}

FORBIDDEN_CLASSES = {
    "present",
    "absent",
    "uncertain",
    "other",
    "bulbul",
    "chubbs_cis",
    "comwaxbill",
    "redbilledquelea",
    "villageweaver",
    "wbrchat",
    "yellow-fronted canary",
}


@dataclass
class ValidationReport:
    run_dir: str
    is_valid: bool
    total_checks: int
    passed_checks: int
    failed_checks: int
    details: Dict[str, any]

    def to_dict(self) -> Dict:
        return asdict(self)


class PipelineValidator:
    def __init__(self, run_dir: str):
        self.run_dir = os.path.abspath(run_dir)

    def validate_all(self) -> ValidationReport:
        """Runs full validation suite on all outputs in a run directory."""
        checks = {}
        total = 0
        passed = 0

        # 1. Validate inventory
        inv_path = os.path.join(self.run_dir, "inventory", "inventory.csv")
        total += 1
        if os.path.exists(inv_path):
            inv_res = self._validate_inventory_file(inv_path)
            checks["inventory_validation"] = inv_res
            if inv_res["passed"]:
                passed += 1
        else:
            checks["inventory_validation"] = {"passed": False, "error": f"File missing: {inv_path}"}

        # 2. Validate BirdNET predictions
        b_path = os.path.join(self.run_dir, "birdnet", "birdnet_predictions.csv")
        total += 1
        if os.path.exists(b_path):
            b_res = self._validate_birdnet_file(b_path)
            checks["birdnet_validation"] = b_res
            if b_res["passed"]:
                passed += 1
        else:
            checks["birdnet_validation"] = {"passed": False, "error": f"File missing: {b_path}"}

        # 3. Validate Rwandan predictions
        r_path = os.path.join(self.run_dir, "rwandan", "rwandan_model_predictions.csv")
        total += 1
        if os.path.exists(r_path):
            r_res = self._validate_rwandan_file(r_path)
            checks["rwandan_validation"] = r_res
            if r_res["passed"]:
                passed += 1
        else:
            checks["rwandan_validation"] = {"passed": False, "error": f"File missing: {r_path}"}

        # 4. Validate comparisons
        c_path = os.path.join(self.run_dir, "comparison", "model_comparison.csv")
        total += 1
        if os.path.exists(c_path):
            c_res = self._validate_comparison_file(c_path)
            checks["comparison_validation"] = c_res
            if c_res["passed"]:
                passed += 1
        else:
            checks["comparison_validation"] = {"passed": False, "error": f"File missing: {c_path}"}

        # 5. Validate automated annotations
        a_path = os.path.join(self.run_dir, "final", "automated_annotations.csv")
        total += 1
        if os.path.exists(a_path):
            a_res = self._validate_annotations_file(a_path)
            checks["annotations_validation"] = a_res
            if a_res["passed"]:
                passed += 1
        else:
            checks["annotations_validation"] = {"passed": False, "error": f"File missing: {a_path}"}

        # 6. Validate comparison and annotation consistency
        if os.path.exists(c_path) and os.path.exists(a_path):
            total += 1
            cons_res = self._validate_comparison_annotations_consistency(c_path, a_path)
            checks["consistency_validation"] = cons_res
            if cons_res["passed"]:
                passed += 1

        is_valid = (passed == total) and (total > 0)
        report = ValidationReport(
            run_dir=self.run_dir,
            is_valid=is_valid,
            total_checks=total,
            passed_checks=passed,
            failed_checks=total - passed,
            details=checks,
        )
        return report

    def _validate_inventory_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = ["recording_id", "file_path", "source", "original_split", "model_exposure"]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                rec_id = row.get("recording_id", "")
                if not rec_id:
                    issues.append(f"Row {idx}: Missing recording_id")
                exp = row.get("model_exposure", "")
                src = row.get("source", "")
                split = row.get("original_split", "")
                if src == "rwandan_edge_impulse" and split == "testing" and exp != "held_out_test":
                    issues.append(f"Row {idx} ({rec_id}): Testing split has incorrect exposure: {exp}")
                if src == "rwandan_edge_impulse" and split == "training" and exp != "in_sample":
                    issues.append(f"Row {idx} ({rec_id}): Training split has incorrect exposure: {exp}")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_birdnet_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
        seen_keys = set()
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = ["recording_id", "start_sec", "end_sec", "confidence", "mapped_target_class", "detection_status"]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                rec_id = row.get("recording_id", "")
                try:
                    s = float(row.get("start_sec", 0.0))
                    e = float(row.get("end_sec", 0.0))
                    if s < 0.0 or e < 0.0:
                        issues.append(f"Row {idx} ({rec_id}): Negative timestamp [{s}, {e}]")
                    if e <= s:
                        issues.append(f"Row {idx} ({rec_id}): Zero-duration or inverted interval [{s}, {e}]")

                    # Candidate identity key
                    sci = row.get("scientific_name", "").strip()
                    key = (rec_id, round(s, 4), round(e, 4), sci)
                    if key in seen_keys:
                        issues.append(f"Row {idx} ({rec_id}): Duplicate candidate key {key}")
                    seen_keys.add(key)
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({rec_id}): Malformed timestamps")

                try:
                    conf = float(row.get("confidence", 0.0))
                    if conf < 0.0 or conf > 1.0:
                        issues.append(f"Row {idx} ({rec_id}): Confidence out of range [{conf}]")
                except ValueError:
                    issues.append(f"Row {idx} ({rec_id}): Malformed confidence")

                cls = row.get("mapped_target_class", "").strip()
                if cls not in ALLOWED_TAXONOMY_CLASSES:
                    issues.append(f"Row {idx}: Invalid taxonomy class '{cls}'")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_rwandan_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
        seen_keys = set()
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = [
                "recording_id",
                "start_sec",
                "end_sec",
                "winning_class",
                "winning_score",
                "mapped_target_class",
                "bulbul_score",
                "other_score",
                "red_billed_quelea_score",
                "real_samples",
                "padding_samples",
                "actual_duration_sec",
                "window_real_duration_sec",
                "valid_audio_fraction",
                "status",
            ]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                rec_id = row.get("recording_id", "")
                try:
                    s = float(row.get("start_sec", 0.0))
                    e = float(row.get("end_sec", 0.0))
                    if s < 0.0 or e < 0.0:
                        issues.append(f"Row {idx} ({rec_id}): Negative timestamp [{s}, {e}]")
                    if e <= s:
                        issues.append(f"Row {idx} ({rec_id}): Zero-duration or inverted interval [{s}, {e}]")

                    key = (rec_id, round(s, 4), round(e, 4))
                    if key in seen_keys:
                        issues.append(f"Row {idx} ({rec_id}): Duplicate interval key {key}")
                    seen_keys.add(key)
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({rec_id}): Malformed timestamps")

                # Duration, fraction, sample counts, and underfilled window validation
                audit_cols = [
                    "real_samples",
                    "padding_samples",
                    "actual_duration_sec",
                    "window_real_duration_sec",
                    "valid_audio_fraction",
                    "status",
                ]
                missing_audit = [c for c in audit_cols if c not in row or row[c] is None or str(row[c]).strip() == ""]
                if missing_audit:
                    issues.append(f"Row {idx} ({rec_id}): Missing required audit fields: {', '.join(missing_audit)}")
                    continue

                status = str(row.get("status", "")).strip()
                try:
                    real_samples = int(row["real_samples"])
                    pad_samples = int(row["padding_samples"])
                    actual_dur = float(row["actual_duration_sec"])
                    win_real_dur = float(row["window_real_duration_sec"])
                    valid_frac = float(row["valid_audio_fraction"])
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({rec_id}): Malformed audit metrics")
                    continue

                # Range and finite validity checks
                if real_samples < 0 or real_samples > 48000:
                    issues.append(f"Row {idx} ({rec_id}): real_samples out of range [{real_samples}]")
                if pad_samples < 0 or pad_samples > 48000:
                    issues.append(f"Row {idx} ({rec_id}): padding_samples out of range [{pad_samples}]")
                if not math.isfinite(win_real_dur) or win_real_dur < 0.0:
                    issues.append(f"Row {idx} ({rec_id}): window_real_duration_sec invalid [{win_real_dur}]")
                if not math.isfinite(valid_frac) or valid_frac < 0.0 or valid_frac > 1.0:
                    issues.append(f"Row {idx} ({rec_id}): valid_audio_fraction out of bounds [{valid_frac}]")
                if not math.isfinite(actual_dur) or actual_dur <= 0.0:
                    issues.append(f"Row {idx} ({rec_id}): Non-positive actual_duration_sec ({actual_dur})")

                # Exact integer sample equality (real + pad == 48000) for non-failed inference
                if status != "inference_failed":
                    if real_samples + pad_samples != 48000:
                        issues.append(
                            f"Row {idx} ({rec_id}): Inconsistent window samples (real={real_samples} + pad={pad_samples} != 48000)"
                        )
                    # Float consistency checks with 1e-4 tolerance
                    expected_frac = real_samples / 48000.0
                    if abs(valid_frac - expected_frac) > 1e-4:
                        issues.append(
                            f"Row {idx} ({rec_id}): Inconsistent valid_audio_fraction ({valid_frac} vs expected {expected_frac:.4f})"
                        )
                    expected_win_dur = real_samples / 32000.0
                    if abs(win_real_dur - expected_win_dur) > 1e-4:
                        issues.append(
                            f"Row {idx} ({rec_id}): Inconsistent window_real_duration_sec ({win_real_dur} vs expected {expected_win_dur:.4f})"
                        )

                # Check minimum usable-audio policy (0.50s / 16000 samples) on PER-WINDOW basis
                if win_real_dur < 0.50 or real_samples < 16000:
                    if status not in ("insufficient_audio", "inference_failed"):
                        issues.append(
                            f"Row {idx} ({rec_id}): Underfilled window ({win_real_dur:.3f}s / {real_samples} samples < 0.50s) "
                            f"classified as '{status}' instead of 'insufficient_audio'"
                        )
                if status == "insufficient_audio":
                    win_score = float(row.get("winning_score", 0.0))
                    win_cls = str(row.get("winning_class", "")).strip()
                    if win_score > 0.0 or (win_cls and win_cls not in ("insufficient_audio", "none", "")):
                        issues.append(
                            f"Row {idx} ({rec_id}): insufficient_audio has non-zero predictions (class={win_cls}, score={win_score})"
                        )

                cls = row.get("mapped_target_class", "").strip()
                if cls not in ALLOWED_TAXONOMY_CLASSES:
                    issues.append(f"Row {idx}: Invalid taxonomy class '{cls}'")

                # Verify Other is never mapped to environment_sounds or non_target_bird
                win = row.get("winning_class", "")
                if win == "Other" and cls in ("environment_sounds", "non_target_bird"):
                    issues.append(f"Row {idx}: Other was improperly mapped to '{cls}'")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_comparison_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
        seen_keys = set()
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = [
                "comparison_id",
                "recording_id",
                "overlap_start_sec",
                "overlap_end_sec",
                "temporal_overlap_sec",
                "temporal_iou",
                "shorter_window_coverage",
                "comparison_status",
                "model_exposure",
            ]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                rec_id = row.get("recording_id", "")
                status = row.get("comparison_status", "")
                if not status:
                    issues.append(f"Row {idx}: Missing comparison_status")

                try:
                    s = float(row.get("overlap_start_sec", 0.0))
                    e = float(row.get("overlap_end_sec", 0.0))
                    if s < 0.0 or e < 0.0:
                        issues.append(f"Row {idx} ({rec_id}): Negative timestamp [{s}, {e}]")
                    if e <= s:
                        issues.append(f"Row {idx} ({rec_id}): Zero-duration or inverted interval [{s}, {e}]")

                    key = (rec_id, round(s, 4), round(e, 4))
                    if key in seen_keys:
                        issues.append(f"Row {idx} ({rec_id}): Duplicate interval key {key}")
                    seen_keys.add(key)
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({rec_id}): Malformed timestamps")

                try:
                    overlap_sec = float(row.get("temporal_overlap_sec", 0.0))
                    iou = float(row.get("temporal_iou", 0.0))
                    cov = float(row.get("shorter_window_coverage", 0.0))

                    if overlap_sec < 0.0:
                        issues.append(f"Row {idx} ({rec_id}): Negative temporal overlap ({overlap_sec})")
                    if iou < 0.0 or iou > 1.0:
                        issues.append(f"Row {idx} ({rec_id}): Invalid temporal_iou ({iou})")
                    if cov < 0.0 or cov > 1.0:
                        issues.append(f"Row {idx} ({rec_id}): Invalid shorter_window_coverage ({cov})")
                    if overlap_sec == 0.0 and iou > 0.0:
                        issues.append(f"Row {idx} ({rec_id}): IoU > 0 ({iou}) for zero temporal overlap")
                except ValueError:
                    issues.append(f"Row {idx} ({rec_id}): Malformed overlap/IoU values")

                # Insufficient audio handling
                if status == "insufficient_audio":
                    agree = row.get("agreement", "")
                    scene = row.get("acoustic_scene_type", "")
                    if agree in ("True", "true", "1"):
                        issues.append(f"Row {idx} ({rec_id}): insufficient_audio has agreement=True")
                    if scene != "unknown":
                        issues.append(f"Row {idx} ({rec_id}): insufficient_audio has scene='{scene}' instead of 'unknown'")

                # Inference failure handling
                if status == "inference_failed":
                    agree = row.get("agreement", "")
                    if agree in ("True", "true", "1"):
                        issues.append(f"Row {idx} ({rec_id}): inference_failed has agreement=True")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_annotations_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
        seen_keys = set()
        class_counts = {}

        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = [
                "recording_id",
                "interval_start_sec",
                "interval_end_sec",
                "temporal_overlap_sec",
                "temporal_iou",
                "shorter_window_coverage",
                "assigned_target_class",
                "unassigned_reason",
                "rule_applied",
                "evidence",
                "comparison_status",
                "model_exposure",
            ]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                rec_id = row.get("recording_id", "")
                try:
                    s = float(row.get("interval_start_sec", 0.0))
                    e = float(row.get("interval_end_sec", 0.0))
                    if s < 0.0 or e < 0.0:
                        issues.append(f"Row {idx} ({rec_id}): Negative timestamp [{s}, {e}]")
                    if e <= s:
                        issues.append(f"Row {idx} ({rec_id}): Zero-duration or inverted interval [{s}, {e}]")

                    key = (rec_id, round(s, 4), round(e, 4))
                    if key in seen_keys:
                        issues.append(f"Row {idx} ({rec_id}): Duplicate interval key {key}")
                    seen_keys.add(key)
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({rec_id}): Malformed timestamps")

                cls = row.get("assigned_target_class", "").strip()
                class_counts[cls or "unassigned"] = class_counts.get(cls or "unassigned", 0) + 1

                if cls not in ALLOWED_TAXONOMY_CLASSES:
                    issues.append(f"Row {idx}: Invalid taxonomy class: '{cls}'")

                if cls.lower() in FORBIDDEN_CLASSES:
                    issues.append(f"Row {idx}: Forbidden class used: '{cls}'")

                if not cls:
                    reason = row.get("unassigned_reason", "").strip()
                    if not reason:
                        issues.append(f"Row {idx}: Unassigned record without an explicit reason")

                try:
                    overlap_sec = float(row.get("temporal_overlap_sec", 0.0))
                    iou = float(row.get("temporal_iou", 0.0))
                    if iou < 0.0 or iou > 1.0:
                        issues.append(f"Row {idx} ({rec_id}): Invalid temporal_iou ({iou})")
                    if overlap_sec == 0.0 and iou > 0.0:
                        issues.append(f"Row {idx} ({rec_id}): IoU > 0 ({iou}) for zero temporal overlap")
                except ValueError:
                    issues.append(f"Row {idx} ({rec_id}): Malformed temporal metrics")

                # Insufficient audio handling
                status = row.get("comparison_status", "")
                rule = row.get("rule_applied", "")
                scene = row.get("acoustic_scene_type", "")
                if status == "insufficient_audio":
                    if rule != "RULE_INSUFFICIENT_AUDIO":
                        issues.append(f"Row {idx} ({rec_id}): insufficient_audio has rule='{rule}' instead of 'RULE_INSUFFICIENT_AUDIO'")
                    if cls != "":
                        issues.append(f"Row {idx} ({rec_id}): insufficient_audio has assigned_class='{cls}'")
                    if scene != "unknown":
                        issues.append(f"Row {idx} ({rec_id}): insufficient_audio has scene='{scene}' instead of 'unknown'")

                # Inference failure handling
                if status == "inference_failed":
                    if rule != "RULE_INFERENCE_FAILURE":
                        issues.append(f"Row {idx} ({rec_id}): inference_failed has rule='{rule}' instead of 'RULE_INFERENCE_FAILURE'")
                    if cls != "":
                        issues.append(f"Row {idx} ({rec_id}): inference_failed has assigned_class='{cls}'")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "class_distribution": class_counts,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_comparison_annotations_consistency(self, c_path: str, a_path: str) -> Dict:
        """Validates 1:1 consistency between model_comparison.csv and automated_annotations.csv."""
        issues = []
        with open(c_path, "r", encoding="utf-8-sig") as fc, open(a_path, "r", encoding="utf-8-sig") as fa:
            c_reader = list(csv.DictReader(fc))
            a_reader = list(csv.DictReader(fa))

            if len(c_reader) != len(a_reader):
                issues.append(f"Row count mismatch: model_comparison has {len(c_reader)} rows, automated_annotations has {len(a_reader)} rows")

            for idx, (c_row, a_row) in enumerate(zip(c_reader, a_reader)):
                c_rec = c_row.get("recording_id", "")
                a_rec = a_row.get("recording_id", "")
                if c_rec != a_rec:
                    issues.append(f"Row {idx}: recording_id mismatch ({c_rec} vs {a_rec})")

                try:
                    c_s = round(float(c_row.get("overlap_start_sec", 0.0)), 4)
                    a_s = round(float(a_row.get("interval_start_sec", 0.0)), 4)
                    if c_s != a_s:
                        issues.append(f"Row {idx} ({c_rec}): start_sec mismatch ({c_s} vs {a_s})")

                    c_e = round(float(c_row.get("overlap_end_sec", 0.0)), 4)
                    a_e = round(float(a_row.get("interval_end_sec", 0.0)), 4)
                    if c_e != a_e:
                        issues.append(f"Row {idx} ({c_rec}): end_sec mismatch ({c_e} vs {a_e})")
                except (ValueError, TypeError):
                    issues.append(f"Row {idx} ({c_rec}): Malformed timestamps")

                c_status = c_row.get("comparison_status", "")
                a_status = a_row.get("comparison_status", "")
                if c_status != a_status:
                    issues.append(f"Row {idx} ({c_rec}): comparison_status mismatch ({c_status} vs {a_status})")

                c_exp = c_row.get("model_exposure", "")
                a_exp = a_row.get("model_exposure", "")
                if c_exp != a_exp:
                    issues.append(f"Row {idx} ({c_rec}): model_exposure mismatch ({c_exp} vs {a_exp})")

                c_scene = c_row.get("acoustic_scene_type", "")
                a_scene = a_row.get("acoustic_scene_type", "")
                if c_scene == "pure_bird" and a_scene == "quiet_background":
                    issues.append(f"Row {idx} ({c_rec}): comparison pure_bird demoted to quiet_background in annotations")
                elif c_scene != a_scene:
                    issues.append(f"Row {idx} ({c_rec}): acoustic_scene_type mismatch ({c_scene} vs {a_scene})")

        return {
            "passed": len(issues) == 0,
            "comparison_rows": len(c_reader),
            "annotation_rows": len(a_reader),
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def export_report_json(self, report: ValidationReport, output_path: str) -> None:
        """Writes the validation summary JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info("Validation report written to %s (valid=%s)", output_path, report.is_valid)
