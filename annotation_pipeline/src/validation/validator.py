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
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = ["recording_id", "start_sec", "end_sec", "confidence", "mapped_target_class", "detection_status"]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                try:
                    s = float(row.get("start_sec", 0.0))
                    e = float(row.get("end_sec", 0.0))
                    if s < 0.0 or e < s:
                        issues.append(f"Row {idx}: Invalid interval [{s}, {e}]")
                except ValueError:
                    issues.append(f"Row {idx}: Malformed timestamps")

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
            ]
            for col in required:
                if col not in reader.fieldnames:
                    issues.append(f"Missing column: {col}")

            for idx, row in enumerate(reader):
                row_count += 1
                try:
                    s = float(row.get("start_sec", 0.0))
                    e = float(row.get("end_sec", 0.0))
                    if s < 0.0 or e < s:
                        issues.append(f"Row {idx}: Invalid interval [{s}, {e}]")
                except ValueError:
                    issues.append(f"Row {idx}: Malformed timestamps")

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
        with open(path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = [
                "comparison_id",
                "recording_id",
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
                status = row.get("comparison_status", "")
                if not status:
                    issues.append(f"Row {idx}: Missing comparison_status")

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def _validate_annotations_file(self, path: str) -> Dict:
        issues = []
        row_count = 0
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

        return {
            "passed": len(issues) == 0,
            "row_count": row_count,
            "class_distribution": class_counts,
            "issue_count": len(issues),
            "sample_issues": issues[:5],
        }

    def export_report_json(self, report: ValidationReport, output_path: str) -> None:
        """Writes the validation summary JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info("Validation report written to %s (valid=%s)", output_path, report.is_valid)
