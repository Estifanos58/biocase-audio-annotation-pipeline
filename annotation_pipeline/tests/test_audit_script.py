"""Unit tests for tools/audit_pilot_phase2_8.py."""

import csv
import json
import os
import shutil
import tempfile
import unittest

from tools.audit_pilot_phase2_8 import audit_pilot_run


class TestAuditPilotRun(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_audit_pilot_")
        self.inv_dir = os.path.join(self.test_dir, "inventory")
        self.r_dir = os.path.join(self.test_dir, "rwandan")
        self.b_dir = os.path.join(self.test_dir, "birdnet")
        self.c_dir = os.path.join(self.test_dir, "comparison")
        self.f_dir = os.path.join(self.test_dir, "final")

        for d in [self.inv_dir, self.r_dir, self.b_dir, self.c_dir, self.f_dir]:
            os.makedirs(d, exist_ok=True)

        self._create_valid_run_fixtures()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_valid_run_fixtures(self):
        # 1. inventory.csv
        with open(os.path.join(self.inv_dir, "inventory.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "source", "original_split", "model_exposure"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "source": "rwandan_edge_impulse", "original_split": "training", "model_exposure": "in_sample"})

        # 2. rwandan_model_predictions.csv
        with open(os.path.join(self.r_dir, "rwandan_model_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "real_samples", "padding_samples", "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5", "winning_class": "Bulbul",
                "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "real_samples": "48000", "padding_samples": "0", "actual_duration_sec": "1.5",
                "window_real_duration_sec": "1.5", "valid_audio_fraction": "1.0", "status": "ok"
            })

        # 3. birdnet_predictions.csv
        with open(os.path.join(self.b_dir, "birdnet_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "start_sec", "end_sec", "confidence", "mapped_target_class", "detection_status"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "start_sec": "0.0", "end_sec": "3.0", "confidence": "0.80", "mapped_target_class": "common_bulbul", "detection_status": "detected"})

        # 4. model_comparison.csv
        with open(os.path.join(self.c_dir, "model_comparison.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "overlap_start_sec", "overlap_end_sec", "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "overlap_start_sec": "0.0", "overlap_end_sec": "1.5", "temporal_overlap_sec": "1.5", "temporal_iou": "0.5", "shorter_window_coverage": "1.0"})

        # 5. automated_annotations.csv (1 interval, assigned common_bulbul)
        with open(os.path.join(self.f_dir, "automated_annotations.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec", "assigned_target_class",
                "unassigned_reason", "rule_applied", "acoustic_scene_type", "has_bird_evidence",
                "birdnet_mapped_class", "rwandan_mapped_class", "birdnet_common_name", "comparison_status", "comparison_id"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "common_bulbul", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_TARGET", "acoustic_scene_type": "pure_bird",
                "has_bird_evidence": "True", "birdnet_mapped_class": "common_bulbul",
                "rwandan_mapped_class": "common_bulbul", "birdnet_common_name": "Common Bulbul",
                "comparison_status": "agreement", "comparison_id": "rec_01_c001"
            })

        # 6. evaluation_report.json
        eval_data = {
            "run_dir": self.test_dir,
            "total_intervals_evaluated": 1,
            "valid_processed_intervals": 1,
            "excluded_insufficient_audio_intervals": 0,
            "inference_failure_intervals": 0,
            "assigned_valid_intervals": 1,
            "unassigned_valid_intervals": 0,
            "target_assignment_coverage": 1.0,
            "overall_metrics": {
                "total_intervals": 1,
                "assigned_intervals": 1,
                "unassigned_intervals": 0,
                "coverage": 1.0,
                "abstention_rate": 0.0,
            },
            "provenance": {
                "code_commit": "6fc112e272bc2898a315cbc88a45e8a4ea143842",
                "git_working_tree_clean": True,
                "dirty_files": [],
                "threshold_values": {
                    "agreement_target_threshold": 0.40,
                    "strong_agreement_threshold": 0.70,
                    "single_model_target_threshold": 0.70,
                    "environment_sound_threshold": 0.40,
                    "both_models_target_threshold": 0.40,
                },
            },
            "held_out_test_protection": {
                "status": "strictly_protected",
                "rules_or_thresholds_tuned_on_held_out_test": "not_verifiable_from_run_artifacts",
            },
        }
        with open(os.path.join(self.f_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2)

        # 7. validation_report.json
        val_data = {
            "is_valid": True,
            "total_checks": 6,
            "details": {},
        }
        with open(os.path.join(self.f_dir, "validation_report.json"), "w", encoding="utf-8") as f:
            json.dump(val_data, f, indent=2)

    def test_audit_passes_on_valid_fixtures_with_expected_commit(self):
        """Verifies audit passes when all artifacts, recalculations, and expected commits match."""
        is_valid, results = audit_pilot_run(self.test_dir, expected_commit="6fc112e272bc2898a315cbc88a45e8a4ea143842")
        self.assertTrue(is_valid)
        self.assertEqual(len(results["errors"]), 0)
        self.assertEqual(results["checks"]["bee_eater_audit"]["status"], "not_exercised")
        self.assertEqual(results["checks"]["independent_metric_recalculation"]["passed"], True)

    def test_audit_fails_on_commit_mismatch(self):
        """Verifies audit fails when the expected commit does not match the recorded commit."""
        is_valid, results = audit_pilot_run(self.test_dir, expected_commit="different_commit_hash")
        self.assertFalse(is_valid)
        self.assertTrue(any("does not match expected" in err for err in results["errors"]))

    def test_audit_reports_bee_eater_passed_when_present_and_nontarget(self):
        """Verifies audit reports PASSED on bee_eater_audit when a Bee-eater is present and mapped to non_target_bird."""
        anno_path = os.path.join(self.f_dir, "automated_annotations.csv")
        with open(anno_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec", "assigned_target_class",
                "unassigned_reason", "rule_applied", "acoustic_scene_type", "has_bird_evidence",
                "birdnet_mapped_class", "rwandan_mapped_class", "birdnet_common_name", "comparison_status", "comparison_id"
            ])
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "3.0",
                "assigned_target_class": "non_target_bird", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_NONTARGET", "acoustic_scene_type": "pure_bird",
                "has_bird_evidence": "True", "birdnet_mapped_class": "non_target_bird",
                "rwandan_mapped_class": "non_target_bird", "birdnet_common_name": "European Bee-eater",
                "comparison_status": "agreement", "comparison_id": "rec_01_c002"
            })
        # Update evaluation_report to match 2 intervals
        eval_path = os.path.join(self.f_dir, "evaluation_report.json")
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        eval_data["total_intervals_evaluated"] = 2
        eval_data["valid_processed_intervals"] = 2
        eval_data["assigned_valid_intervals"] = 2
        eval_data["overall_metrics"]["total_intervals"] = 2
        eval_data["overall_metrics"]["assigned_intervals"] = 2
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2)

        is_valid, results = audit_pilot_run(self.test_dir)
        self.assertTrue(is_valid)
        self.assertEqual(results["checks"]["bee_eater_audit"]["status"], "passed")
        self.assertTrue(any("European Bee-eater" in str(msg) or "All 1 Bee-eater records correctly mapped" in str(msg) for msg in results["checks"]["bee_eater_audit"]["messages"]))

    def test_audit_reports_bee_eater_failed_when_misclassified(self):
        """Verifies audit fails when a Bee-eater is misclassified into environmental sounds or target class."""
        anno_path = os.path.join(self.f_dir, "automated_annotations.csv")
        with open(anno_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec", "assigned_target_class",
                "unassigned_reason", "rule_applied", "acoustic_scene_type", "has_bird_evidence",
                "birdnet_mapped_class", "rwandan_mapped_class", "birdnet_common_name", "comparison_status", "comparison_id"
            ])
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "3.0",
                "assigned_target_class": "environment_sounds", "unassigned_reason": "",
                "rule_applied": "RULE_POSITIVE_ENVIRONMENT_ASSIGNED", "acoustic_scene_type": "pure_environment",
                "has_bird_evidence": "False", "birdnet_mapped_class": "environment_sounds",
                "rwandan_mapped_class": "unassigned", "birdnet_common_name": "Blue-cheeked Bee-eater",
                "comparison_status": "agreement", "comparison_id": "rec_01_c002"
            })

        is_valid, results = audit_pilot_run(self.test_dir)
        self.assertFalse(is_valid)
        self.assertEqual(results["checks"]["bee_eater_audit"]["status"], "failed")
        self.assertTrue(any("Bee-eater records misclassified" in err for err in results["errors"]))

    def test_audit_independent_recalculation_fails_on_metric_mismatch(self):
        """Verifies audit fails if evaluation_report.json numbers do not match recalculated annotations."""
        # Intentionally alter evaluation_report.json to claim 5 valid intervals instead of 1
        eval_path = os.path.join(self.f_dir, "evaluation_report.json")
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        eval_data["valid_processed_intervals"] = 5
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2)

        is_valid, results = audit_pilot_run(self.test_dir)
        self.assertFalse(is_valid)
        self.assertEqual(results["checks"]["independent_metric_recalculation"]["status"], "failed")
        self.assertTrue(any("Independent recalculation detected metric mismatches" in err for err in results["errors"]))


if __name__ == "__main__":
    unittest.main()
