"""Unit tests for Pipeline Validator improvements."""

import csv
import json
import os
import shutil
import tempfile
import unittest

from annotation_pipeline.src.validation.validator import PipelineValidator


class TestPipelineValidator(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_validator_")
        self.inv_dir = os.path.join(self.test_dir, "inventory")
        self.b_dir = os.path.join(self.test_dir, "birdnet")
        self.r_dir = os.path.join(self.test_dir, "rwandan")
        self.c_dir = os.path.join(self.test_dir, "comparison")
        self.f_dir = os.path.join(self.test_dir, "final")

        for d in [self.inv_dir, self.b_dir, self.r_dir, self.c_dir, self.f_dir]:
            os.makedirs(d, exist_ok=True)

        self._write_valid_inventory()
        self._write_valid_birdnet()
        self._write_valid_rwandan()
        self._write_valid_comparison()
        self._write_valid_annotations()

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _write_valid_inventory(self):
        p = os.path.join(self.inv_dir, "inventory.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "file_path", "source", "original_split", "model_exposure"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "file_path": "corpus/01.wav", "source": "rwandan_edge_impulse", "original_split": "training", "model_exposure": "in_sample"})

    def _write_valid_birdnet(self):
        p = os.path.join(self.b_dir, "birdnet_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "start_sec", "end_sec", "confidence", "mapped_target_class", "detection_status", "scientific_name"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "start_sec": "0.0", "end_sec": "3.0", "confidence": "0.85", "mapped_target_class": "common_bulbul", "detection_status": "detected", "scientific_name": "Pycnonotus barbatus"})

    def _write_valid_rwandan(self):
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.95", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.95", "other_score": "0.05", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0", "actual_duration_sec": "1.5",
                "window_real_duration_sec": "1.5", "valid_audio_fraction": "1.0", "status": "ok"
            })

    def _write_valid_comparison(self):
        p = os.path.join(self.c_dir, "model_comparison.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "comparison_id", "recording_id", "overlap_start_sec", "overlap_end_sec",
                "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage",
                "comparison_status", "model_exposure", "acoustic_scene_type", "agreement", "environmental_conditions"
            ])
            w.writeheader()
            w.writerow({
                "comparison_id": "comp_01", "recording_id": "rec_01", "overlap_start_sec": "0.0", "overlap_end_sec": "1.5",
                "temporal_overlap_sec": "1.5", "temporal_iou": "0.5", "shorter_window_coverage": "1.0",
                "comparison_status": "agreement", "model_exposure": "in_sample", "acoustic_scene_type": "pure_bird", "agreement": "True", "environmental_conditions": ""
            })

    def _write_valid_annotations(self):
        p = os.path.join(self.f_dir, "automated_annotations.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "acoustic_scene_type", "bird_activity_detected", "environmental_noise_detected"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "temporal_overlap_sec": "1.5", "temporal_iou": "0.5", "shorter_window_coverage": "1.0",
                "assigned_target_class": "common_bulbul", "unassigned_reason": "", "rule_applied": "RULE_AGREEMENT_TARGET",
                "evidence": "agreement", "comparison_status": "agreement", "model_exposure": "in_sample",
                "acoustic_scene_type": "pure_bird", "bird_activity_detected": "True", "environmental_noise_detected": "False"
            })

    def test_full_validation_passes_on_valid_run(self):
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertTrue(report.is_valid)
        self.assertEqual(report.total_checks, 6)
        self.assertEqual(report.passed_checks, 6)
        self.assertEqual(report.failed_checks, 0)

    def test_detects_underfilled_window_marked_as_ok(self):
        # Corrupt Rwandan predictions with an underfilled window (< 0.50s) marked as status='ok'
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "3.0", "end_sec": "4.5",
                "winning_class": "Other", "winning_score": "1.0", "mapped_target_class": "",
                "bulbul_score": "0.0", "other_score": "1.0", "red_billed_quelea_score": "0.0",
                "real_samples": "480", "padding_samples": "47520", "actual_duration_sec": "30.0",
                "window_real_duration_sec": "0.015", "valid_audio_fraction": "0.01", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Underfilled window" in issue for issue in r_check["sample_issues"]))

    def test_detects_zero_duration_and_inverted_intervals(self):
        p = os.path.join(self.c_dir, "model_comparison.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "comparison_id", "recording_id", "overlap_start_sec", "overlap_end_sec",
                "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage",
                "comparison_status", "model_exposure", "acoustic_scene_type"
            ])
            w.writeheader()
            w.writerow({
                "comparison_id": "comp_01", "recording_id": "rec_01", "overlap_start_sec": "1.5", "overlap_end_sec": "1.5",
                "temporal_overlap_sec": "0.0", "temporal_iou": "0.0", "shorter_window_coverage": "0.0",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "acoustic_scene_type": "quiet_background"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        c_check = report.details["comparison_validation"]
        self.assertFalse(c_check["passed"])
        self.assertTrue(any("Zero-duration" in issue for issue in c_check["sample_issues"]))

    def test_detects_iou_1_for_zero_duration_overlap(self):
        p = os.path.join(self.c_dir, "model_comparison.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "comparison_id", "recording_id", "overlap_start_sec", "overlap_end_sec",
                "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage",
                "comparison_status", "model_exposure", "acoustic_scene_type"
            ])
            w.writeheader()
            w.writerow({
                "comparison_id": "comp_01", "recording_id": "rec_01", "overlap_start_sec": "0.0", "overlap_end_sec": "1.5",
                "temporal_overlap_sec": "0.0", "temporal_iou": "1.0", "shorter_window_coverage": "0.0",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "acoustic_scene_type": "quiet_background"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        c_check = report.details["comparison_validation"]
        self.assertFalse(c_check["passed"])
        self.assertTrue(any("IoU > 0" in issue for issue in c_check["sample_issues"]))

    def test_detects_duplicate_interval_keys(self):
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            for _ in range(2):
                w.writerow({
                    "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                    "winning_class": "Bulbul", "winning_score": "0.95", "mapped_target_class": "common_bulbul",
                    "bulbul_score": "0.95", "other_score": "0.05", "red_billed_quelea_score": "0.0",
                    "real_samples": "48000", "padding_samples": "0", "actual_duration_sec": "1.5",
                    "window_real_duration_sec": "1.5", "valid_audio_fraction": "1.0", "status": "ok"
                })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Duplicate interval key" in issue for issue in r_check["sample_issues"]))

    def test_detects_scene_demotion_discrepancy_between_comparison_and_annotations(self):
        # Comparison has pure_bird, but annotation demotes it to quiet_background
        p = os.path.join(self.f_dir, "automated_annotations.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "temporal_overlap_sec", "temporal_iou", "shorter_window_coverage",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "acoustic_scene_type"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "temporal_overlap_sec": "1.5", "temporal_iou": "0.5", "shorter_window_coverage": "1.0",
                "assigned_target_class": "", "unassigned_reason": "none", "rule_applied": "RULE_NO_DETECTION",
                "evidence": "none", "comparison_status": "no_detection", "model_exposure": "in_sample",
                "acoustic_scene_type": "quiet_background"  # Mismatch with comparison pure_bird!
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        cons_check = report.details["consistency_validation"]
        self.assertFalse(cons_check["passed"])
        self.assertTrue(any("pure_bird demoted to quiet_background" in issue for issue in cons_check["sample_issues"]))

    def test_thirty_second_recording_with_underfilled_window_fails(self):
        """Regression Test: A 30s recording with a 0.015s final window marked status='ok' must fail validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            # 30-second recording with a final window having only 0.015s (480 samples) of real audio, marked status='ok'
            w.writerow({
                "recording_id": "rec_01", "start_sec": "28.5", "end_sec": "28.515",
                "winning_class": "Other", "winning_score": "1.0", "mapped_target_class": "",
                "bulbul_score": "0.0", "other_score": "1.0", "red_billed_quelea_score": "0.0",
                "real_samples": "480", "padding_samples": "47520",
                "actual_duration_sec": "30.0", "window_real_duration_sec": "0.015",
                "valid_audio_fraction": "0.01", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Underfilled window" in issue for issue in r_check["sample_issues"]))

    def test_underfilled_window_marked_insufficient_audio_passes(self):
        """Regression Test: A 0.015s window marked 'insufficient_audio' with zero scores passes window quality checks."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "28.5", "end_sec": "28.515",
                "winning_class": "none", "winning_score": "0.0", "mapped_target_class": "",
                "bulbul_score": "0.0", "other_score": "0.0", "red_billed_quelea_score": "0.0",
                "real_samples": "480", "padding_samples": "47520",
                "actual_duration_sec": "30.0", "window_real_duration_sec": "0.015",
                "valid_audio_fraction": "0.01", "status": "insufficient_audio"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        r_check = report.details["rwandan_validation"]
        self.assertTrue(r_check["passed"], f"Expected rwandan_validation to pass, but issues found: {r_check.get('sample_issues')}")

    def test_legitimate_half_second_window_passes(self):
        """Regression Test: Exactly 0.50s (16,000 samples) window marked status='ok' passes validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "0.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "16000", "padding_samples": "32000",
                "actual_duration_sec": "0.5", "window_real_duration_sec": "0.5",
                "valid_audio_fraction": "0.3333", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        r_check = report.details["rwandan_validation"]
        self.assertTrue(r_check["passed"], f"Expected 0.50s window to pass, but got: {r_check.get('sample_issues')}")

    def test_window_metadata_inconsistency_fails(self):
        """Regression Test: Inconsistent real_samples + padding_samples != 48000 fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "30000", "padding_samples": "0",  # Inconsistent: 30000 + 0 != 48000
                "actual_duration_sec": "1.5", "window_real_duration_sec": "0.9375",
                "valid_audio_fraction": "0.625", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Inconsistent window samples" in issue for issue in r_check["sample_issues"]))


    def test_corrupt_real_samples_fails_validation(self):
        """Regression Test: Out of range real_samples (> 48000) fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "50000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.5",
                "valid_audio_fraction": "1.0", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("real_samples out of range" in issue for issue in r_check["sample_issues"]))

    def test_corrupt_padding_samples_fails_validation(self):
        """Regression Test: Negative padding_samples fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "-500",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.5",
                "valid_audio_fraction": "1.0", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("padding_samples out of range" in issue for issue in r_check["sample_issues"]))

    def test_corrupt_valid_audio_fraction_discrepancy_fails_validation(self):
        """Regression Test: valid_audio_fraction discrepancy > 1e-4 fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.5",
                "valid_audio_fraction": "0.9950",  # Discrepancy > 1e-4 from 1.0
                "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Inconsistent valid_audio_fraction" in issue for issue in r_check["sample_issues"]))

    def test_corrupt_window_real_duration_sec_discrepancy_fails_validation(self):
        """Regression Test: window_real_duration_sec discrepancy > 1e-4 fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.4500",  # Expected 1.5000
                "valid_audio_fraction": "1.0", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Inconsistent window_real_duration_sec" in issue for issue in r_check["sample_issues"]))

    def test_missing_audit_column_fails_validation(self):
        """Regression Test: Missing window_real_duration_sec column fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "valid_audio_fraction", "status"  # Missing window_real_duration_sec
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "valid_audio_fraction": "1.0", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Missing column: window_real_duration_sec" in issue for issue in r_check["sample_issues"]))

    def test_out_of_range_valid_audio_fraction_fails_validation(self):
        """Regression Test: valid_audio_fraction > 1.0 fails validation."""
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "0.0", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.5",
                "valid_audio_fraction": "1.25", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("valid_audio_fraction out of bounds" in issue for issue in r_check["sample_issues"]))

    def test_malformed_timestamps_handled_gracefully_without_crash(self):
        """Regression Test: Malformed non-numeric timestamps produce structured validation errors without UnboundLocalError."""
        # 1. Rwandan malformed timestamp
        p = os.path.join(self.r_dir, "rwandan_model_predictions.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "start_sec", "end_sec", "winning_class", "winning_score", "mapped_target_class",
                "bulbul_score", "other_score", "red_billed_quelea_score", "real_samples", "padding_samples",
                "actual_duration_sec", "window_real_duration_sec", "valid_audio_fraction", "status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "start_sec": "corrupt_timestamp", "end_sec": "1.5",
                "winning_class": "Bulbul", "winning_score": "0.85", "mapped_target_class": "common_bulbul",
                "bulbul_score": "0.85", "other_score": "0.15", "red_billed_quelea_score": "0.0",
                "real_samples": "48000", "padding_samples": "0",
                "actual_duration_sec": "1.5", "window_real_duration_sec": "1.5",
                "valid_audio_fraction": "1.0", "status": "ok"
            })
        validator = PipelineValidator(self.test_dir)
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        r_check = report.details["rwandan_validation"]
        self.assertFalse(r_check["passed"])
        self.assertTrue(any("Malformed timestamps" in issue for issue in r_check["sample_issues"]))

        # 2. BirdNET malformed timestamp
        self._write_valid_rwandan()
        b_p = os.path.join(self.b_dir, "birdnet_predictions.csv")
        with open(b_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["recording_id", "start_sec", "end_sec", "confidence", "mapped_target_class", "detection_status", "scientific_name"])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "start_sec": "not_a_float", "end_sec": "3.0", "confidence": "0.85", "mapped_target_class": "common_bulbul", "detection_status": "detected", "scientific_name": "Pycnonotus barbatus"})

        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        b_check = report.details["birdnet_validation"]
        self.assertFalse(b_check["passed"])
        self.assertTrue(any("Malformed timestamps" in issue for issue in b_check["sample_issues"]))

        # 3. Annotations malformed timestamp
        self._write_valid_birdnet()
        a_p = os.path.join(self.f_dir, "automated_annotations.csv")
        with open(a_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec", "assigned_target_class",
                "unassigned_reason", "rule_applied", "acoustic_scene_type", "has_bird_evidence",
                "birdnet_mapped_class", "rwandan_mapped_class", "temporal_overlap_sec", "temporal_iou", "comparison_status"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "bad_time", "interval_end_sec": "1.5",
                "assigned_target_class": "common_bulbul", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_TARGET", "acoustic_scene_type": "pure_bird",
                "has_bird_evidence": "True", "birdnet_mapped_class": "common_bulbul",
                "rwandan_mapped_class": "common_bulbul", "temporal_overlap_sec": "1.5",
                "temporal_iou": "0.5", "comparison_status": "agreement"
            })
        report = validator.validate_all()
        self.assertFalse(report.is_valid)
        a_check = report.details["annotations_validation"]
        self.assertFalse(a_check["passed"])
        self.assertTrue(any("Malformed timestamps" in issue for issue in a_check["sample_issues"]))


if __name__ == "__main__":
    unittest.main()
