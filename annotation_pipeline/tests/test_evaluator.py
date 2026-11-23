"""Unit tests for Pipeline Evaluator."""

import csv
import json
import os
import shutil
import tempfile
import unittest

from annotation_pipeline.src.evaluation.evaluator import PipelineEvaluator


class TestPipelineEvaluator(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_evaluator_")
        self.final_dir = os.path.join(self.test_dir, "final")
        self.inv_dir = os.path.join(self.test_dir, "inventory")
        os.makedirs(self.final_dir, exist_ok=True)
        os.makedirs(self.inv_dir, exist_ok=True)

        # Write dummy inventory
        inv_path = os.path.join(self.inv_dir, "inventory.csv")
        with open(inv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["recording_id", "mapped_class", "model_exposure"])
            writer.writeheader()
            writer.writerow({"recording_id": "rec_01", "mapped_class": "red_billed_quelea", "model_exposure": "in_sample"})
            writer.writerow({"recording_id": "rec_02", "mapped_class": "non_target_bird", "model_exposure": "held_out_test"})

        # Write dummy annotations
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            # rec_01: 2 intervals, 1 assigned quelea, 1 unassigned
            writer.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "red_billed_quelea", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_TARGET", "evidence": "agreement",
                "comparison_status": "agreement", "model_exposure": "in_sample", "source_label": "red_billed_quelea"
            })
            writer.writerow({
                "recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "3.0",
                "assigned_target_class": "", "unassigned_reason": "neither_detected",
                "rule_applied": "RULE_NO_DETECTION", "evidence": "no_det",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "source_label": "red_billed_quelea"
            })
            # rec_02: 1 interval assigned non_target_bird
            writer.writerow({
                "recording_id": "rec_02", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "non_target_bird", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_NONTARGET", "evidence": "agreement",
                "comparison_status": "agreement", "model_exposure": "held_out_test", "source_label": "non_target_bird"
            })

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_evaluator_metrics_calculation(self):
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()

        self.assertEqual(report["total_intervals_evaluated"], 3)
        self.assertEqual(report["ground_truth_status"], "insufficient_independent_ground_truth")
        self.assertEqual(report["held_out_test_protection"]["status"], "strictly_protected")

        # Overall coverage: 2/3 = 0.6667
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 3)
        self.assertEqual(overall["assigned_intervals"], 2)
        self.assertEqual(overall["unassigned_intervals"], 1)
        self.assertAlmostEqual(overall["coverage"], 0.6667, places=3)
        self.assertAlmostEqual(overall["abstention_rate"], 0.3333, places=3)

        # In-sample metrics: 2 intervals, 1 assigned, 1 unassigned
        in_sample = report["stratified_by_exposure"]["in_sample"]
        self.assertEqual(in_sample["total_intervals"], 2)
        self.assertEqual(in_sample["coverage"], 0.5)
        self.assertEqual(in_sample["abstention_rate"], 0.5)

        # Held-out test metrics: 1 interval, 1 assigned
        test_m = report["stratified_by_exposure"]["held_out_test"]
        self.assertEqual(test_m["total_intervals"], 1)
        self.assertEqual(test_m["coverage"], 1.0)

        # Ground truth status and withheld precision/recall/F1
        self.assertEqual(report["thresholds_status"], "provisional")
        self.assertEqual(
            report["concordance_evaluation"]["precision_recall_f1_status"],
            "withheld_due_to_insufficient_ground_truth",
        )
        for cls, metrics in report["concordance_evaluation"]["per_class_metrics"].items():
            self.assertIsNone(metrics["precision"])
            self.assertIsNone(metrics["recall"])
            self.assertIsNone(metrics["f1_score"])

    def test_insufficient_audio_and_failures_excluded_from_denominator(self):
        """Verifies insufficient_audio and inference failures do not silently inflate denominators."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            # Append an insufficient audio record
            writer.writerow({
                "recording_id": "rec_01", "interval_start_sec": "3.0", "interval_end_sec": "3.15",
                "assigned_target_class": "", "unassigned_reason": "insufficient_audio",
                "rule_applied": "RULE_INSUFFICIENT_AUDIO", "evidence": "duration < 0.50s",
                "comparison_status": "insufficient_audio", "model_exposure": "in_sample", "source_label": "red_billed_quelea"
            })
            # Append an inference failure record
            writer.writerow({
                "recording_id": "rec_02", "interval_start_sec": "1.5", "interval_end_sec": "3.0",
                "assigned_target_class": "", "unassigned_reason": "inference_failure",
                "rule_applied": "RULE_INFERENCE_FAILURE", "evidence": "runner crash",
                "comparison_status": "inference_failed", "model_exposure": "held_out_test", "source_label": "non_target_bird"
            })

        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()

        self.assertEqual(report["total_intervals_evaluated"], 5)
        self.assertEqual(report["valid_processed_intervals"], 3)
        self.assertEqual(report["excluded_insufficient_audio_intervals"], 1)
        self.assertEqual(report["inference_failures"], 1)

        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 5)
        self.assertEqual(overall["valid_processed_intervals"], 3)
        self.assertEqual(overall["excluded_insufficient_audio"], 1)
        self.assertEqual(overall["inference_failures"], 1)
        self.assertEqual(overall["assigned_intervals"], 2)
        # Denominator is 3, NOT 5!
        self.assertAlmostEqual(overall["coverage"], 2 / 3, places=3)


    def test_held_out_test_protection_provenance_and_unverifiable_flag(self):
        """Verifies held_out_test reporting distinguishes declared policy from provenance and uses 'not_verifiable_from_run_artifacts'."""
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()

        prot = report["held_out_test_protection"]
        self.assertEqual(prot["policy_status"], "strictly_protected")
        self.assertEqual(prot["status"], "strictly_protected")
        self.assertIn("declared_policy", prot)
        self.assertEqual(prot["rules_or_thresholds_tuned_on_held_out_test"], "not_verifiable_from_run_artifacts")
        self.assertEqual(prot["historical_tuning_verification"], "not_verifiable_from_run_artifacts")

        # Provenance snapshot
        self.assertIn("provenance", prot)
        prov = prot["provenance"]
        self.assertIn("run_identifier", prov)
        self.assertIn("code_commit", prov)
        self.assertIn("threshold_values", prov)
        self.assertEqual(prov["threshold_values"]["single_model_target_threshold"], 0.70)
        self.assertEqual(prov["threshold_values"]["both_models_target_threshold"], 0.50)
        self.assertEqual(prov["threshold_values"]["rwandan_min_usable_audio_sec"], 0.50)


if __name__ == "__main__":
    unittest.main()
