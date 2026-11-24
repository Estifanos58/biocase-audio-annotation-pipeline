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
        self.assertEqual(prov["threshold_values"]["agreement_target_threshold"], 0.40)
        self.assertEqual(prov["threshold_values"]["both_models_target_threshold"], 0.40)
        self.assertEqual(prov["threshold_values"]["rwandan_min_usable_audio_sec"], 0.50)
        self.assertEqual(prov["threshold_values"]["rwandan_confidence_threshold"], 0.50)
        self.assertEqual(prov["threshold_values"]["birdnet_default_confidence_threshold"], 0.25)
        self.assertEqual(prov["threshold_values"]["birdnet_min_conf"], 0.05)

        snap = prov["configuration_snapshot"]
        self.assertEqual(snap["rwandan_model"]["confidence_threshold"], 0.50)
        self.assertEqual(snap["rwandan_model"]["min_usable_audio_sec"], 0.50)
        self.assertNotIn("target_class_threshold", snap["rwandan_model"])
        self.assertEqual(snap["birdnet"]["version"], "2.4.0")
        self.assertEqual(snap["birdnet"]["min_conf"], 0.05)
        self.assertEqual(snap["birdnet"]["default_confidence_threshold"], 0.25)


    def test_evaluator_valid_interval_with_target_assignment(self):
        """1. A valid interval with a target assignment."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "common_bulbul", "unassigned_reason": "",
                "rule_applied": "RULE_AGREEMENT_TARGET", "evidence": "agreement",
                "comparison_status": "agreement", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 1)
        self.assertEqual(overall["valid_processed_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"], 1)
        self.assertEqual(overall["unassigned_valid_intervals"], 0)
        self.assertEqual(overall["target_assignment_coverage"], 1.0)
        self.assertEqual(overall["abstention_rate"], 0.0)

    def test_evaluator_valid_interval_without_target_assignment(self):
        """2. A valid interval without a target assignment."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "", "unassigned_reason": "neither_detected",
                "rule_applied": "RULE_NO_DETECTION", "evidence": "no_det",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 1)
        self.assertEqual(overall["valid_processed_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"], 0)
        self.assertEqual(overall["unassigned_valid_intervals"], 1)
        self.assertEqual(overall["target_assignment_coverage"], 0.0)
        self.assertEqual(overall["abstention_rate"], 1.0)

    def test_evaluator_insufficient_audio_with_assigned_class_does_not_inflate(self):
        """3. An insufficient_audio interval that incorrectly contains an assigned class cannot inflate metrics."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            # 1 valid unassigned interval
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "", "unassigned_reason": "no_detection",
                "rule_applied": "RULE_NO_DETECTION", "evidence": "no_det",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
            # 1 insufficient audio interval that falsely has an assigned class
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "1.65",
                "assigned_target_class": "common_bulbul", "unassigned_reason": "",
                "rule_applied": "RULE_INSUFFICIENT_AUDIO", "evidence": "insufficient",
                "comparison_status": "insufficient_audio", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 2)
        self.assertEqual(overall["valid_processed_intervals"], 1)
        self.assertEqual(overall["excluded_insufficient_audio_intervals"], 1)
        # Excluded interval MUST NOT inflate assigned_valid_intervals or coverage!
        self.assertEqual(overall["assigned_valid_intervals"], 0)
        self.assertEqual(overall["unassigned_valid_intervals"], 1)
        self.assertEqual(overall["target_assignment_coverage"], 0.0)
        self.assertNotIn("common_bulbul", overall["class_distribution"])

    def test_evaluator_inference_failed_with_assigned_class_does_not_inflate(self):
        """4. An inference_failed interval that incorrectly contains an assigned class cannot inflate metrics."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "", "unassigned_reason": "no_detection",
                "rule_applied": "RULE_NO_DETECTION", "evidence": "no_det",
                "comparison_status": "no_detection", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "3.0",
                "assigned_target_class": "village_weaver", "unassigned_reason": "",
                "rule_applied": "RULE_INFERENCE_FAILURE", "evidence": "crash",
                "comparison_status": "inference_failed", "model_exposure": "in_sample", "source_label": "common_bulbul"
            })
        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 2)
        self.assertEqual(overall["valid_processed_intervals"], 1)
        self.assertEqual(overall["inference_failure_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"], 0)
        self.assertEqual(overall["unassigned_valid_intervals"], 1)
        self.assertEqual(overall["target_assignment_coverage"], 0.0)
        self.assertNotIn("village_weaver", overall["class_distribution"])

    def test_evaluator_mixture_of_intervals(self):
        """5. A mixture of valid, insufficient, and failed intervals."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            # 2 valid assigned
            w.writerow({"recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_target_class": "red_billed_quelea", "comparison_status": "agreement", "model_exposure": "in_sample"})
            w.writerow({"recording_id": "rec_01", "interval_start_sec": "1.5", "interval_end_sec": "3.0", "assigned_target_class": "village_weaver", "comparison_status": "agreement", "model_exposure": "in_sample"})
            # 1 valid unassigned
            w.writerow({"recording_id": "rec_02", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_target_class": "", "comparison_status": "no_detection", "model_exposure": "in_sample"})
            # 2 insufficient audio (one erroneously with class)
            w.writerow({"recording_id": "rec_02", "interval_start_sec": "1.5", "interval_end_sec": "1.7", "assigned_target_class": "common_bulbul", "comparison_status": "insufficient_audio", "model_exposure": "in_sample"})
            w.writerow({"recording_id": "rec_03", "interval_start_sec": "2.8", "interval_end_sec": "3.0", "assigned_target_class": "", "comparison_status": "insufficient_audio", "model_exposure": "in_sample"})
            # 1 inference failed
            w.writerow({"recording_id": "rec_03", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_target_class": "red_billed_quelea", "comparison_status": "inference_failed", "model_exposure": "in_sample"})

        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 6)
        self.assertEqual(overall["valid_processed_intervals"], 3)
        self.assertEqual(overall["excluded_insufficient_audio_intervals"], 2)
        self.assertEqual(overall["inference_failure_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"], 2)
        self.assertEqual(overall["unassigned_valid_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"] + overall["unassigned_valid_intervals"], overall["valid_processed_intervals"])
        self.assertAlmostEqual(overall["target_assignment_coverage"], 2 / 3, places=4)
        self.assertAlmostEqual(overall["abstention_rate"], 1 / 3, places=4)

    def test_evaluator_zero_valid_intervals(self):
        """6. Zero valid intervals handled without division errors."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label"
            ])
            w.writeheader()
            w.writerow({"recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "0.1", "assigned_target_class": "", "comparison_status": "insufficient_audio", "model_exposure": "in_sample"})
            w.writerow({"recording_id": "rec_02", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_target_class": "", "comparison_status": "inference_failed", "model_exposure": "in_sample"})

        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        self.assertEqual(overall["total_intervals"], 2)
        self.assertEqual(overall["valid_processed_intervals"], 0)
        self.assertEqual(overall["assigned_valid_intervals"], 0)
        self.assertEqual(overall["unassigned_valid_intervals"], 0)
        self.assertEqual(overall["target_assignment_coverage"], 0.0)
        self.assertEqual(overall["abstention_rate"], 0.0)

    def test_evaluator_multiple_annotations_per_interval_counted_once(self):
        """7. Multiple annotation records associated with one interval are counted exactly once."""
        anno_path = os.path.join(self.final_dir, "automated_annotations.csv")
        with open(anno_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "recording_id", "interval_start_sec", "interval_end_sec",
                "assigned_target_class", "unassigned_reason", "rule_applied",
                "evidence", "comparison_status", "model_exposure", "source_label", "comparison_id"
            ])
            w.writeheader()
            # 2 rows with same interval and comparison_id
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "common_bulbul", "comparison_status": "agreement",
                "model_exposure": "in_sample", "comparison_id": "rec_01_c001"
            })
            w.writerow({
                "recording_id": "rec_01", "interval_start_sec": "0.0", "interval_end_sec": "1.5",
                "assigned_target_class": "", "comparison_status": "agreement",
                "model_exposure": "in_sample", "comparison_id": "rec_01_c001"
            })

        evaluator = PipelineEvaluator(self.test_dir)
        report = evaluator.run_evaluation()
        overall = report["overall_metrics"]
        # Exactly 1 unique interval
        self.assertEqual(overall["total_intervals"], 1)
        self.assertEqual(overall["valid_processed_intervals"], 1)
        self.assertEqual(overall["assigned_valid_intervals"], 1)
        self.assertEqual(overall["unassigned_valid_intervals"], 0)
        self.assertEqual(overall["target_assignment_coverage"], 1.0)

    def test_evaluator_effective_thresholds_provenance_integration(self):
        """Verifies effective thresholds are retrieved from RuleEngine without silent discrepancy."""
        from annotation_pipeline.src.annotation.rule_engine import RuleEngine
        custom_cfg = {
            "agreement_target_threshold": 0.45,
            "agreement_nontarget_threshold": 0.35,
            "strong_agreement_threshold": 0.75,
            "single_model_target_threshold": 0.72,
            "single_model_nontarget_threshold": 0.62,
            "other_ambiguity_threshold": 0.58,
            "environment_sound_threshold": 0.44,
        }
        engine = RuleEngine(config=custom_cfg)
        evaluator = PipelineEvaluator(self.test_dir, rule_engine=engine)
        report = evaluator.run_evaluation()

        prov = report["held_out_test_protection"]["provenance"]
        thresh = prov["threshold_values"]
        self.assertEqual(thresh["agreement_target_threshold"], 0.45)
        self.assertEqual(thresh["both_models_target_threshold"], 0.45)
        self.assertEqual(thresh["strong_agreement_threshold"], 0.75)
        self.assertEqual(thresh["single_model_target_threshold"], 0.72)
        self.assertEqual(thresh["single_model_nontarget_threshold"], 0.62)
        self.assertEqual(thresh["other_ambiguity_threshold"], 0.58)
        self.assertEqual(thresh["environment_sound_threshold"], 0.44)
        self.assertIn("git_branch", prov)
        self.assertIn("git_working_tree_clean", prov)

    def test_evaluator_unavailable_threshold_provenance_when_rule_engine_missing(self):
        """Verifies evaluator explicitly reports threshold provenance as unavailable without silent hardcoded fallbacks."""
        # Point to a nonexistent config file so neither config nor default file is used
        evaluator = PipelineEvaluator(self.test_dir, config_path=os.path.join(self.test_dir, "nonexistent_config.json"))
        report = evaluator.run_evaluation()

        self.assertEqual(report["threshold_provenance_status"], "unavailable")
        self.assertEqual(report["thresholds_status"], "unavailable")
        prov = report["held_out_test_protection"]["provenance"]
        self.assertEqual(prov["threshold_provenance_status"], "unavailable")
        self.assertEqual(prov["threshold_values"].get("status"), "unavailable")
        self.assertEqual(prov["threshold_values"].get("reason"), "effective_thresholds_unavailable_from_rule_engine")
        # Ensure no silent hardcoded numbers like 0.40 are fabricated
        self.assertNotIn("agreement_target_threshold", prov["threshold_values"])

    def test_evaluator_raises_error_when_require_rule_engine_is_true(self):
        """Verifies evaluator raises RuntimeError when require_rule_engine=True and thresholds cannot be obtained."""
        evaluator = PipelineEvaluator(
            self.test_dir,
            config_path=os.path.join(self.test_dir, "nonexistent_config.json"),
            require_rule_engine=True,
        )
        with self.assertRaises(RuntimeError) as ctx:
            evaluator.run_evaluation()
        self.assertIn("Effective thresholds could not be obtained", str(ctx.exception))

    def test_configuration_snapshot_and_effective_thresholds_from_config(self):
        """Verifies evaluator snapshots config keys accurately and records effective model thresholds."""
        custom_cfg = {
            "rwandan_model": {
                "confidence_threshold": 0.55,
                "min_usable_audio_sec": 0.65,
            },
            "birdnet": {
                "version": "2.4.0",
                "min_conf": 0.08,
                "default_confidence_threshold": 0.35,
            },
            "annotation_rules": {
                "agreement_target_threshold": 0.42,
                "agreement_nontarget_threshold": 0.32,
                "strong_agreement_threshold": 0.72,
                "single_model_target_threshold": 0.68,
                "single_model_nontarget_threshold": 0.58,
                "other_ambiguity_threshold": 0.62,
                "environment_sound_threshold": 0.38,
            },
        }
        cfg_path = os.path.join(self.test_dir, "custom_pipeline_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(custom_cfg, f)

        evaluator = PipelineEvaluator(self.test_dir, config_path=cfg_path)
        report = evaluator.run_evaluation()

        prov = report["provenance"]
        snapshot = prov["configuration_snapshot"]

        # 1. Rwandan config snapshot reads confidence_threshold, not target_class_threshold
        self.assertIn("confidence_threshold", snapshot["rwandan_model"])
        self.assertEqual(snapshot["rwandan_model"]["confidence_threshold"], 0.55)
        self.assertEqual(snapshot["rwandan_model"]["min_usable_audio_sec"], 0.65)
        self.assertNotIn("target_class_threshold", snapshot["rwandan_model"])

        # 4. BirdNET snapshot records version, min_conf, and default_confidence_threshold
        self.assertEqual(snapshot["birdnet"]["version"], "2.4.0")
        self.assertEqual(snapshot["birdnet"]["min_conf"], 0.08)
        self.assertEqual(snapshot["birdnet"]["default_confidence_threshold"], 0.35)

        # 2, 3, 4. Effective model thresholds in threshold_values
        thresh = prov["threshold_values"]
        self.assertEqual(thresh["rwandan_confidence_threshold"], 0.55)
        self.assertEqual(thresh["rwandan_min_usable_audio_sec"], 0.65)
        self.assertEqual(thresh["birdnet_default_confidence_threshold"], 0.35)
        self.assertEqual(thresh["birdnet_min_conf"], 0.08)

        # 5. Existing RuleEngine thresholds remain present and unchanged
        self.assertEqual(thresh["agreement_target_threshold"], 0.42)
        self.assertEqual(thresh["agreement_nontarget_threshold"], 0.32)
        self.assertEqual(thresh["strong_agreement_threshold"], 0.72)
        self.assertEqual(thresh["single_model_target_threshold"], 0.68)
        self.assertEqual(thresh["single_model_nontarget_threshold"], 0.58)
        self.assertEqual(thresh["other_ambiguity_threshold"], 0.62)
        self.assertEqual(thresh["environment_sound_threshold"], 0.38)
        self.assertEqual(thresh["both_models_target_threshold"], 0.42)

    def test_configuration_snapshot_and_thresholds_missing_keys_handled(self):
        """Verifies missing config keys are handled consistently with existing error policy (None without crashing)."""
        sparse_cfg = {
            "rwandan_model": {},
            "birdnet": {},
            "annotation_rules": {},
        }
        cfg_path = os.path.join(self.test_dir, "sparse_pipeline_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(sparse_cfg, f)

        evaluator = PipelineEvaluator(self.test_dir, config_path=cfg_path)
        report = evaluator.run_evaluation()

        prov = report["provenance"]
        snapshot = prov["configuration_snapshot"]

        self.assertIsNone(snapshot["rwandan_model"]["confidence_threshold"])
        self.assertIsNone(snapshot["rwandan_model"]["min_usable_audio_sec"])
        self.assertNotIn("target_class_threshold", snapshot["rwandan_model"])
        self.assertIsNone(snapshot["birdnet"]["version"])
        self.assertIsNone(snapshot["birdnet"]["min_conf"])
        self.assertIsNone(snapshot["birdnet"]["default_confidence_threshold"])

        thresh = prov["threshold_values"]
        self.assertIsNone(thresh["rwandan_confidence_threshold"])
        self.assertIsNone(thresh["rwandan_min_usable_audio_sec"])
        self.assertIsNone(thresh["birdnet_default_confidence_threshold"])
        self.assertIsNone(thresh["birdnet_min_conf"])
        # RuleEngine defaults apply for rule thresholds
        self.assertEqual(thresh["agreement_target_threshold"], 0.40)
        self.assertEqual(thresh["strong_agreement_threshold"], 0.70)


if __name__ == "__main__":
    unittest.main()
