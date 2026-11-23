"""End-to-end pipeline integration tests with clean temporary directory."""

import csv
import json
import os
import tempfile
import unittest

from annotation_pipeline.src.annotation.rule_engine import RuleEngine
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetPrediction
from annotation_pipeline.src.comparison.model_comparator import ModelComparator
from annotation_pipeline.src.comparison.time_aligner import TimeAligner
from annotation_pipeline.src.evaluation.evaluator import PipelineEvaluator
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanPrediction
from annotation_pipeline.src.validation.validator import PipelineValidator


class TestPipelineIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="pipeline_integration_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_end_to_end_pipeline_flow(self):
        """Tests complete pipeline stages from predictions to validation and evaluation."""
        inv_dir = os.path.join(self.tmp_dir, "inventory")
        comp_dir = os.path.join(self.tmp_dir, "comparison")
        final_dir = os.path.join(self.tmp_dir, "final")
        os.makedirs(inv_dir, exist_ok=True)
        os.makedirs(comp_dir, exist_ok=True)
        os.makedirs(final_dir, exist_ok=True)

        # 1. Create mock inventory
        inv_csv = os.path.join(inv_dir, "inventory.csv")
        with open(inv_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "recording_id", "file_path", "source", "source_class", "species",
                "mapped_class", "original_split", "model_exposure", "effective_duration_sec"
            ])
            writer.writeheader()
            writer.writerow({
                "recording_id": "rec_001",
                "file_path": "corpus/rec_001.wav",
                "source": "rwandan_edge_impulse",
                "source_class": "RedBilledQuelea",
                "species": "Quelea quelea",
                "mapped_class": "red_billed_quelea",
                "original_split": "training",
                "model_exposure": "in_sample",
                "effective_duration_sec": 3.0,
            })

        # 2. Mock model predictions and export raw prediction CSVs
        b_dir = os.path.join(self.tmp_dir, "birdnet")
        r_dir = os.path.join(self.tmp_dir, "rwandan")
        os.makedirs(b_dir, exist_ok=True)
        os.makedirs(r_dir, exist_ok=True)

        r_preds = [
            RwandanPrediction(
                recording_id="rec_001",
                file_path="corpus/rec_001.wav",
                start_sec=0.0,
                end_sec=1.5,
                window_index=0,
                is_padded=False,
                padding_samples=0,
                bulbul_score=0.01,
                chubbs_cis_score=0.01,
                comwaxbill_score=0.01,
                other_score=0.02,
                red_billed_quelea_score=0.92,
                village_weaver_score=0.02,
                wbrchat_score=0.01,
                yellow_fronted_canary_score=0.0,
                winning_index=4,
                winning_class="RedBilledQuelea",
                winning_score=0.92,
                mapped_target_class="red_billed_quelea",
                model_version="v9",
                model_exposure="in_sample",
                dsp_time_ms=10.0,
                classification_time_ms=5.0,
                status="ok",
            ),
            RwandanPrediction(
                recording_id="rec_001",
                file_path="corpus/rec_001.wav",
                start_sec=1.5,
                end_sec=3.0,
                window_index=1,
                is_padded=False,
                padding_samples=0,
                bulbul_score=0.01,
                chubbs_cis_score=0.01,
                comwaxbill_score=0.01,
                other_score=0.02,
                red_billed_quelea_score=0.88,
                village_weaver_score=0.05,
                wbrchat_score=0.02,
                yellow_fronted_canary_score=0.0,
                winning_index=4,
                winning_class="RedBilledQuelea",
                winning_score=0.88,
                mapped_target_class="red_billed_quelea",
                model_version="v9",
                model_exposure="in_sample",
                dsp_time_ms=10.0,
                classification_time_ms=5.0,
                status="ok",
            ),
        ]

        b_preds = [
            BirdNetPrediction(
                recording_id="rec_001",
                file_path="corpus/rec_001.wav",
                start_sec=0.0,
                end_sec=3.0,
                scientific_name="Quelea quelea",
                common_name="Red-billed Quelea",
                confidence=0.85,
                mapped_target_class="red_billed_quelea",
                is_target_species=True,
                detection_status="detected",
                model_version="2.4.0",
                inference_config="{}",
            )
        ]

        # Export predictions for validator
        from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter
        from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
        RwandanAdapter.export_predictions_csv(r_preds, os.path.join(r_dir, "rwandan_model_predictions.csv"))
        BirdNetAdapter().export_predictions_csv(b_preds, os.path.join(b_dir, "birdnet_predictions.csv"))

        # 3. Temporal alignment
        aligner = TimeAligner()
        pairs = aligner.align_recording_predictions(
            recording_id="rec_001",
            file_path="corpus/rec_001.wav",
            rwandan_predictions=r_preds,
            birdnet_predictions=b_preds,
        )
        self.assertEqual(len(pairs), 2)
        # Check shorter-window coverage
        self.assertAlmostEqual(pairs[0].shorter_window_coverage, 1.0)
        self.assertAlmostEqual(pairs[1].shorter_window_coverage, 1.0)

        # 4. Model comparison
        comparator = ModelComparator()
        comparisons = [comparator.compare_pair(p, source="rwandan_edge_impulse", source_label="red_billed_quelea") for p in pairs]
        comp_csv = os.path.join(comp_dir, "model_comparison.csv")
        comparator.export_comparisons_csv(comparisons, comp_csv)
        self.assertTrue(os.path.exists(comp_csv))

        # Check candidate preservation and independent agreement
        self.assertTrue(comparisons[0].agreement)
        self.assertEqual(comparisons[0].comparison_status, "agreement")
        self.assertIn("Quelea quelea", comparisons[0].birdnet_candidates_json)

        # 5. Rule engine annotation
        engine = RuleEngine()
        annotations = [engine.annotate(c) for c in comparisons]
        anno_csv = os.path.join(final_dir, "automated_annotations.csv")
        engine.export_annotations_csv(annotations, anno_csv)
        self.assertTrue(os.path.exists(anno_csv))
        self.assertEqual(annotations[0].assigned_target_class, "red_billed_quelea")
        self.assertEqual(annotations[0].rule_applied, "RULE_AGREEMENT_TARGET")

        # 6. Pipeline validation
        validator = PipelineValidator(self.tmp_dir)
        val_res = validator.validate_all()
        val_json = os.path.join(final_dir, "validation_report.json")
        validator.export_report_json(val_res, val_json)
        self.assertTrue(val_res.is_valid)

        # 7. Evaluation
        evaluator = PipelineEvaluator(self.tmp_dir)
        eval_report = evaluator.run_evaluation()
        self.assertEqual(eval_report["overall_metrics"]["coverage"], 1.0)
        self.assertEqual(eval_report["overall_metrics"]["abstention_rate"], 0.0)
        self.assertIn("in_sample", eval_report["stratified_by_exposure"])


if __name__ == "__main__":
    unittest.main()
