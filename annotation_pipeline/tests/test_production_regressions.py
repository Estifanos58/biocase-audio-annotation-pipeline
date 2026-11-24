"""Regression tests for defects found in run_full_production_002."""

import unittest

from annotation_pipeline.src.annotation.rule_engine import RuleEngine
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetPrediction
from annotation_pipeline.src.comparison.model_comparator import ModelComparator
from annotation_pipeline.src.comparison.time_aligner import AlignedWindowPair
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanPrediction


class TestProductionRegressions(unittest.TestCase):

    def setUp(self):
        self.comparator = ModelComparator(
            birdnet_confidence_threshold=0.25,
            rwandan_confidence_threshold=0.50,
        )
        self.engine = RuleEngine()

    def _make_environment_pair(self):
        recording_id = "rec_production_regression"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.001,
            chubbs_cis_score=0.001,
            comwaxbill_score=0.001,
            other_score=0.001,
            red_billed_quelea_score=0.001,
            village_weaver_score=0.001,
            wbrchat_score=0.001,
            yellow_fronted_canary_score=0.4979,
            winning_index=7,
            winning_class="Yellow-fronted Canary",
            winning_score=0.4979,
            mapped_target_class="non_target_bird",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )

        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Power tools",
            common_name="Power tools",
            confidence=0.493,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )

        candidates = [
            {
                "scientific_name": "Power tools",
                "common_name": "Power tools",
                "confidence": 0.493,
                "mapped_target_class": "environment_sounds",
            },
            {
                "scientific_name": "Gun",
                "common_name": "Gun",
                "confidence": 0.480,
                "mapped_target_class": "environment_sounds",
            },
        ]

        return AlignedWindowPair(
            comparison_id="comp_production_regression",
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=candidates,
        )

    def test_subthreshold_rwandan_class_does_not_become_bird_evidence(self):
        """A Rwandan score below 0.50 must not be exposed as accepted bird support."""
        pair = self._make_environment_pair()

        comp = self.comparator.compare_pair(
            pair,
            source="xeno_canto",
            source_label="",
        )

        self.assertEqual(comp.rwandan_winning_class, "Yellow-fronted Canary")
        self.assertAlmostEqual(comp.rwandan_winning_score, 0.4979)
        self.assertEqual(comp.rwandan_mapped_class, "")
        self.assertFalse(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)
        self.assertEqual(comp.acoustic_scene_type, "pure_environment")
        self.assertEqual(comp.comparison_status, "pure_environment")

    def test_external_environment_detection_is_not_bird_support(self):
        """An environmental BirdNET class must not trigger external bird support."""
        pair = self._make_environment_pair()

        comp = self.comparator.compare_pair(
            pair,
            source="xeno_canto",
            source_label="",
        )

        self.assertNotEqual(comp.comparison_status, "single_model_support")
        self.assertEqual(comp.comparison_status, "pure_environment")

        ann = self.engine.annotate(comp)

        self.assertEqual(ann.acoustic_scene_type, "pure_environment")
        self.assertEqual(ann.assigned_target_class, "environment_sounds")
        self.assertEqual(ann.rule_applied, "RULE_POSITIVE_ENVIRONMENT_ASSIGNED")
        self.assertFalse(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)

    def test_rule_engine_does_not_reinterpret_raw_rwandan_mapping(self):
        """The rule engine must trust explicit comparator bird evidence, not raw mappings."""
        from dataclasses import replace

        comp = self.comparator.compare_pair(
            self._make_environment_pair(),
            source="xeno_canto",
            source_label="",
        )

        # Simulate an older comparison row carrying the raw Rwandan mapping.
        legacy_like_comp = replace(
            comp,
            rwandan_mapped_class="non_target_bird",
            has_bird_evidence=False,
        )

        ann = self.engine.annotate(legacy_like_comp)

        self.assertEqual(ann.acoustic_scene_type, "pure_environment")
        self.assertEqual(ann.assigned_target_class, "environment_sounds")
        self.assertFalse(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)

    def test_valid_birdnet_bird_candidate_contributes_bird_support(self):
        """A valid bird-class candidate must contribute bird support and not be suppressed."""
        recording_id = "rec_production_regression_bird_cand"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.001,
            chubbs_cis_score=0.001,
            comwaxbill_score=0.001,
            other_score=0.001,
            red_billed_quelea_score=0.001,
            village_weaver_score=0.001,
            wbrchat_score=0.001,
            yellow_fronted_canary_score=0.4979,
            winning_index=7,
            winning_class="Yellow-fronted Canary",
            winning_score=0.4979,
            mapped_target_class="non_target_bird",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )

        # Primary BirdNET prediction is environmental, but candidate list contains Village Weaver
        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Power tools",
            common_name="Power tools",
            confidence=0.493,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )

        candidates = [
            {
                "scientific_name": "Power tools",
                "common_name": "Power tools",
                "confidence": 0.493,
                "mapped_target_class": "environment_sounds",
            },
            {
                "scientific_name": "Ploceus cucullatus",
                "common_name": "Village Weaver",
                "confidence": 0.720,
                "mapped_target_class": "village_weaver",
            },
        ]

        pair = AlignedWindowPair(
            comparison_id="comp_production_regression_cand",
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(
            pair,
            source="xeno_canto",
            source_label="village_weaver",
        )

        self.assertEqual(comp.rwandan_mapped_class, "")
        self.assertTrue(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)
        self.assertEqual(comp.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertEqual(comp.comparison_status, "single_model_support")

        ann = self.engine.annotate(comp)

        self.assertEqual(ann.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertEqual(ann.assigned_target_class, "village_weaver")
        self.assertEqual(ann.rule_applied, "RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG")
        self.assertTrue(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)

    def test_mixed_bird_and_environmental_evidence_preserved(self):
        """Mixed scenes with both valid bird and environmental candidates preserve evidence."""
        recording_id = "rec_production_regression_mixed"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.01,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.05,
            red_billed_quelea_score=0.01,
            village_weaver_score=0.85,
            winning_index=5,
            winning_class="VillageWeaver",
            winning_score=0.85,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            mapped_target_class="village_weaver",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )

        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Power tools",
            common_name="Power tools",
            confidence=0.50,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )

        candidates = [
            {
                "scientific_name": "Power tools",
                "common_name": "Power tools",
                "confidence": 0.50,
                "mapped_target_class": "environment_sounds",
            },
            {
                "scientific_name": "Ploceus cucullatus",
                "common_name": "Village Weaver",
                "confidence": 0.60,
                "mapped_target_class": "village_weaver",
            },
        ]

        pair = AlignedWindowPair(
            comparison_id="comp_production_regression_mixed",
            recording_id=recording_id,
            file_path="corpus/test_environment.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(
            pair,
            source="xeno_canto",
            source_label="village_weaver",
        )

        self.assertEqual(comp.rwandan_mapped_class, "village_weaver")
        self.assertTrue(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)
        self.assertEqual(comp.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertEqual(comp.comparison_status, "agreement")
        self.assertTrue(comp.agreement)

        ann = self.engine.annotate(comp)

        self.assertEqual(ann.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertEqual(ann.assigned_target_class, "village_weaver")
        self.assertEqual(ann.rule_applied, "RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT")
        self.assertTrue(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)
        self.assertIn("Power tools", ann.environmental_conditions)

    def test_insufficient_rwandan_audio_early_branch(self):
        """A Rwandan prediction with insufficient_audio must not raise UnboundLocalError and must export empty mapping."""
        recording_id = "rec_test_insufficient"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_insufficient.mp3",
            start_sec=0.0,
            end_sec=0.4,
            window_index=0,
            is_padded=True,
            padding_samples=35200,
            bulbul_score=0.0,
            chubbs_cis_score=0.0,
            comwaxbill_score=0.0,
            other_score=0.0,
            red_billed_quelea_score=0.0,
            village_weaver_score=0.85,
            wbrchat_score=0.0,
            yellow_fronted_canary_score=0.0,
            winning_index=5,
            winning_class="VillageWeaver",
            winning_score=0.85,
            mapped_target_class="village_weaver",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=0.0,
            classification_time_ms=0.0,
            status="insufficient_audio",
        )

        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_insufficient.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="none",
            common_name="none",
            confidence=0.0,
            mapped_target_class="",
            is_target_species=False,
            detection_status="no_detection",
            model_version="2.4.0",
            inference_config="{}",
        )

        pair = AlignedWindowPair(
            comparison_id="comp_test_insufficient",
            recording_id=recording_id,
            file_path="corpus/test_insufficient.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=0.4,
            temporal_overlap_sec=0.4,
            temporal_iou=0.133,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=[],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto")

        self.assertEqual(comp.comparison_status, "insufficient_audio")
        self.assertEqual(comp.rwandan_mapped_class, "")
        self.assertFalse(comp.has_bird_evidence)
        self.assertFalse(comp.has_environmental_evidence)
        self.assertEqual(comp.acoustic_scene_type, "unknown")
        self.assertFalse(comp.agreement)

    def test_rwandan_inference_failed_early_branch(self):
        """A Rwandan prediction with inference_failed must export an empty mapped class."""
        recording_id = "rec_test_rwandan_failed"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_failed.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.0,
            chubbs_cis_score=0.0,
            comwaxbill_score=0.0,
            other_score=0.0,
            red_billed_quelea_score=0.0,
            village_weaver_score=0.90,
            wbrchat_score=0.0,
            yellow_fronted_canary_score=0.0,
            winning_index=5,
            winning_class="VillageWeaver",
            winning_score=0.90,
            mapped_target_class="village_weaver",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=0.0,
            classification_time_ms=0.0,
            status="inference_failed",
        )

        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_failed.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="none",
            common_name="none",
            confidence=0.0,
            mapped_target_class="",
            is_target_species=False,
            detection_status="no_detection",
            model_version="2.4.0",
            inference_config="{}",
        )

        pair = AlignedWindowPair(
            comparison_id="comp_test_rwandan_failed",
            recording_id=recording_id,
            file_path="corpus/test_failed.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=[],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto")

        self.assertEqual(comp.comparison_status, "inference_failed")
        self.assertEqual(comp.rwandan_mapped_class, "")
        self.assertFalse(comp.has_bird_evidence)
        self.assertFalse(comp.has_environmental_evidence)
        self.assertEqual(comp.acoustic_scene_type, "unknown")
        self.assertFalse(comp.agreement)

    def test_birdnet_inference_failed_preserves_valid_rwandan_mapping(self):
        """When BirdNET inference fails, valid threshold-qualified Rwandan mapping is preserved for auditability."""
        recording_id = "rec_test_birdnet_failed"

        rwandan = RwandanPrediction(
            recording_id=recording_id,
            file_path="corpus/test_valid_rw.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.0,
            chubbs_cis_score=0.0,
            comwaxbill_score=0.0,
            other_score=0.0,
            red_billed_quelea_score=0.0,
            village_weaver_score=0.85,
            wbrchat_score=0.0,
            yellow_fronted_canary_score=0.0,
            winning_index=5,
            winning_class="VillageWeaver",
            winning_score=0.85,
            mapped_target_class="village_weaver",
            model_version="FarmMonitoring_2024_Cloned_v9_float32",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )

        birdnet = BirdNetPrediction(
            recording_id=recording_id,
            file_path="corpus/test_valid_rw.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="none",
            common_name="none",
            confidence=0.0,
            mapped_target_class="",
            is_target_species=False,
            detection_status="inference_failed",
            model_version="2.4.0",
            inference_config="{}",
        )

        pair = AlignedWindowPair(
            comparison_id="comp_test_birdnet_failed",
            recording_id=recording_id,
            file_path="corpus/test_valid_rw.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=rwandan,
            birdnet_pred=birdnet,
            birdnet_candidates=[],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto")

        self.assertEqual(comp.comparison_status, "inference_failed")
        self.assertEqual(comp.rwandan_mapped_class, "village_weaver")
        self.assertEqual(comp.rwandan_winning_class, "VillageWeaver")
        self.assertAlmostEqual(comp.rwandan_winning_score, 0.85)
        self.assertEqual(comp.birdnet_detection_status, "inference_failed")
        self.assertFalse(comp.agreement)


if __name__ == "__main__":
    unittest.main()
