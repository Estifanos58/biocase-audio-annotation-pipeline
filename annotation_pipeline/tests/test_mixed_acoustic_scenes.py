"""Unit tests for Mixed Acoustic Scenes and Non-Override Priority Logic.

Verifies that:
1. Bird calls remain detectable when wind, rain, engine or other environmental sounds are present.
2. Environmental sounds do not override positive bird evidence.
3. Simultaneous bird and environmental evidence is preserved in explicit metadata.
4. Downstream mapping cleanly distinguishes bird_activity from environmental_noise.
"""

import json
import unittest

from annotation_pipeline.src.annotation.rule_engine import RuleEngine
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetPrediction
from annotation_pipeline.src.comparison.model_comparator import ComparisonRecord, ModelComparator
from annotation_pipeline.src.comparison.time_aligner import AlignedWindowPair
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanPrediction


class TestMixedAcousticScenes(unittest.TestCase):
    def setUp(self):
        self.comparator = ModelComparator(
            birdnet_confidence_threshold=0.25,
            rwandan_confidence_threshold=0.50,
        )
        self.engine = RuleEngine()

    def test_bird_call_in_engine_noise_detected(self):
        """Bird call with engine noise: BirdNET detects Engine + Quelea, Rwandan detects Quelea -> Quelea assigned."""
        b_pred = BirdNetPrediction(
            recording_id="rec_mix_01",
            file_path="corpus/mix_engine.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Engine",
            common_name="Engine",
            confidence=0.65,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        candidates = [
            {
                "scientific_name": "Engine",
                "common_name": "Engine",
                "confidence": 0.65,
                "mapped_target_class": "environment_sounds",
                "detection_status": "detected",
            },
            {
                "scientific_name": "Quelea quelea",
                "common_name": "Red-billed Quelea",
                "confidence": 0.60,
                "mapped_target_class": "red_billed_quelea",
                "detection_status": "detected",
            },
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_mix_01",
            file_path="corpus/mix_engine.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.01,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.05,
            red_billed_quelea_score=0.90,
            village_weaver_score=0.01,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            winning_index=4,
            winning_class="RedBilledQuelea",
            winning_score=0.90,
            mapped_target_class="red_billed_quelea",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_mix_01",
            recording_id="rec_mix_01",
            file_path="corpus/mix_engine.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair, source="external", source_label="red_billed_quelea")
        self.assertEqual(comp.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertTrue(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)
        self.assertIn("Engine", comp.environmental_conditions)
        self.assertEqual(comp.comparison_status, "agreement")
        self.assertTrue(comp.agreement)

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "red_billed_quelea")
        self.assertEqual(ann.rule_applied, "RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT")
        self.assertTrue(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)
        self.assertIn("Engine", ann.environmental_conditions)
        self.assertIn("environmental noise", ann.evidence)

    def test_bird_call_in_power_tools_noise_detected(self):
        """Bird call with power tools noise: BirdNET detects Power tools + Weaver -> Weaver assigned."""
        b_pred = BirdNetPrediction(
            recording_id="rec_mix_02",
            file_path="corpus/mix_powertools.wav",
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
                "detection_status": "detected",
            },
            {
                "scientific_name": "Ploceus cucullatus",
                "common_name": "Village Weaver",
                "confidence": 0.70,
                "mapped_target_class": "village_weaver",
                "detection_status": "detected",
            },
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_mix_02",
            file_path="corpus/mix_powertools.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.01,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.10,
            red_billed_quelea_score=0.02,
            village_weaver_score=0.85,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            winning_index=5,
            winning_class="VillageWeaver",
            winning_score=0.85,
            mapped_target_class="village_weaver",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_mix_02",
            recording_id="rec_mix_02",
            file_path="corpus/mix_rain.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertTrue(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "village_weaver")
        self.assertEqual(ann.rule_applied, "RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT")
        self.assertTrue(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)

    def test_strong_rwandan_bird_with_pure_environmental_birdnet(self):
        """BirdNET detects only Engine noise, Rwandan model detects strong Bulbul -> Bulbul assigned."""
        b_pred = BirdNetPrediction(
            recording_id="rec_mix_03",
            file_path="corpus/mix_engine_only.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Engine",
            common_name="Engine",
            confidence=0.55,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        candidates = [
            {
                "scientific_name": "Engine",
                "common_name": "Engine",
                "confidence": 0.55,
                "mapped_target_class": "environment_sounds",
                "detection_status": "detected",
            }
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_mix_03",
            file_path="corpus/mix_engine_only.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.88,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.08,
            red_billed_quelea_score=0.01,
            village_weaver_score=0.01,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            winning_index=0,
            winning_class="Bulbul",
            winning_score=0.88,
            mapped_target_class="common_bulbul",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_mix_03",
            recording_id="rec_mix_03",
            file_path="corpus/mix_engine_only.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "mixed_bird_and_environment")
        self.assertTrue(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "common_bulbul")
        self.assertEqual(ann.rule_applied, "RULE_MIXED_SCENE_RWANDAN_BIRD_STRONG")
        self.assertTrue(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)
        self.assertIn("Engine", ann.environmental_conditions)

    def test_pure_environmental_sound_positive_detection_assigned(self):
        """Positive environmental sound (Engine conf=0.75 >= 0.40) without bird call -> assigned environment_sounds."""
        b_pred = BirdNetPrediction(
            recording_id="rec_env_01",
            file_path="corpus/pure_env.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Engine",
            common_name="Engine",
            confidence=0.75,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        candidates = [
            {
                "scientific_name": "Engine",
                "common_name": "Engine",
                "confidence": 0.75,
                "mapped_target_class": "environment_sounds",
                "detection_status": "detected",
            }
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_env_01",
            file_path="corpus/pure_env.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.02,
            chubbs_cis_score=0.02,
            comwaxbill_score=0.02,
            other_score=0.85,
            red_billed_quelea_score=0.02,
            village_weaver_score=0.02,
            wbrchat_score=0.02,
            yellow_fronted_canary_score=0.02,
            winning_index=3,
            winning_class="Other",
            winning_score=0.85,
            mapped_target_class="",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_env_01",
            recording_id="rec_env_01",
            file_path="corpus/pure_env.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "pure_environment")
        self.assertFalse(comp.has_bird_evidence)
        self.assertTrue(comp.has_environmental_evidence)

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "environment_sounds")
        self.assertEqual(ann.rule_applied, "RULE_POSITIVE_ENVIRONMENT_ASSIGNED")
        self.assertFalse(ann.bird_activity_detected)
        self.assertTrue(ann.environmental_noise_detected)
        self.assertIn("Engine", ann.evidence)

    def test_pure_environmental_sound_below_confidence_unassigned(self):
        """Environmental sound below confidence threshold (conf=0.25 < 0.40) -> left unassigned."""
        b_pred = BirdNetPrediction(
            recording_id="rec_env_low",
            file_path="corpus/pure_env_low.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Engine",
            common_name="Engine",
            confidence=0.25,
            mapped_target_class="environment_sounds",
            is_target_species=False,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        candidates = [
            {
                "scientific_name": "Engine",
                "common_name": "Engine",
                "confidence": 0.25,
                "mapped_target_class": "environment_sounds",
                "detection_status": "detected",
            }
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_env_low",
            file_path="corpus/pure_env_low.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.02,
            chubbs_cis_score=0.02,
            comwaxbill_score=0.02,
            other_score=0.85,
            red_billed_quelea_score=0.02,
            village_weaver_score=0.02,
            wbrchat_score=0.02,
            yellow_fronted_canary_score=0.02,
            winning_index=3,
            winning_class="Other",
            winning_score=0.85,
            mapped_target_class="",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_env_low",
            recording_id="rec_env_low",
            file_path="corpus/pure_env_low.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "pure_environment")
        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_ENVIRONMENT_BELOW_CONFIDENCE")
        self.assertIn("below environmental threshold", ann.unassigned_reason)

    def test_quiet_background_and_auxiliary_tokens_unassigned(self):
        """Silence or auxiliary training tokens (Noise_Noise, Environmental_Environmental) -> unassigned, RULE_NO_DETECTION."""
        r_pred = RwandanPrediction(
            recording_id="rec_quiet",
            file_path="corpus/quiet.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.01,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.50,
            red_billed_quelea_score=0.01,
            village_weaver_score=0.01,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            winning_index=3,
            winning_class="Other",
            winning_score=0.50,
            mapped_target_class="",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_quiet",
            recording_id="rec_quiet",
            file_path="corpus/quiet.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=None,
            birdnet_candidates=[],
        )
        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "quiet_background")
        self.assertEqual(comp.comparison_status, "no_detection")
        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_NO_DETECTION")
        self.assertFalse(ann.bird_activity_detected)
        self.assertFalse(ann.environmental_noise_detected)

    def test_pure_bird_scene(self):
        """Bird call with no environmental sound -> pure_bird."""
        b_pred = BirdNetPrediction(
            recording_id="rec_pure_01",
            file_path="corpus/pure_bird.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Pycnonotus barbatus",
            common_name="Common Bulbul",
            confidence=0.85,
            mapped_target_class="common_bulbul",
            is_target_species=True,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        candidates = [
            {
                "scientific_name": "Pycnonotus barbatus",
                "common_name": "Common Bulbul",
                "confidence": 0.85,
                "mapped_target_class": "common_bulbul",
                "detection_status": "detected",
            }
        ]
        r_pred = RwandanPrediction(
            recording_id="rec_pure_01",
            file_path="corpus/pure_bird.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.92,
            chubbs_cis_score=0.01,
            comwaxbill_score=0.01,
            other_score=0.03,
            red_billed_quelea_score=0.01,
            village_weaver_score=0.01,
            wbrchat_score=0.01,
            yellow_fronted_canary_score=0.01,
            winning_index=0,
            winning_class="Bulbul",
            winning_score=0.92,
            mapped_target_class="common_bulbul",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_pure_01",
            recording_id="rec_pure_01",
            file_path="corpus/pure_bird.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=candidates,
        )

        comp = self.comparator.compare_pair(pair)
        self.assertEqual(comp.acoustic_scene_type, "pure_bird")
        self.assertTrue(comp.has_bird_evidence)
        self.assertFalse(comp.has_environmental_evidence)

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "common_bulbul")
        self.assertEqual(ann.rule_applied, "RULE_AGREEMENT_TARGET")
        self.assertTrue(ann.bird_activity_detected)
        self.assertFalse(ann.environmental_noise_detected)
        self.assertEqual(ann.environmental_conditions, "")


if __name__ == "__main__":
    unittest.main()
