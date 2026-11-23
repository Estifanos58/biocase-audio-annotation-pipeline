"""Regression tests for Source-Aware Model Fusion (Phase 2.5).

Verifies that:
1. Rwandan closed-set out-of-distribution predictions on external datasets (Xeno-canto, BioDCASE)
   do NOT veto valid BirdNET target candidates into target_vs_nontarget_disagreement.
2. Uncalibrated BirdNET detections below single-model threshold (0.70) are NOT blindly promoted
   into confirmed annotations, but preserved as unconfirmed candidates.
3. Quiet intervals on external recordings are NOT falsely assigned non_target_bird by Rwandan OOD predictions.
4. High-confidence external BirdNET target detections (>= 0.70) are assigned via single-model support.
5. In-domain Rwandan dual-model consensus and disagreement guards remain strictly enforced.
"""

import unittest

from annotation_pipeline.src.annotation.rule_engine import RuleEngine
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetPrediction
from annotation_pipeline.src.comparison.model_comparator import ModelComparator
from annotation_pipeline.src.comparison.time_aligner import AlignedWindowPair
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanPrediction


class TestSourceAwareFusion(unittest.TestCase):
    def setUp(self):
        self.comparator = ModelComparator(
            birdnet_confidence_threshold=0.25,
            rwandan_confidence_threshold=0.50,
        )
        self.engine = RuleEngine()

    def test_xeno_canto_common_bulbul_no_veto_by_rwandan_cisticola(self):
        """Case rec_e76733d1ea24: BirdNET detects Common Bulbul (0.340), Rwandan outputs Chubbs_cis (1.000).

        Rwandan OOD prediction must NOT veto BirdNET candidate; status must be single_model_support.
        Since conf 0.340 < 0.70 threshold, candidate is preserved without blind promotion (unassigned).
        """
        b_pred = BirdNetPrediction(
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            start_sec=12.0,
            end_sec=15.0,
            scientific_name="Pycnonotus barbatus",
            common_name="Common Bulbul",
            confidence=0.340,
            mapped_target_class="common_bulbul",
            is_target_species=True,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        r_pred = RwandanPrediction(
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            start_sec=12.0,
            end_sec=13.5,
            window_index=8,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.000,
            chubbs_cis_score=1.000,
            comwaxbill_score=0.000,
            other_score=0.000,
            red_billed_quelea_score=0.000,
            village_weaver_score=0.000,
            wbrchat_score=0.000,
            yellow_fronted_canary_score=0.000,
            winning_index=1,
            winning_class="Chubbs_cis",
            winning_score=1.000,
            mapped_target_class="non_target_bird",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_bulbul_01",
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            overlap_start_sec=12.0,
            overlap_end_sec=13.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=[b_pred.to_dict()],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto", source_label="common_bulbul")

        # 1. Comparison check: must be single_model_support, NOT target_vs_nontarget_disagreement
        self.assertEqual(comp.comparison_status, "single_model_support")
        self.assertFalse(comp.agreement)

        # 2. Annotation check: must NOT be blindly promoted to confirmed annotation
        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")  # Unassigned
        self.assertEqual(ann.rule_applied, "RULE_SINGLE_MODEL_LOW_CONFIDENCE")
        self.assertIn("preserved as unconfirmed candidate", ann.unassigned_reason)
        self.assertIn("does not veto", ann.unassigned_reason)

    def test_xeno_canto_quiet_interval_no_spurious_nontarget(self):
        """Case rec_e76733d1ea24 tail: BirdNET has no detection, Rwandan outputs Chubbs_cis (1.000).

        Rwandan OOD prediction must NOT trigger RULE_SINGLE_MODEL_RWANDAN_NONTARGET_STRONG.
        Status must be no_detection and interval must remain strictly unassigned.
        """
        b_pred = BirdNetPrediction(
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            start_sec=21.0,
            end_sec=24.0,
            scientific_name="none",
            common_name="none",
            confidence=0.0,
            mapped_target_class="",
            is_target_species=False,
            detection_status="no_detection",
            model_version="2.4.0",
            inference_config="{}",
        )
        r_pred = RwandanPrediction(
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            start_sec=21.0,
            end_sec=22.5,
            window_index=14,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.000,
            chubbs_cis_score=0.999,
            comwaxbill_score=0.000,
            other_score=0.001,
            red_billed_quelea_score=0.000,
            village_weaver_score=0.000,
            wbrchat_score=0.000,
            yellow_fronted_canary_score=0.000,
            winning_index=1,
            winning_class="Chubbs_cis",
            winning_score=0.999,
            mapped_target_class="non_target_bird",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_bulbul_quiet",
            recording_id="rec_e76733d1ea24",
            file_path="corpus/common_bulbul/xeno_canto/XC698592.mp3",
            overlap_start_sec=21.0,
            overlap_end_sec=22.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=[],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto", source_label="common_bulbul")
        self.assertEqual(comp.comparison_status, "no_detection")

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_NO_DETECTION")

    def test_xeno_canto_red_billed_quelea_no_veto(self):
        """Case rec_c1c78f34c8b5: BirdNET detects Quelea (0.689), Rwandan outputs Chubbs_cis (1.000).

        Rwandan OOD prediction must NOT veto BirdNET candidate into target_vs_nontarget_disagreement.
        Status is single_model_support; candidate preserved as unconfirmed (0.689 < 0.70 threshold).
        """
        b_pred = BirdNetPrediction(
            recording_id="rec_c1c78f34c8b5",
            file_path="corpus/red_billed_quelea/xeno_canto/XC110348.mp3",
            start_sec=6.0,
            end_sec=9.0,
            scientific_name="Quelea quelea",
            common_name="Red-billed Quelea",
            confidence=0.689,
            mapped_target_class="red_billed_quelea",
            is_target_species=True,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        r_pred = RwandanPrediction(
            recording_id="rec_c1c78f34c8b5",
            file_path="corpus/red_billed_quelea/xeno_canto/XC110348.mp3",
            start_sec=6.0,
            end_sec=7.5,
            window_index=4,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.000,
            chubbs_cis_score=1.000,
            comwaxbill_score=0.000,
            other_score=0.000,
            red_billed_quelea_score=0.000,
            village_weaver_score=0.000,
            wbrchat_score=0.000,
            yellow_fronted_canary_score=0.000,
            winning_index=1,
            winning_class="Chubbs_cis",
            winning_score=1.000,
            mapped_target_class="non_target_bird",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_quelea_01",
            recording_id="rec_c1c78f34c8b5",
            file_path="corpus/red_billed_quelea/xeno_canto/XC110348.mp3",
            overlap_start_sec=6.0,
            overlap_end_sec=7.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=[b_pred.to_dict()],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto", source_label="red_billed_quelea")
        self.assertEqual(comp.comparison_status, "single_model_support")

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_SINGLE_MODEL_LOW_CONFIDENCE")
        self.assertIn("preserved as unconfirmed candidate", ann.unassigned_reason)

    def test_xeno_canto_high_confidence_target_confirmed(self):
        """Case rec_1594612e904d: BirdNET detects Village Weaver at 0.848 >= 0.70 threshold.

        Must be confirmed as village_weaver under RULE_SINGLE_MODEL_BIRDNET_STRONG.
        """
        b_pred = BirdNetPrediction(
            recording_id="rec_1594612e904d",
            file_path="corpus/red_billed_quelea/xeno_canto/XC252759.mp3",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Ploceus cucullatus",
            common_name="Village Weaver",
            confidence=0.848,
            mapped_target_class="village_weaver",
            is_target_species=True,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        r_pred = RwandanPrediction(
            recording_id="rec_1594612e904d",
            file_path="corpus/red_billed_quelea/xeno_canto/XC252759.mp3",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.000,
            chubbs_cis_score=0.050,
            comwaxbill_score=0.000,
            other_score=0.100,
            red_billed_quelea_score=0.000,
            village_weaver_score=0.000,
            wbrchat_score=0.000,
            yellow_fronted_canary_score=0.850,
            winning_index=7,
            winning_class="Yellow-fronted Canary",
            winning_score=0.850,
            mapped_target_class="non_target_bird",
            model_version="9",
            model_exposure="external",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_weaver_01",
            recording_id="rec_1594612e904d",
            file_path="corpus/red_billed_quelea/xeno_canto/XC252759.mp3",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=[b_pred.to_dict()],
        )

        comp = self.comparator.compare_pair(pair, source="xeno_canto", source_label="red_billed_quelea")
        self.assertEqual(comp.comparison_status, "single_model_support")

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "village_weaver")
        self.assertEqual(ann.rule_applied, "RULE_SINGLE_MODEL_BIRDNET_STRONG")

    def test_rwandan_native_domain_disagreement_still_enforced(self):
        """In native Rwandan domain (rwandan_edge_impulse), target vs non-target disagreement remains active."""
        b_pred = BirdNetPrediction(
            recording_id="rec_rw_01",
            file_path="corpus/rwandan/test.wav",
            start_sec=0.0,
            end_sec=3.0,
            scientific_name="Pycnonotus barbatus",
            common_name="Common Bulbul",
            confidence=0.50,
            mapped_target_class="common_bulbul",
            is_target_species=True,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )
        r_pred = RwandanPrediction(
            recording_id="rec_rw_01",
            file_path="corpus/rwandan/test.wav",
            start_sec=0.0,
            end_sec=1.5,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.00,
            chubbs_cis_score=0.90,
            comwaxbill_score=0.00,
            other_score=0.10,
            red_billed_quelea_score=0.00,
            village_weaver_score=0.00,
            wbrchat_score=0.00,
            yellow_fronted_canary_score=0.00,
            winning_index=1,
            winning_class="Chubbs_cis",
            winning_score=0.90,
            mapped_target_class="non_target_bird",
            model_version="9",
            model_exposure="in_sample",
            dsp_time_ms=5.0,
            classification_time_ms=4.0,
            status="ok",
        )
        pair = AlignedWindowPair(
            comparison_id="comp_rw_disagr",
            recording_id="rec_rw_01",
            file_path="corpus/rwandan/test.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            rwandan_pred=r_pred,
            birdnet_pred=b_pred,
            birdnet_candidates=[b_pred.to_dict()],
        )

        comp = self.comparator.compare_pair(pair, source="rwandan_edge_impulse", source_label="common_bulbul")
        self.assertEqual(comp.comparison_status, "target_vs_nontarget_disagreement")

        ann = self.engine.annotate(comp)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_TARGET_VS_NONTARGET_DISAGREEMENT")


if __name__ == "__main__":
    unittest.main()
