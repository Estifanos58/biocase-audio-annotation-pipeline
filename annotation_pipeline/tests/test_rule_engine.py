"""Unit tests for Rule-Based Annotation Engine with synthetic fixtures."""

import unittest
from annotation_pipeline.src.annotation.rule_engine import RuleEngine
from annotation_pipeline.src.comparison.model_comparator import ComparisonRecord


class TestRuleEngine(unittest.TestCase):
    def setUp(self):
        self.engine = RuleEngine()

    def _make_record(self, status, b_map, b_conf, r_win, r_score, r_map):
        return ComparisonRecord(
            comparison_id="comp_test_01",
            recording_id="rec_test_01",
            file_path="corpus/test.wav",
            overlap_start_sec=0.0,
            overlap_end_sec=1.5,
            temporal_overlap_sec=1.5,
            temporal_iou=0.5,
            shorter_window_coverage=1.0,
            birdnet_scientific_name="Quelea quelea" if b_map == "red_billed_quelea" else "None",
            birdnet_common_name="Red-billed Quelea" if b_map == "red_billed_quelea" else "None",
            birdnet_confidence=b_conf,
            birdnet_mapped_class=b_map,
            birdnet_detection_status="detected" if b_map else "no_detection",
            birdnet_candidates_json="[]",
            rwandan_winning_class=r_win,
            rwandan_winning_score=r_score,
            rwandan_mapped_class=r_map,
            rwandan_score_bulbul=0.0,
            rwandan_score_chubbs_cis=0.0,
            rwandan_score_comwaxbill=0.0,
            rwandan_score_other=0.0 if r_win != "Other" else r_score,
            rwandan_score_red_billed_quelea=r_score if r_win == "RedBilledQuelea" else 0.0,
            rwandan_score_village_weaver=0.0,
            rwandan_score_wbrchat=0.0,
            rwandan_score_yellow_fronted_canary=0.0,
            rwandan_all_scores_json="{}",
            comparison_status=status,
            agreement=status == "agreement",
            model_exposure="in_sample",
            source="rwandan_edge_impulse",
            source_label="red_billed_quelea",
        )

    def test_agreement_target(self):
        """Rule: Both models agree on target species above threshold."""
        rec = self._make_record("agreement", "red_billed_quelea", 0.85, "RedBilledQuelea", 0.95, "red_billed_quelea")
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "red_billed_quelea")
        self.assertEqual(ann.rule_applied, "RULE_AGREEMENT_TARGET")
        self.assertEqual(ann.unassigned_reason, "")

    def test_agreement_nontarget(self):
        """Rule: Both models agree on non-target bird."""
        rec = self._make_record("agreement", "non_target_bird", 0.65, "Chubbs_cis", 0.80, "non_target_bird")
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "non_target_bird")
        self.assertEqual(ann.rule_applied, "RULE_AGREEMENT_NONTARGET")

    def test_target_species_disagreement(self):
        """Rule: Models disagree on target species -> unassigned."""
        rec = self._make_record("target_species_disagreement", "red_billed_quelea", 0.70, "VillageWeaver", 0.80, "village_weaver")
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_TARGET_SPECIES_DISAGREEMENT")
        self.assertIn("Conflicting target species", ann.unassigned_reason)

    def test_bird_vs_mixed_other_strong(self):
        """Rule: Strong BirdNET target bird vs mixed Rwandan Other."""
        rec = self._make_record("bird_vs_mixed_other", "red_billed_quelea", 0.88, "Other", 0.90, "")
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "red_billed_quelea")
        self.assertEqual(ann.rule_applied, "RULE_BIRDNET_SUPPORT_OVER_MIXED_OTHER")

    def test_no_detection_not_environment(self):
        """Rule: No detection -> unassigned, NEVER automatically environment_sounds."""
        rec = self._make_record("no_detection", "", 0.0, "Other", 0.40, "")
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_NO_DETECTION")
        self.assertIn("remain unassigned", ann.unassigned_reason)

    def test_pure_environment_sound_high_confidence(self):
        """Rule: Recognized positive environmental sound >= threshold -> environment_sounds."""
        rec = self._make_record("pure_environment", "environment_sounds", 0.75, "Other", 0.80, "")
        rec.birdnet_scientific_name = "Engine"
        rec.birdnet_common_name = "Engine"
        rec.acoustic_scene_type = "pure_environment"
        rec.has_environmental_evidence = True
        rec.has_bird_evidence = False
        rec.environmental_conditions = "Engine (conf=0.750)"
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "environment_sounds")
        self.assertEqual(ann.rule_applied, "RULE_POSITIVE_ENVIRONMENT_ASSIGNED")
        self.assertTrue(ann.environmental_noise_detected)
        self.assertFalse(ann.bird_activity_detected)

    def test_pure_environment_sound_low_confidence(self):
        """Rule: Environmental sound < threshold -> unassigned under RULE_ENVIRONMENT_BELOW_CONFIDENCE."""
        rec = self._make_record("pure_environment", "environment_sounds", 0.25, "Other", 0.80, "")
        rec.birdnet_scientific_name = "Engine"
        rec.birdnet_common_name = "Engine"
        rec.acoustic_scene_type = "pure_environment"
        rec.has_environmental_evidence = True
        rec.has_bird_evidence = False
        rec.environmental_conditions = "Engine (conf=0.250)"
        ann = self.engine.annotate(rec)
        self.assertEqual(ann.assigned_target_class, "")
        self.assertEqual(ann.rule_applied, "RULE_ENVIRONMENT_BELOW_CONFIDENCE")
        self.assertIn("below environmental threshold", ann.unassigned_reason)


if __name__ == "__main__":
    unittest.main()
