"""Unit tests for Temporal Alignment Engine."""

import unittest
from annotation_pipeline.src.comparison.time_aligner import TimeAligner, AlignedWindowPair
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetPrediction
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanPrediction


class TestTimeAligner(unittest.TestCase):
    def setUp(self):
        self.aligner = TimeAligner(min_overlap_sec=0.25, iou_threshold=0.10)

    def test_overlap_calculation_contained(self):
        """Test complete containment of 1.5s window in 3.0s window."""
        o_start, o_end, overlap, iou, shorter_cov = self.aligner.compute_overlap(0.0, 1.5, 0.0, 3.0)
        self.assertAlmostEqual(o_start, 0.0)
        self.assertAlmostEqual(o_end, 1.5)
        self.assertAlmostEqual(overlap, 1.5)
        self.assertAlmostEqual(iou, 1.5 / 3.0)
        self.assertAlmostEqual(shorter_cov, 1.0)  # 1.5 / 1.5 = 100% of shorter window

    def test_overlap_calculation_partial(self):
        """Test partial overlap across boundaries and shorter-window coverage."""
        o_start, o_end, overlap, iou, shorter_cov = self.aligner.compute_overlap(1.0, 2.5, 2.0, 3.5)
        self.assertAlmostEqual(o_start, 2.0)
        self.assertAlmostEqual(o_end, 2.5)
        self.assertAlmostEqual(overlap, 0.5)
        self.assertAlmostEqual(iou, 0.5 / 2.5)
        self.assertAlmostEqual(shorter_cov, 0.5 / 1.5)  # 33.33% of 1.5s window

    def test_overlap_calculation_disjoint(self):
        """Test non-overlapping windows."""
        o_start, o_end, overlap, iou, shorter_cov = self.aligner.compute_overlap(0.0, 1.5, 2.0, 3.5)
        self.assertEqual(overlap, 0.0)
        self.assertEqual(iou, 0.0)
        self.assertEqual(shorter_cov, 0.0)

    def test_boundary_conditions_zero_and_tail(self):
        """Test alignment at zero boundary and audio tail with padding."""
        # 0.0 - 1.5s window
        o_start, o_end, overlap, iou, shorter_cov = self.aligner.compute_overlap(0.0, 1.5, 0.0, 3.0)
        self.assertEqual(o_start, 0.0)
        self.assertEqual(overlap, 1.5)
        self.assertEqual(shorter_cov, 1.0)

        # Tail window [3.0, 4.5] against audio ending at 3.2s
        o_start, o_end, overlap, iou, shorter_cov = self.aligner.compute_overlap(3.0, 4.5, 0.0, 3.2)
        self.assertAlmostEqual(o_start, 3.0)
        self.assertAlmostEqual(o_end, 3.2)
        self.assertAlmostEqual(overlap, 0.2)
        self.assertAlmostEqual(shorter_cov, 0.2 / 1.5)

    def _create_dummy_rwandan(self, start, end, winning_class, mapped_class, score=0.99):
        return RwandanPrediction(
            recording_id="rec_test",
            file_path="test.wav",
            start_sec=start,
            end_sec=end,
            window_index=0,
            is_padded=False,
            padding_samples=0,
            bulbul_score=0.0,
            chubbs_cis_score=0.0,
            comwaxbill_score=0.0,
            other_score=0.0,
            red_billed_quelea_score=score if winning_class == "RedBilledQuelea" else 0.0,
            village_weaver_score=score if winning_class == "VillageWeaver" else 0.0,
            wbrchat_score=0.0,
            yellow_fronted_canary_score=0.0,
            winning_index=4 if winning_class == "RedBilledQuelea" else 5,
            winning_class=winning_class,
            winning_score=score,
            mapped_target_class=mapped_class,
            model_version="v9",
            model_exposure="in_sample",
            dsp_time_ms=5.0,
            classification_time_ms=3.0,
            status="ok",
        )

    def _create_dummy_birdnet(self, start, end, sci, com, conf, mapped_class, is_target):
        return BirdNetPrediction(
            recording_id="rec_test",
            file_path="test.wav",
            start_sec=start,
            end_sec=end,
            scientific_name=sci,
            common_name=com,
            confidence=conf,
            mapped_target_class=mapped_class,
            is_target_species=is_target,
            detection_status="detected",
            model_version="2.4.0",
            inference_config="{}",
        )

    def test_independent_candidate_selection_by_confidence(self):
        """Primary BirdNET candidate is selected strictly by highest confidence, independent of Rwandan model."""
        r_pred = self._create_dummy_rwandan(0.0, 1.5, "RedBilledQuelea", "red_billed_quelea", 0.99)

        # 3 BirdNET candidates in [0.0, 3.0]: Disagreeing candidate has highest confidence (0.85)
        b1 = self._create_dummy_birdnet(0.0, 3.0, "Pycnonotus barbatus", "Common Bulbul", 0.85, "common_bulbul", True)
        b2 = self._create_dummy_birdnet(0.0, 3.0, "Quelea quelea", "Red-billed Quelea", 0.35, "red_billed_quelea", True)
        b3 = self._create_dummy_birdnet(0.0, 3.0, "Agelaioides badius", "Grayish Baywing", 0.15, "non_target_bird", False)

        pairs = self.aligner.align_recording_predictions(
            recording_id="rec_test",
            file_path="test.wav",
            rwandan_predictions=[r_pred],
            birdnet_predictions=[b1, b2, b3],
        )

        self.assertEqual(len(pairs), 1)
        # Primary prediction MUST be Common Bulbul (0.85), NOT Red-billed Quelea (0.35)
        self.assertEqual(pairs[0].birdnet_pred.common_name, "Common Bulbul")
        self.assertAlmostEqual(pairs[0].birdnet_pred.confidence, 0.85)
        self.assertAlmostEqual(pairs[0].shorter_window_coverage, 1.0)
        self.assertAlmostEqual(pairs[0].temporal_iou, 0.5)

        # All 3 candidates preserved in birdnet_candidates
        self.assertEqual(len(pairs[0].birdnet_candidates), 3)
        self.assertEqual(pairs[0].birdnet_candidates[0]["common_name"], "Common Bulbul")
        self.assertEqual(pairs[0].birdnet_candidates[1]["common_name"], "Red-billed Quelea")
        self.assertEqual(pairs[0].birdnet_candidates[2]["common_name"], "Grayish Baywing")

    def test_regression_lower_confidence_matching_cannot_replace_higher_confidence_disagreeing(self):
        """Regression Test: A lower-confidence matching candidate CANNOT replace a higher-confidence disagreeing candidate."""
        r_pred = self._create_dummy_rwandan(0.0, 1.5, "RedBilledQuelea", "red_billed_quelea", 0.95)

        # Candidate 1 disagrees with Rwandan model but has high confidence 0.80
        b_disagree = self._create_dummy_birdnet(0.0, 3.0, "Passer domesticus", "House Sparrow", 0.80, "non_target_bird", False)
        # Candidate 2 matches Rwandan model target class but has lower confidence 0.40
        b_agree = self._create_dummy_birdnet(0.0, 3.0, "Quelea quelea", "Red-billed Quelea", 0.40, "red_billed_quelea", True)

        pairs = self.aligner.align_recording_predictions(
            recording_id="rec_regression",
            file_path="test_reg.wav",
            rwandan_predictions=[r_pred],
            birdnet_predictions=[b_disagree, b_agree],
        )

        self.assertEqual(len(pairs), 1)
        # Independent selection must choose the higher-confidence candidate (House Sparrow)
        self.assertEqual(pairs[0].birdnet_pred.scientific_name, "Passer domesticus")
        self.assertAlmostEqual(pairs[0].birdnet_pred.confidence, 0.80)
        self.assertNotEqual(pairs[0].birdnet_pred.scientific_name, "Quelea quelea")

        # The lower-confidence matching candidate is preserved in candidates list
        matched_cand = [c for c in pairs[0].birdnet_candidates if c["scientific_name"] == "Quelea quelea"]
        self.assertEqual(len(matched_cand), 1)
        self.assertAlmostEqual(matched_cand[0]["confidence"], 0.40)

    def test_reject_zero_duration_and_invalid_intervals(self):
        """Zero-duration and inverted intervals must be rejected and not produce aligned comparison pairs."""
        r_valid = self._create_dummy_rwandan(0.0, 1.5, "RedBilledQuelea", "red_billed_quelea")
        r_zero = self._create_dummy_rwandan(3.0, 3.0, "Other", "")
        r_inverted = self._create_dummy_rwandan(4.0, 3.5, "Other", "")

        b_valid = self._create_dummy_birdnet(0.0, 3.0, "Quelea quelea", "Red-billed Quelea", 0.85, "red_billed_quelea", True)
        b_zero = self._create_dummy_birdnet(3.0, 3.0, "Quelea quelea", "Red-billed Quelea", 0.50, "red_billed_quelea", True)

        pairs = self.aligner.align_recording_predictions(
            recording_id="rec_zero_test",
            file_path="test_zero.wav",
            rwandan_predictions=[r_valid, r_zero, r_inverted],
            birdnet_predictions=[b_valid, b_zero],
        )

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].rwandan_pred.start_sec, 0.0)
        self.assertEqual(pairs[0].rwandan_pred.end_sec, 1.5)

    def test_never_report_iou_1_for_empty_intersection(self):
        """Empty or zero-duration intersection must report IoU = 0.0, never 1.0."""
        r_pred = self._create_dummy_rwandan(0.0, 1.5, "RedBilledQuelea", "red_billed_quelea")

        # 1. compute_overlap on disjoint intervals
        _, _, overlap, iou, cov = self.aligner.compute_overlap(0.0, 1.5, 3.0, 4.5)
        self.assertEqual(overlap, 0.0)
        self.assertEqual(iou, 0.0)
        self.assertEqual(cov, 0.0)

        # 2. Alignment with NO overlapping BirdNET detection
        pairs = self.aligner.align_recording_predictions(
            recording_id="rec_no_birdnet",
            file_path="test_no_birdnet.wav",
            rwandan_predictions=[r_pred],
            birdnet_predictions=[],
        )
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(pairs[0].birdnet_pred)
        self.assertEqual(pairs[0].temporal_overlap_sec, 0.0)
        self.assertEqual(pairs[0].temporal_iou, 0.0)
        self.assertEqual(pairs[0].shorter_window_coverage, 0.0)

    def test_padding_does_not_increase_temporal_overlap(self):
        """Zero padding in legitimate partial tail window does not artificially expand overlap duration or IoU."""
        # Partial window [1.5, 2.75] (real audio ends at 2.75) aligned against BirdNET [0.0, 3.0]
        r_partial = self._create_dummy_rwandan(1.5, 2.75, "RedBilledQuelea", "red_billed_quelea")
        b_pred = self._create_dummy_birdnet(0.0, 3.0, "Quelea quelea", "Red-billed Quelea", 0.85, "red_billed_quelea", True)

        pairs = self.aligner.align_recording_predictions(
            recording_id="rec_partial_pad",
            file_path="test_pad.wav",
            rwandan_predictions=[r_partial],
            birdnet_predictions=[b_pred],
        )

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].overlap_start_sec, 1.5)
        self.assertEqual(pairs[0].overlap_end_sec, 2.75)
        self.assertAlmostEqual(pairs[0].temporal_overlap_sec, 1.25)
        # Shorter window is 1.25s (from 1.5 to 2.75); overlap is 1.25s -> coverage = 1.0
        self.assertAlmostEqual(pairs[0].shorter_window_coverage, 1.0)
        # Union is max(2.75, 3.0) - min(1.5, 0.0) = 3.0 - 0.0 = 3.0s. IoU = 1.25 / 3.0 = 0.4167
        self.assertAlmostEqual(pairs[0].temporal_iou, 1.25 / 3.0, places=3)
