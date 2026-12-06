import csv
import json
import os
import tempfile
import unittest

from annotation_pipeline.src.pseudo_labeling.pseudo_labeler import PseudoLabeler


def _make_row(**overrides):
    base = {
        "recording_id": "rec_001",
        "comparison_id": "cmp_001",
        "interval_start_sec": "0.0",
        "interval_end_sec": "1.5",
        "assigned_target_class": "",
        "unassigned_reason": "Unassigned",
        "comparison_status": "matched",
        "model_exposure": "external",
        "source": "xeno_canto",
        "source_label": "Quelea quelea",
        "birdnet_scientific_name": "Quelea quelea",
        "birdnet_common_name": "Red-billed Quelea",
        "birdnet_confidence": "0.75",
        "birdnet_mapped_class": "red_billed_quelea",
        "birdnet_candidates_json": "[]",
        "rwandan_winning_class": "Other",
        "rwandan_winning_score": "0.85",
        "rwandan_mapped_class": "",
        "rwandan_all_scores_json": json.dumps(
            {
                "Bulbul": 0.02,
                "Chubbs_cis": 0.01,
                "ComWaxbill": 0.01,
                "Other": 0.85,
                "RedBilledQuelea": 0.05,
                "VillageWeaver": 0.03,
                "WBRchat": 0.02,
                "Yellow-fronted Canary": 0.01,
            }
        ),
        "acoustic_scene_type": "pure_bird",
        "has_bird_evidence": "True",
        "has_environmental_evidence": "False",
    }
    base.update(overrides)
    return base


class TestPseudoLabeler(unittest.TestCase):
    def setUp(self):
        self.labeler = PseudoLabeler(
            config={
                "annotation_rules": {
                    "single_model_target_threshold": 0.70,
                    "single_model_nontarget_threshold": 0.60,
                    "environment_sound_threshold": 0.40,
                    "other_ambiguity_threshold": 0.60,
                }
            }
        )

    def test_external_rwandan_ood_does_not_veto_birdnet_target(self):
        row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="red_billed_quelea",
            birdnet_confidence="0.72",
            rwandan_winning_class="Bulbul",
            rwandan_mapped_class="common_bulbul",
            rwandan_winning_score="0.99",
        )
        dec = self.labeler.decide_interval(row)
        self.assertEqual(dec.label_tier, "silver")
        self.assertEqual(dec.assigned_pseudo_class, "red_billed_quelea")
        self.assertTrue(dec.training_eligible)
        self.assertEqual(dec.rwandan_winning_class, "Bulbul")
        self.assertAlmostEqual(dec.rwandan_score_other, 0.85)

    def test_external_nontarget_thresholds(self):
        silver_row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="non_target_bird",
            birdnet_scientific_name="Merops apiaster",
            birdnet_common_name="European Bee-eater",
            birdnet_confidence="0.60",
        )
        dec_silver = self.labeler.decide_interval(silver_row)
        self.assertEqual(dec_silver.label_tier, "silver")
        self.assertEqual(dec_silver.assigned_pseudo_class, "non_target_bird")

        cand_row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="non_target_bird",
            birdnet_confidence="0.59",
        )
        dec_cand = self.labeler.decide_interval(cand_row)
        self.assertEqual(dec_cand.label_tier, "candidate")
        self.assertEqual(dec_cand.assigned_pseudo_class, "")

    def test_external_environment_requires_pure_environment_scene(self):
        pure_row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="environment_sounds",
            birdnet_confidence="0.45",
            acoustic_scene_type="pure_environment",
            has_bird_evidence="False",
            has_environmental_evidence="True",
        )
        dec_pure = self.labeler.decide_interval(pure_row)
        self.assertEqual(dec_pure.label_tier, "silver")
        self.assertEqual(dec_pure.assigned_pseudo_class, "environment_sounds")

        mixed_row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="environment_sounds",
            birdnet_confidence="0.45",
            acoustic_scene_type="mixed_bird_and_environment",
            has_bird_evidence="True",
            has_environmental_evidence="True",
        )
        dec_mixed = self.labeler.decide_interval(mixed_row)
        self.assertEqual(dec_mixed.label_tier, "candidate")

    def test_in_sample_disagreement_and_other_stay_candidate(self):
        disagree_row = _make_row(
            model_exposure="in_sample",
            source="rwandan_edge_impulse",
            birdnet_mapped_class="red_billed_quelea",
            birdnet_confidence="0.80",
            rwandan_winning_class="Bulbul",
            rwandan_mapped_class="common_bulbul",
        )
        dec_dis = self.labeler.decide_interval(disagree_row)
        self.assertEqual(dec_dis.label_tier, "candidate")
        self.assertFalse(dec_dis.training_eligible)

        other_row = _make_row(
            model_exposure="in_sample",
            source="rwandan_edge_impulse",
            birdnet_mapped_class="non_target_bird",
            birdnet_confidence="0.75",
            rwandan_winning_class="Other",
            rwandan_mapped_class="",
        )
        dec_other = self.labeler.decide_interval(other_row)
        self.assertEqual(dec_other.label_tier, "candidate")
        self.assertEqual(dec_other.assigned_pseudo_class, "")

    def test_birdnet_candidate_conflict_stays_candidate(self):
        cands = json.dumps(
            [
                {"scientific_name": "Quelea quelea", "confidence": 0.75, "mapped_class": "red_billed_quelea"},
                {"scientific_name": "Ploceus cucullatus", "confidence": 0.72, "mapped_class": "village_weaver"},
            ]
        )
        row = _make_row(
            model_exposure="external",
            birdnet_mapped_class="red_billed_quelea",
            birdnet_confidence="0.75",
            birdnet_candidates_json=cands,
        )
        dec = self.labeler.decide_interval(row)
        self.assertEqual(dec.label_tier, "candidate")

    def test_run_on_dir_held_out_exclusion_and_idempotency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            final_dir = os.path.join(tmpdir, "final")
            os.makedirs(final_dir, exist_ok=True)
            ann_path = os.path.join(final_dir, "automated_annotations.csv")

            rows = [
                _make_row(comparison_id="c1", assigned_target_class="common_bulbul"),
                _make_row(comparison_id="c2", comparison_status="insufficient_audio"),
                _make_row(comparison_id="c3", comparison_status="inference_failed"),
                _make_row(comparison_id="c4", model_exposure="held_out_test", birdnet_confidence="0.90"),
                _make_row(comparison_id="c5", model_exposure="external", birdnet_confidence="0.80"),
                _make_row(
                    comparison_id="c6",
                    model_exposure="external",
                    birdnet_mapped_class="",
                    has_bird_evidence="False",
                    has_environmental_evidence="False",
                ),
            ]
            fieldnames = list(rows[0].keys())
            with open(ann_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)

            res1 = self.labeler.run_on_run_dir(tmpdir)
            self.assertEqual(res1.already_assigned_count, 1)
            self.assertEqual(len(res1.excluded_rows), 2)
            self.assertEqual(len(res1.decisions), 3)
            self.assertEqual(len(res1.silver), 1)
            self.assertEqual(len(res1.protected_held_out), 1)
            self.assertFalse(res1.protected_held_out[0].training_eligible)
            self.assertEqual(len(res1.unlabeled), 1)

            silver_csv = os.path.join(final_dir, "pseudo_labeling", "silver_annotations.csv")
            with open(silver_csv, "r", encoding="utf-8") as f:
                silver_bytes_1 = f.read()

            # Rerun for idempotency
            res2 = self.labeler.run_on_run_dir(tmpdir)
            with open(silver_csv, "r", encoding="utf-8") as f:
                silver_bytes_2 = f.read()
            self.assertEqual(silver_bytes_1, silver_bytes_2)
            self.assertEqual(res1.summary["counts"], res2.summary["counts"])


if __name__ == "__main__":
    unittest.main()
