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
        "rule_applied": "",
        "evidence": "",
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

    def test_in_sample_disagreement_other_and_candidate_metadata(self):
        disagree_row = _make_row(
            model_exposure="in_sample",
            source="rwandan_edge_impulse",
            birdnet_mapped_class="red_billed_quelea",
            birdnet_confidence="0.80",
            rwandan_winning_class="Bulbul",
            rwandan_mapped_class="common_bulbul",
            rwandan_winning_score="0.91",
        )
        dec_dis = self.labeler.decide_interval(disagree_row)
        self.assertEqual(dec_dis.label_tier, "candidate")
        self.assertFalse(dec_dis.training_eligible)

        cands = json.loads(dec_dis.candidate_classes_json)
        self.assertEqual(len(cands), 2)
        by_model = {c["originating_model"]: c for c in cands}
        self.assertEqual(by_model["birdnet"]["candidate_class"], "red_billed_quelea")
        self.assertAlmostEqual(by_model["birdnet"]["confidence"], 0.80)
        self.assertEqual(by_model["birdnet"]["domain_applicability"], "primary_global_avian")
        self.assertEqual(by_model["rwandan"]["candidate_class"], "common_bulbul")
        self.assertAlmostEqual(by_model["rwandan"]["confidence"], 0.91)
        self.assertEqual(by_model["rwandan"]["domain_applicability"], "in_sample_non_independent")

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

    def test_complete_held_out_protection_and_training_manifest_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            final_dir = os.path.join(tmpdir, "final")
            os.makedirs(final_dir, exist_ok=True)
            ann_path = os.path.join(final_dir, "automated_annotations.csv")

            rows = [
                # External Phase 2 assigned -> included in training_annotations.csv
                _make_row(
                    recording_id="rec_ext_1",
                    comparison_id="c1",
                    model_exposure="external",
                    assigned_target_class="common_bulbul",
                    rule_applied="RULE_SINGLE_MODEL_BIRDNET_STRONG",
                    evidence="BirdNET strong",
                ),
                # In-sample Phase 2 Rwandan-dependent -> EXCLUDED from training_annotations.csv
                _make_row(
                    recording_id="rec_ins_1",
                    comparison_id="c2",
                    model_exposure="in_sample",
                    source="rwandan_edge_impulse",
                    assigned_target_class="common_bulbul",
                    rule_applied="RULE_AGREEMENT_TARGET",
                    evidence="Agreement with Rwandan",
                ),
                # In-sample Phase 2 Rwandan-only -> EXCLUDED from training_annotations.csv
                _make_row(
                    recording_id="rec_ins_2",
                    comparison_id="c3",
                    model_exposure="in_sample",
                    source="rwandan_edge_impulse",
                    assigned_target_class="village_weaver",
                    rule_applied="RULE_SINGLE_MODEL_RWANDAN_STRONG",
                    evidence="Rwandan strong",
                ),
                # In-sample Phase 2 independent BirdNET -> INCLUDED in training_annotations.csv
                _make_row(
                    recording_id="rec_ins_3",
                    comparison_id="c4",
                    model_exposure="in_sample",
                    source="rwandan_edge_impulse",
                    assigned_target_class="red_billed_quelea",
                    rule_applied="RULE_SINGLE_MODEL_BIRDNET_STRONG",
                    evidence="Independent BirdNET",
                ),
                # Held-out Phase 2 ALREADY ASSIGNED -> protected_held_out.csv, EXCLUDED from training
                _make_row(
                    recording_id="rec_ho_1",
                    comparison_id="c5",
                    model_exposure="held_out_test",
                    source="rwandan_edge_impulse",
                    assigned_target_class="common_bulbul",
                    rule_applied="RULE_AGREEMENT_TARGET",
                    evidence="Phase 2 held-out",
                ),
                # Held-out UNASSIGNED -> protected_held_out.csv, EXCLUDED from training
                _make_row(
                    recording_id="rec_ho_2",
                    comparison_id="c6",
                    model_exposure="held_out_test",
                    source="rwandan_edge_impulse",
                    birdnet_confidence="0.90",
                ),
                # Excluded insufficient_audio / inference_failed
                _make_row(recording_id="rec_exc_1", comparison_id="c7", comparison_status="insufficient_audio"),
                _make_row(recording_id="rec_exc_2", comparison_id="c8", comparison_status="inference_failed"),
                # External unassigned -> Phase 3 silver -> included in training_annotations.csv
                _make_row(
                    recording_id="rec_ext_2",
                    comparison_id="c9",
                    model_exposure="external",
                    birdnet_confidence="0.80",
                ),
                # External unassigned -> Phase 3 unlabeled -> excluded from training
                _make_row(
                    recording_id="rec_ext_3",
                    comparison_id="c10",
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
            self.assertEqual(res1.already_assigned_count, 5)
            self.assertEqual(len(res1.excluded_rows), 2)
            self.assertEqual(len(res1.decisions), 3)  # c6, c9, c10
            self.assertEqual(len(res1.silver), 1)  # c9
            self.assertEqual(len(res1.unlabeled), 1)  # c10
            self.assertEqual(len(res1.protected_held_out), 2)  # c5 (Phase 2 assigned) + c6 (unassigned)

            ho_by_cid = {r.comparison_id: r for r in res1.protected_held_out}
            self.assertEqual(ho_by_cid["c5"].assigned_pseudo_class, "common_bulbul")
            self.assertEqual(ho_by_cid["c5"].label_tier, "phase2_assigned_protected")
            self.assertFalse(ho_by_cid["c5"].training_eligible)
            self.assertFalse(ho_by_cid["c5"].is_pseudo_label)
            self.assertFalse(ho_by_cid["c6"].training_eligible)

            # Training manifest: c1 (external P2), c4 (in_sample P2 independent BirdNET), c9 (P3 silver)
            train_cids = {t.comparison_id for t in res1.training_annotations}
            self.assertEqual(train_cids, {"c1", "c4", "c9"})
            train_rec_ids = {t.recording_id for t in res1.training_annotations}
            self.assertTrue(train_rec_ids.isdisjoint({"rec_ho_1", "rec_ho_2"}))

            # Idempotency check
            train_csv = os.path.join(final_dir, "pseudo_labeling", "training_annotations.csv")
            with open(train_csv, "r", encoding="utf-8") as f:
                bytes_1 = f.read()
            res2 = self.labeler.run_on_run_dir(tmpdir)
            with open(train_csv, "r", encoding="utf-8") as f:
                bytes_2 = f.read()
            self.assertEqual(bytes_1, bytes_2)
            self.assertEqual(res1.summary["counts"], res2.summary["counts"])

    def test_external_rwandan_dependent_rules_rejected_and_machine_provenance(self):
        rejected_rules = [
            "RULE_AGREEMENT_TARGET",
            "RULE_AGREEMENT_NONTARGET",
            "RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT",
            "RULE_MIXED_SCENE_NONTARGET_AGREEMENT",
        ]
        allowed_rules = [
            ("RULE_BIRDNET_SUPPORT_OVER_MIXED_OTHER", "common_bulbul"),
            ("RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER", "non_target_bird"),
            ("RULE_SINGLE_MODEL_BIRDNET_STRONG", "red_billed_quelea"),
            ("RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG", "non_target_bird"),
            ("RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG", "village_weaver"),
            ("RULE_POSITIVE_ENVIRONMENT_ASSIGNED", "environment_sounds"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            final_dir = os.path.join(tmpdir, "final")
            os.makedirs(final_dir, exist_ok=True)
            ann_path = os.path.join(final_dir, "automated_annotations.csv")

            rows = []
            for idx, rname in enumerate(rejected_rules):
                rows.append(
                    _make_row(
                        recording_id=f"rec_rej_{idx}",
                        comparison_id=f"rej_{idx}",
                        model_exposure="external",
                        assigned_target_class="common_bulbul",
                        rule_applied=rname,
                    )
                )
            for idx, (rname, cls_name) in enumerate(allowed_rules):
                rows.append(
                    _make_row(
                        recording_id=f"rec_ok_{idx}",
                        comparison_id=f"ok_{idx}",
                        model_exposure="external",
                        assigned_target_class=cls_name,
                        rule_applied=rname,
                    )
                )
            # Also add one Phase 3 silver row and one held-out row
            rows.append(
                _make_row(
                    recording_id="rec_p3",
                    comparison_id="p3_silver",
                    model_exposure="external",
                    birdnet_confidence="0.80",
                )
            )
            rows.append(
                _make_row(
                    recording_id="rec_ho",
                    comparison_id="ho_1",
                    model_exposure="held_out_test",
                    assigned_target_class="common_bulbul",
                    rule_applied="RULE_SINGLE_MODEL_BIRDNET_STRONG",
                )
            )

            fieldnames = list(rows[0].keys())
            with open(ann_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)

            res = self.labeler.run_on_run_dir(tmpdir)
            train_cids = {t.comparison_id for t in res.training_annotations}
            for idx in range(len(rejected_rules)):
                self.assertNotIn(f"rej_{idx}", train_cids)
            for idx in range(len(allowed_rules)):
                self.assertIn(f"ok_{idx}", train_cids)
            self.assertIn("p3_silver", train_cids)
            self.assertNotIn("ho_1", train_cids)

            for t in res.training_annotations:
                self.assertTrue(t.is_machine_generated)
                self.assertFalse(t.is_human_verified)
                if t.comparison_id == "p3_silver":
                    self.assertEqual(t.annotation_origin, "phase3_pseudo_labeling")
                else:
                    self.assertEqual(t.annotation_origin, "phase2_rule_engine")

            excluded_by_rule = res.summary["training_manifest"]["phase2_external_excluded_by_rule"]
            for rname in rejected_rules:
                self.assertEqual(excluded_by_rule[rname], 1)


if __name__ == "__main__":
    unittest.main()
