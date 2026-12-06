import csv
import json
import os
import tempfile
import unittest

from annotation_pipeline.src.pseudo_labeling.dataset_auditor import TrainingDatasetAuditor


def _write_csv(path, rows):
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _write_valid_summary(tmpdir, held_out_total=1):
    with open(os.path.join(tmpdir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"counts": {"protected_held_out_total": held_out_total}}, f)


def _train_row(
    rec_id,
    cid,
    start,
    end,
    cls_name,
    source="xeno_canto",
    exposure="external",
    origin="phase2_rule_engine",
    is_machine="True",
    is_human="False",
    is_elig="True",
):
    return {
        "recording_id": rec_id,
        "comparison_id": cid,
        "interval_start_sec": str(start),
        "interval_end_sec": str(end),
        "assigned_class": cls_name,
        "source": source,
        "source_label": cls_name,
        "model_exposure": exposure,
        "label_provenance": "phase2_external_birdnet_supported",
        "annotation_origin": origin,
        "original_decision_rule": "RULE_SINGLE_MODEL_BIRDNET_STRONG",
        "training_eligibility": is_elig,
        "is_pseudo_label": "False",
        "is_machine_generated": is_machine,
        "is_human_verified": is_human,
        "birdnet_scientific_name": "",
        "birdnet_common_name": "",
        "birdnet_confidence": "0.80",
        "birdnet_mapped_class": cls_name,
        "rwandan_winning_class": "",
        "rwandan_winning_score": "0.0",
        "rwandan_mapped_class": "",
        "acoustic_scene_type": "pure_bird",
    }


def _valid_ho_rows():
    return [
        {"recording_id": "rec_ho_1", "comparison_id": "ho_c1", "model_exposure": "held_out_test"},
    ]


class TestDatasetAuditor(unittest.TestCase):
    def test_nested_temporal_overlaps_counted_accurately(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [
                _train_row("rec_nested", "c1", 0.0, 10.0, "common_bulbul"),
                _train_row("rec_nested", "c2", 1.0, 2.0, "common_bulbul"),
                _train_row("rec_nested", "c3", 3.0, 4.0, "common_bulbul"),
            ]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)

            audit = TrainingDatasetAuditor(seed=42).audit_and_split(tmpdir)
            self.assertEqual(audit["integrity_checks"]["temporally_overlapping_interval_pairs"], 2)
            self.assertEqual(audit["integrity_checks"]["recordings_with_overlapping_intervals"], 1)

    def test_multiclass_grouped_splits_and_proportions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = []
            for i in range(20):
                rid = f"rec_multi_{i:02d}"
                rows.append(_train_row(rid, f"m_{i}_a", 0.0, 3.0, "red_billed_quelea", source="xeno_canto"))
                rows.append(_train_row(rid, f"m_{i}_b", 3.0, 6.0, "common_bulbul", source="xeno_canto"))
            for i in range(10):
                rows.append(_train_row(f"rec_vw_{i:02d}", f"vw_{i}", 0.0, 3.0, "village_weaver", source="xeno_canto"))
                rows.append(_train_row(f"rec_nt_{i:02d}", f"nt_{i}", 0.0, 3.0, "non_target_bird", source="non_target_bird"))
            rows.append(_train_row("rec_env_0", "env_0", 0.0, 3.0, "environment_sounds", source="biodcase2026"))

            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)

            auditor = TrainingDatasetAuditor(seed=42)
            audit = auditor.audit_and_split(tmpdir)

            self.assertEqual(audit["split_summary"]["train"]["recordings"], 28)
            self.assertEqual(audit["split_summary"]["val"]["recordings"], 6)
            self.assertEqual(audit["split_summary"]["test"]["recordings"], 6)
            self.assertEqual(audit["split_summary"]["excluded_environment_only"]["recordings"], 1)
            self.assertEqual(audit["environment_exclusion_summary"]["excluded_environment_intervals"], 1)
            self.assertFalse(audit["integrity_checks"]["split_recording_leakage"])

            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                manifest = list(csv.DictReader(f))
            self.assertEqual(len(manifest), 41)

            with open(os.path.join(tmpdir, "interval_split_manifest.csv"), "r", encoding="utf-8") as f:
                iv_manifest = list(csv.DictReader(f))
            self.assertEqual(len(iv_manifest), len(rows))

            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                m1 = f.read()
            auditor.audit_and_split(tmpdir)
            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                m2 = f.read()
            self.assertEqual(m1, m2)

    def test_missing_protected_held_out_or_missing_summary_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_csv(
                os.path.join(tmpdir, "training_annotations.csv"),
                [_train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul")],
            )
            with self.assertRaises(FileNotFoundError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

            # protected_held_out exists, but pseudo_label_summary.json is missing
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            with self.assertRaises(FileNotFoundError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_missing_or_invalid_summary_count_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_csv(
                os.path.join(tmpdir, "training_annotations.csv"),
                [_train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul")],
            )
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())

            # Missing counts.protected_held_out_total
            with open(os.path.join(tmpdir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"counts": {}}, f)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

            # Invalid non-int protected_held_out_total
            with open(os.path.join(tmpdir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"counts": {"protected_held_out_total": "1"}}, f)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_invalid_rows_and_timestamps_rejected(self):
        bad_cases = [
            _train_row("", "c1", 0.0, 3.0, "common_bulbul"),
            _train_row("rec_1", "c1", "NaN", 3.0, "common_bulbul"),
            _train_row("rec_1", "c1", 3.0, 3.0, "common_bulbul"),
            _train_row("rec_1", "c1", 4.0, 3.0, "common_bulbul"),
            _train_row("rec_1", "c1", 0.0, 3.0, "unknown_species"),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", is_machine="False"),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", is_human="True"),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", is_elig="False"),
        ]
        for bad_row in bad_cases:
            with tempfile.TemporaryDirectory() as tmpdir:
                _write_csv(os.path.join(tmpdir, "training_annotations.csv"), [bad_row])
                _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
                _write_valid_summary(tmpdir, held_out_total=1)
                with self.assertRaises(ValueError):
                    TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_conflicting_labels_same_interval_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [
                _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul"),
                _train_row("rec_1", "c2", 0.0, 3.0, "village_weaver"),
            ]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_inconsistent_recording_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [
                _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", source="xeno_canto"),
                _train_row("rec_1", "c2", 3.0, 6.0, "common_bulbul", source="biodcase2026"),
            ]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_held_out_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [_train_row("rec_ho_1", "c1", 0.0, 3.0, "common_bulbul")]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_empty_protected_held_out_and_summary_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_csv(
                os.path.join(tmpdir, "training_annotations.csv"),
                [_train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul")],
            )
            with open(os.path.join(tmpdir, "protected_held_out.csv"), "w", encoding="utf-8") as f:
                f.write("recording_id,comparison_id,model_exposure\n")
            _write_valid_summary(tmpdir, held_out_total=0)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=999)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_duplicate_interval_different_comparison_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [
                _train_row("rec_1", "cmp_A", 0.0, 3.0, "common_bulbul"),
                _train_row("rec_1", "cmp_B", 0.0, 3.0, "common_bulbul"),
            ]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_blank_metadata_and_invalid_exposure_rejected(self):
        bad_rows = [
            _train_row("rec_1", "", 0.0, 3.0, "common_bulbul"),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", source=""),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", exposure=""),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", origin=""),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", exposure="held_out_test"),
            _train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul", exposure="unknown_split"),
        ]
        for bad in bad_rows:
            with tempfile.TemporaryDirectory() as tmpdir:
                _write_csv(os.path.join(tmpdir, "training_annotations.csv"), [bad])
                _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
                _write_valid_summary(tmpdir, held_out_total=1)
                with self.assertRaises(ValueError):
                    TrainingDatasetAuditor().audit_and_split(tmpdir)

    def test_mixed_bird_and_environment_recording_single_split_and_interval_exclusion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [
                _train_row("rec_mixed", "c1", 0.0, 3.0, "common_bulbul"),
                _train_row("rec_mixed", "c2", 3.0, 6.0, "environment_sounds"),
                _train_row("rec_b2", "c3", 0.0, 3.0, "village_weaver"),
                _train_row("rec_b3", "c4", 0.0, 3.0, "red_billed_quelea"),
            ]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), _valid_ho_rows())
            _write_valid_summary(tmpdir, held_out_total=1)

            audit = TrainingDatasetAuditor(seed=42).audit_and_split(tmpdir)

            # Recording-level manifest: rec_mixed appears exactly once in train/val/test
            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                rec_manifest = list(csv.DictReader(f))
            mixed_rec_rows = [r for r in rec_manifest if r["recording_id"] == "rec_mixed"]
            self.assertEqual(len(mixed_rec_rows), 1)
            self.assertIn(mixed_rec_rows[0]["split"], {"train", "val", "test"})
            self.assertNotIn("excluded_environment_only", audit["split_summary"])

            # Environment exclusion summary tracks mixed vs env-only separately
            ee = audit["environment_exclusion_summary"]
            self.assertEqual(ee["excluded_environment_intervals"], 1)
            self.assertEqual(ee["recordings_with_environment_intervals"], 1)
            self.assertEqual(ee["environment_only_recordings"], 0)
            self.assertEqual(ee["mixed_bird_and_environment_recordings"], 1)

            # Interval-level manifest: bird interval gets recording split; env interval gets excluded_environment
            with open(os.path.join(tmpdir, "interval_split_manifest.csv"), "r", encoding="utf-8") as f:
                iv_manifest = list(csv.DictReader(f))
            self.assertEqual(len(iv_manifest), 4)
            by_cid = {r["comparison_id"]: r for r in iv_manifest}
            self.assertEqual(by_cid["c1"]["split"], mixed_rec_rows[0]["split"])
            self.assertEqual(by_cid["c2"]["split"], "excluded_environment")

    def test_protected_held_out_blank_comparison_id_duplicates_and_subcounts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_csv(
                os.path.join(tmpdir, "training_annotations.csv"),
                [_train_row("rec_1", "c1", 0.0, 3.0, "common_bulbul")],
            )
            _write_valid_summary(tmpdir, held_out_total=1)

            # Blank comparison_id in protected_held_out.csv
            _write_csv(
                os.path.join(tmpdir, "protected_held_out.csv"),
                [{"recording_id": "rec_ho_1", "comparison_id": "", "model_exposure": "held_out_test"}],
            )
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

            # Duplicate (recording_id, comparison_id) in protected_held_out.csv
            _write_valid_summary(tmpdir, held_out_total=2)
            _write_csv(
                os.path.join(tmpdir, "protected_held_out.csv"),
                [
                    {"recording_id": "rec_ho_1", "comparison_id": "ho_c1", "model_exposure": "held_out_test"},
                    {"recording_id": "rec_ho_1", "comparison_id": "ho_c1", "model_exposure": "held_out_test"},
                ],
            )
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)

            # Inconsistent protected_held_out_phase2_assigned + phase3_unassigned subcounts
            _write_csv(
                os.path.join(tmpdir, "protected_held_out.csv"),
                [
                    {"recording_id": "rec_ho_1", "comparison_id": "ho_c1", "model_exposure": "held_out_test"},
                    {"recording_id": "rec_ho_2", "comparison_id": "ho_c2", "model_exposure": "held_out_test"},
                ],
            )
            with open(os.path.join(tmpdir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "counts": {
                            "protected_held_out_total": 2,
                            "protected_held_out_phase2_assigned": 1,
                            "protected_held_out_phase3_unassigned": 0,
                        }
                    },
                    f,
                )
            with self.assertRaises(ValueError):
                TrainingDatasetAuditor().audit_and_split(tmpdir)


if __name__ == "__main__":
    unittest.main()
