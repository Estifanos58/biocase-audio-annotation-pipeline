import csv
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


def _train_row(rec_id, cid, start, end, cls_name, source="xeno_canto", exposure="external", origin="phase2_rule_engine"):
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
        "training_eligibility": "True",
        "is_pseudo_label": "False",
        "is_machine_generated": "True",
        "is_human_verified": "False",
        "birdnet_scientific_name": "",
        "birdnet_common_name": "",
        "birdnet_confidence": "0.80",
        "birdnet_mapped_class": cls_name,
        "rwandan_winning_class": "",
        "rwandan_winning_score": "0.0",
        "rwandan_mapped_class": "",
        "acoustic_scene_type": "pure_bird",
    }


class TestDatasetAuditor(unittest.TestCase):
    def test_grouped_splits_no_leakage_reproducible_and_consistent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = []
            # 10 recordings per bird class (some with multiple intervals and overlaps)
            for cls_idx, cls_name in enumerate(["red_billed_quelea", "village_weaver", "common_bulbul", "non_target_bird"]):
                for i in range(10):
                    rid = f"rec_{cls_idx}_{i:02d}"
                    rows.append(_train_row(rid, f"c_{cls_idx}_{i}_a", 0.0, 3.0, cls_name))
                    rows.append(_train_row(rid, f"c_{cls_idx}_{i}_b", 1.5, 4.5, cls_name))
            # 1 environment_sounds recording -> excluded from 4-class bird split
            rows.append(_train_row("rec_env_0", "c_env_0", 0.0, 3.0, "environment_sounds"))

            ho_rows = [
                {"recording_id": "rec_ho_1", "comparison_id": "ho_c1", "model_exposure": "held_out_test"},
                {"recording_id": "rec_ho_2", "comparison_id": "ho_c2", "model_exposure": "held_out_test"},
            ]

            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), ho_rows)

            auditor = TrainingDatasetAuditor(seed=42)
            audit1 = auditor.audit_and_split(tmpdir)

            self.assertEqual(audit1["integrity_checks"]["total_training_intervals"], 81)
            self.assertEqual(audit1["integrity_checks"]["unique_training_recordings"], 41)
            self.assertEqual(audit1["integrity_checks"]["non_machine_generated_rows"], 0)
            self.assertEqual(audit1["integrity_checks"]["human_verified_rows"], 0)
            self.assertEqual(audit1["integrity_checks"]["held_out_recording_overlap_count"], 0)
            self.assertFalse(audit1["integrity_checks"]["split_recording_leakage"])
            self.assertEqual(audit1["integrity_checks"]["temporally_overlapping_interval_pairs"], 40)

            # Check split manifest has zero overlap across train/val/test
            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                manifest = list(csv.DictReader(f))
            by_split = {}
            for m in manifest:
                by_split.setdefault(m["split"], set()).add(m["recording_id"])
            self.assertTrue(by_split["train"].isdisjoint(by_split["val"]))
            self.assertTrue(by_split["train"].isdisjoint(by_split["test"]))
            self.assertTrue(by_split["val"].isdisjoint(by_split["test"]))
            self.assertEqual(by_split["excluded_environment_only"], {"rec_env_0"})

            # Check split_distribution.csv class totals match intervals_by_class
            with open(os.path.join(tmpdir, "split_distribution.csv"), "r", encoding="utf-8") as f:
                dist = list(csv.DictReader(f))
            class_totals = {}
            for d in dist:
                class_totals[d["assigned_class"]] = class_totals.get(d["assigned_class"], 0) + int(d["interval_count"])
            self.assertEqual(class_totals, audit1["intervals_by_class"])

            # Reproducibility check
            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                m1 = f.read()
            auditor.audit_and_split(tmpdir)
            with open(os.path.join(tmpdir, "recording_split_manifest.csv"), "r", encoding="utf-8") as f:
                m2 = f.read()
            self.assertEqual(m1, m2)

    def test_held_out_leakage_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = [_train_row("rec_ho_leak", "c1", 0.0, 3.0, "common_bulbul")]
            ho_rows = [{"recording_id": "rec_ho_leak", "comparison_id": "ho_1", "model_exposure": "held_out_test"}]
            _write_csv(os.path.join(tmpdir, "training_annotations.csv"), rows)
            _write_csv(os.path.join(tmpdir, "protected_held_out.csv"), ho_rows)

            auditor = TrainingDatasetAuditor(seed=42)
            with self.assertRaises(ValueError):
                auditor.audit_and_split(tmpdir)


if __name__ == "__main__":
    unittest.main()
