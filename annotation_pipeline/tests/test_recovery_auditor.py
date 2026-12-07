import csv
import json
import os
import tempfile
import unittest

from annotation_pipeline.src.pseudo_labeling.recovery_auditor import DatasetRecoveryAuditor


def _write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


class TestDatasetRecoveryAuditor(unittest.TestCase):
    def _build_fixture_run(self, root):
        run_dir = os.path.join(root, "run")
        _write_csv(
            os.path.join(run_dir, "inventory/inventory.csv"),
            [
                {
                    "recording_id": "rec_ext_1",
                    "file_path": "/audio/xc_quelea.mp3",
                    "file_name": "xc_quelea.mp3",
                    "source": "xeno_canto",
                    "original_split": "not_applicable",
                    "model_exposure": "external",
                    "source_label": "red_billed_quelea",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "10.0",
                    "quality_issue_flags": "",
                },
                {
                    "recording_id": "rec_dup_1",
                    "file_path": "/audio/dup_waxbill.mp3",
                    "file_name": "dup_waxbill.mp3",
                    "source": "non_target_bird",
                    "original_split": "unknown",
                    "model_exposure": "external",
                    "source_label": "non_target_bird",
                    "mapped_class": "non_target_bird",
                    "effective_duration_sec": "10.0",
                    "quality_issue_flags": "",
                },
                {
                    "recording_id": "rec_rw_trn",
                    "file_path": "/audio/rw_trn_ok.wav",
                    "file_name": "rw_trn_ok.wav",
                    "source": "rwandan_edge_impulse",
                    "original_split": "training",
                    "model_exposure": "in_sample",
                    "source_label": "",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "3.0",
                    "quality_quality_status": "ok",
                    "quality_issue_flags": "",
                },
                {
                    "recording_id": "rec_rw_trn_rev",
                    "file_path": "/audio/rw_trn_rev.wav",
                    "file_name": "rw_trn_rev.wav",
                    "source": "rwandan_edge_impulse",
                    "original_split": "training",
                    "model_exposure": "in_sample",
                    "source_label": "",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "3.0",
                    "quality_quality_status": "review",
                    "quality_issue_flags": "some_full_scale_samples",
                },
                {
                    "recording_id": "rec_rw_ov",
                    "file_path": "/audio/rw_trn_ov.wav",
                    "file_name": "rw_trn_ov.wav",
                    "source": "rwandan_edge_impulse",
                    "original_split": "training",
                    "model_exposure": "in_sample",
                    "source_label": "RedBilledQuelea",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "3.0",
                    "quality_issue_flags": "",
                },
                {
                    "recording_id": "rec_rw_ho",
                    "file_path": "/audio/rw_tst_ho.wav",
                    "file_name": "rw_tst_ho.wav",
                    "source": "rwandan_edge_impulse",
                    "original_split": "testing",
                    "model_exposure": "held_out_test",
                    "source_label": "RedBilledQuelea",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "3.0",
                    "quality_issue_flags": "",
                },
                {
                    "recording_id": "rec_bio_1",
                    "file_path": "/audio/bio_1.wav",
                    "file_name": "bio_1.wav",
                    "source": "biodcase2026",
                    "original_split": "not_applicable",
                    "model_exposure": "external",
                    "source_label": "",
                    "mapped_class": "",
                    "effective_duration_sec": "2.75",
                    "quality_issue_flags": "",
                },
            ],
        )

        _write_csv(
            os.path.join(run_dir, "final/automated_annotations.csv"),
            [
                {
                    "recording_id": "rec_ext_1",
                    "comparison_id": "c_ext_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "external",
                    "source": "xeno_canto",
                    "birdnet_confidence": "0.65",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.80",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_dup_1",
                    "comparison_id": "c_dup_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "non_target_bird",
                    "rule_applied": "RULE_AGREEMENT_NONTARGET",
                    "model_exposure": "external",
                    "source": "non_target_bird",
                    "birdnet_confidence": "0.85",
                    "birdnet_mapped_class": "non_target_bird",
                    "rwandan_winning_score": "0.90",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_rw_trn",
                    "comparison_id": "c_rw_trn_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "in_sample",
                    "source": "rwandan_edge_impulse",
                    "birdnet_confidence": "0.72",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.95",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_rw_ov",
                    "comparison_id": "c_rw_ov_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "in_sample",
                    "source": "rwandan_edge_impulse",
                    "birdnet_confidence": "0.72",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.95",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_rw_ho",
                    "comparison_id": "c_rw_ho_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "held_out_test",
                    "source": "rwandan_edge_impulse",
                    "birdnet_confidence": "0.75",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.96",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_bio_1",
                    "comparison_id": "c_bio_env_mixed",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "",
                    "rule_applied": "RULE_MIXED_SCENE_AMBIGUOUS_BIRD",
                    "model_exposure": "external",
                    "source": "biodcase2026",
                    "birdnet_confidence": "0.42",
                    "birdnet_mapped_class": "environment_sounds",
                    "rwandan_winning_score": "0.55",
                    "acoustic_scene_type": "mixed_bird_and_environment",
                    "environmental_noise_detected": "True",
                },
                {
                    "recording_id": "rec_bio_1",
                    "comparison_id": "c_bio_dual_agree",
                    "interval_start_sec": "1.5",
                    "interval_end_sec": "2.75",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "external",
                    "source": "biodcase2026",
                    "birdnet_confidence": "0.70",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.85",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
                {
                    "recording_id": "rec_rw_trn_rev",
                    "comparison_id": "c_rw_trn_rev_agree",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_target_class": "red_billed_quelea",
                    "rule_applied": "RULE_AGREEMENT_TARGET",
                    "model_exposure": "in_sample",
                    "source": "rwandan_edge_impulse",
                    "birdnet_confidence": "0.72",
                    "birdnet_mapped_class": "red_billed_quelea",
                    "rwandan_winning_score": "0.95",
                    "acoustic_scene_type": "pure_bird",
                    "environmental_noise_detected": "False",
                },
            ],
        )

        _write_csv(
            os.path.join(run_dir, "final/pseudo_labeling/training_annotations.csv"),
            [{"recording_id": "rec_rw_trn", "comparison_id": "c_rw_trn_p4"}],
        )
        _write_csv(
            os.path.join(run_dir, "final/pseudo_labeling/interval_split_manifest.csv"),
            [
                {
                    "recording_id": "rec_rw_trn",
                    "comparison_id": "c_rw_trn_p4",
                    "interval_start_sec": "1.5",
                    "interval_end_sec": "3.0",
                    "assigned_class": "red_billed_quelea",
                    "split": "train",
                }
            ],
        )
        _write_csv(
            os.path.join(run_dir, "final/pseudo_labeling/protected_held_out.csv"),
            [{"recording_id": "rec_rw_ho", "comparison_id": "c_rw_ho_agree", "model_exposure": "held_out_test"}],
        )
        _write_csv(
            os.path.join(run_dir, "final/pseudo_labeling/candidate_annotations.csv"),
            [{"recording_id": "rec_bio_1", "decision_rule": "external_birdnet_below_threshold_candidate", "source": "biodcase2026", "birdnet_confidence": "0.35"}],
        )
        _write_csv(
            os.path.join(run_dir, "final/pseudo_labeling/unlabeled_intervals.csv"),
            [{"recording_id": "rec_bio_1", "decision_rule": "external_no_birdnet_evidence", "source": "biodcase2026"}],
        )
        _write_csv(
            os.path.join(run_dir, "birdnet/birdnet_predictions.csv"),
            [
                {
                    "recording_id": "rec_bio_1",
                    "start_sec": "0.0",
                    "end_sec": "2.75",
                    "scientific_name": "Engine",
                    "common_name": "Engine",
                    "confidence": "0.42",
                    "mapped_target_class": "environment_sounds",
                    "detection_status": "detected",
                }
            ],
        )
        _write_csv(
            os.path.join(run_dir, "rwandan/rwandan_model_predictions.csv"),
            [{"recording_id": "rec_bio_1", "winning_class": "Other", "mapped_target_class": ""}],
        )

        dup_path = os.path.join(root, "decoded_dups.csv")
        _write_csv(dup_path, [{"source_a": "orig.mp3", "source_b": "non_target_bird\\dup_waxbill.mp3"}])

        ver_path = os.path.join(root, "ver_manifest.csv")
        _write_csv(
            ver_path,
            [{"category": "rwanda_train_test", "source_a": "rwandan_testing\\rw_tst_ho.wav", "source_b": "rwandan_training\\rw_trn_ov.wav"}],
        )
        return run_dir, dup_path, ver_path

    def test_recovery_audit_safety_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, dup_path, ver_path = self._build_fixture_run(tmpdir)
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)

            auditor = DatasetRecoveryAuditor(
                run_dir=run_dir,
                master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                decoded_duplicates_path=dup_path,
                verification_manifest_path=ver_path,
                expected_held_out_intervals=1,
                expected_held_out_recordings=1,
            )
            summary = auditor.run_audit(output_dir=out_dir)

            self.assertEqual(summary["excluded_phase2_intervals"]["total"], 7)
            # Only the quality-ok in-sample Rwandan interval is safe_for_training=True; external dual-agreement is False
            self.assertEqual(summary["excluded_phase2_intervals"]["potentially_recoverable_total"], 1)
            self.assertEqual(summary["excluded_phase2_intervals"]["must_remain_excluded_total"], 6)
            self.assertEqual(summary["constraints"]["rwandan_other_windows_not_mapped_to_environment"], 1)
            self.assertEqual(summary["environment_candidate_audit"]["unique_birdnet_env_windows"], 1)
            self.assertEqual(summary["rwandan_training_quality_audit"]["total_non_overlapping_training_recordings"], 2)
            self.assertEqual(summary["rwandan_training_quality_audit"]["by_quality_status"], {"ok": 1, "review": 1})
            self.assertEqual(summary["rwandan_training_quality_audit"]["usable_1_5s_windows_total"], 4)
            self.assertEqual(summary["rwandan_training_quality_audit"]["usable_1_5s_windows_quality_approved"], 2)
            self.assertEqual(summary["rwandan_training_quality_audit"]["usable_1_5s_windows_quality_review"], 2)

            for fname in [
                "excluded_interval_recovery_audit.csv",
                "source_labeled_audio_inventory.csv",
                "rwandan_training_window_manifest.csv",
                "environment_candidate_audit.csv",
                "dataset_recovery_summary.json",
                "dataset_recovery_report.md",
            ]:
                self.assertTrue(os.path.exists(os.path.join(out_dir, fname)), f"Missing {fname}")

            recon = summary["rwandan_quality_approved_window_reconciliation"]
            self.assertEqual(recon["total_quality_approved_windows"], 2)
            self.assertEqual(recon["already_in_phase4_total"], 1)
            self.assertEqual(recon["already_in_phase4_by_split"], {"train": 1})
            self.assertEqual(recon["genuinely_new_windows_total"], 1)
            self.assertEqual(recon["genuinely_new_within_phase2_426_subset"], 1)

            with open(os.path.join(out_dir, "rwandan_training_window_manifest.csv"), encoding="utf-8") as f:
                win_rows = {(r["recording_id"], r["interval_start_sec"], r["interval_end_sec"]): r for r in csv.DictReader(f)}
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["recovery_status"], "new_sibling_must_stay_train")
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["required_split"], "train")
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["allowed_in_training_split"], "True")
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["in_phase2_426_subset"], "True")
            self.assertEqual(
                win_rows[("rec_rw_trn", "0.0", "1.5")]["interval_label_verification"],
                "clip_level_source_label_only_unverified_at_interval",
            )
            self.assertEqual(win_rows[("rec_rw_trn", "1.5", "3.0")]["recovery_status"], "already_in_phase4_train")
            self.assertEqual(win_rows[("rec_rw_trn", "1.5", "3.0")]["existing_split"], "train")
            self.assertEqual(win_rows[("rec_rw_trn", "1.5", "3.0")]["required_split"], "train")
            self.assertEqual(win_rows[("rec_rw_trn", "1.5", "3.0")]["safe_for_new_addition"], "False")
            self.assertEqual(win_rows[("rec_rw_trn", "1.5", "3.0")]["allowed_in_training_split"], "False")

            with open(os.path.join(out_dir, "excluded_interval_recovery_audit.csv"), encoding="utf-8") as f:
                tiers = {r["comparison_id"]: (r["recovery_tier"], r["safe_for_training"]) for r in csv.DictReader(f)}

            self.assertEqual(tiers["c_ext_agree"], ("candidate_external_dual_agreement_requires_validation", "False"))
            self.assertEqual(tiers["c_bio_dual_agree"], ("unverified_external_dual_agreement_candidate", "False"))
            self.assertEqual(tiers["c_rw_trn_agree"], ("in_sample_source_labeled_quality_approved_subset", "True"))
            self.assertEqual(tiers["c_rw_trn_rev_agree"], ("in_sample_source_labeled_requires_quality_review_subset", "False"))
            self.assertEqual(tiers["c_dup_agree"], ("must_exclude_duplicate_copy", "False"))
            self.assertEqual(tiers["c_rw_ov_agree"], ("quarantine_held_out_overlap_review", "False"))
            self.assertEqual(tiers["c_rw_ho_agree"], ("must_exclude_protected_held_out", "False"))

            with open(os.path.join(out_dir, "source_labeled_audio_inventory.csv"), encoding="utf-8") as f:
                src_rows = {r["recording_id"]: r for r in csv.DictReader(f)}

            # Requirement 5: source_label populated when mapped_class == red_billed_quelea
            self.assertEqual(src_rows["rec_rw_trn"]["source_label"], "RedBilledQuelea")
            self.assertEqual(src_rows["rec_rw_trn"]["recovery_assessment"], "source_labeled_quality_approved")
            self.assertEqual(src_rows["rec_rw_trn"]["safe_for_training"], "True")
            self.assertEqual(src_rows["rec_rw_trn_rev"]["source_label"], "RedBilledQuelea")
            self.assertEqual(src_rows["rec_rw_trn_rev"]["recovery_assessment"], "source_labeled_requires_quality_review")
            self.assertEqual(src_rows["rec_rw_trn_rev"]["safe_for_training"], "False")

    def test_hardened_held_out_validation_rejects_mismatch_and_leakage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, dup_path, ver_path = self._build_fixture_run(tmpdir)
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)

            # Default expects 490 intervals across 245 recordings -> must fail closed on 1-row fixture
            strict_auditor = DatasetRecoveryAuditor(
                run_dir=run_dir,
                master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                decoded_duplicates_path=dup_path,
                verification_manifest_path=ver_path,
            )
            with self.assertRaises(ValueError):
                strict_auditor.run_audit(output_dir=out_dir)

            # Recording-level leakage even with a different comparison_id -> must fail closed
            _write_csv(
                os.path.join(run_dir, "final/pseudo_labeling/training_annotations.csv"),
                [{"recording_id": "rec_rw_ho", "comparison_id": "different_cid"}],
            )
            leak_auditor = DatasetRecoveryAuditor(
                run_dir=run_dir,
                master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                decoded_duplicates_path=dup_path,
                verification_manifest_path=ver_path,
                expected_held_out_intervals=1,
                expected_held_out_recordings=1,
            )
            with self.assertRaises(ValueError):
                leak_auditor.run_audit(output_dir=out_dir)

    def test_missing_or_invalid_duplicate_and_verification_manifests_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, dup_path, ver_path = self._build_fixture_run(tmpdir)
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)

            # Missing decoded_audio_duplicates.csv
            with self.assertRaises(FileNotFoundError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=os.path.join(tmpdir, "missing_dups.csv"),
                    verification_manifest_path=ver_path,
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

            # Missing verification_manifest.csv
            with self.assertRaises(FileNotFoundError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=dup_path,
                    verification_manifest_path=os.path.join(tmpdir, "missing_ver.csv"),
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

            # Invalid (header-only / empty) decoded_audio_duplicates.csv
            empty_dup = os.path.join(tmpdir, "empty_dups.csv")
            with open(empty_dup, "w", encoding="utf-8", newline="") as f:
                f.write("source_a,source_b\n")
            with self.assertRaises(ValueError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=empty_dup,
                    verification_manifest_path=ver_path,
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

            # Invalid (missing required columns) verification_manifest.csv
            bad_ver = os.path.join(tmpdir, "bad_ver.csv")
            _write_csv(bad_ver, [{"wrong_col": "x"}])
            with self.assertRaises(ValueError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=dup_path,
                    verification_manifest_path=bad_ver,
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

            # Arbitrary non-empty verification_manifest without rwanda_train_test records
            no_rw_ver = os.path.join(tmpdir, "no_rw_ver.csv")
            _write_csv(no_rw_ver, [{"category": "other", "source_a": "a.wav", "source_b": "b.wav"}])
            with self.assertRaises(ValueError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=dup_path,
                    verification_manifest_path=no_rw_ver,
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

            # rwanda_train_test without valid rwandan_training/rwandan_testing paths
            bad_paths_ver = os.path.join(tmpdir, "bad_paths_ver.csv")
            _write_csv(bad_paths_ver, [{"category": "rwanda_train_test", "source_a": "foo.wav", "source_b": "bar.wav"}])
            with self.assertRaises(ValueError):
                DatasetRecoveryAuditor(
                    run_dir=run_dir,
                    master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                    decoded_duplicates_path=dup_path,
                    verification_manifest_path=bad_paths_ver,
                    expected_held_out_intervals=1,
                    expected_held_out_recordings=1,
                ).run_audit(output_dir=out_dir)

    def test_sibling_split_preservation_for_train_val_test_and_unassigned(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, dup_path, ver_path = self._build_fixture_run(tmpdir)
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)

            # Add val, test, and unrepresented ok Rwandan training recordings
            inv_path = os.path.join(run_dir, "inventory/inventory.csv")
            with open(inv_path, encoding="utf-8", newline="") as f:
                inv_rows = list(csv.DictReader(f))
            for rid in ("rec_rw_val", "rec_rw_tst", "rec_rw_unrep"):
                inv_rows.append({
                    "recording_id": rid,
                    "file_path": f"/audio/{rid}.wav",
                    "file_name": f"{rid}.wav",
                    "source": "rwandan_edge_impulse",
                    "original_split": "training",
                    "model_exposure": "in_sample",
                    "source_label": "",
                    "mapped_class": "red_billed_quelea",
                    "effective_duration_sec": "3.0",
                    "quality_quality_status": "ok",
                    "quality_issue_flags": "",
                })
            _write_csv(inv_path, inv_rows)

            ism_path = os.path.join(run_dir, "final/pseudo_labeling/interval_split_manifest.csv")
            with open(ism_path, encoding="utf-8", newline="") as f:
                ism_rows = list(csv.DictReader(f))
            ism_rows.extend([
                {
                    "recording_id": "rec_rw_val",
                    "comparison_id": "c_rw_val_p4",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_class": "red_billed_quelea",
                    "split": "val",
                },
                {
                    "recording_id": "rec_rw_tst",
                    "comparison_id": "c_rw_tst_p4",
                    "interval_start_sec": "0.0",
                    "interval_end_sec": "1.5",
                    "assigned_class": "red_billed_quelea",
                    "split": "test",
                },
            ])
            _write_csv(ism_path, ism_rows)

            summary = DatasetRecoveryAuditor(
                run_dir=run_dir,
                master_manifest_path=os.path.join(tmpdir, "missing_mf.csv"),
                decoded_duplicates_path=dup_path,
                verification_manifest_path=ver_path,
                expected_held_out_intervals=1,
                expected_held_out_recordings=1,
            ).run_audit(output_dir=out_dir)

            recon = summary["rwandan_quality_approved_window_reconciliation"]
            self.assertEqual(recon["total_quality_approved_windows"], 8)
            self.assertEqual(recon["already_in_phase4_total"], 3)
            self.assertEqual(recon["genuinely_new_windows_total"], 5)
            self.assertEqual(recon["new_sibling_windows_total"], 3)
            self.assertEqual(recon["new_sibling_windows_by_required_split"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(recon["new_unrepresented_recording_windows"], 2)

            with open(os.path.join(out_dir, "rwandan_training_window_manifest.csv"), encoding="utf-8") as f:
                win_rows = {(r["recording_id"], r["interval_start_sec"], r["interval_end_sec"]): r for r in csv.DictReader(f)}

            # Train sibling -> allowed_in_training_split=True
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["required_split"], "train")
            self.assertEqual(win_rows[("rec_rw_trn", "0.0", "1.5")]["allowed_in_training_split"], "True")
            # Val sibling -> safe_for_new_addition=True, required_split=val, allowed_in_training_split=False
            self.assertEqual(win_rows[("rec_rw_val", "1.5", "3.0")]["required_split"], "val")
            self.assertEqual(win_rows[("rec_rw_val", "1.5", "3.0")]["recovery_status"], "new_sibling_must_stay_val")
            self.assertEqual(win_rows[("rec_rw_val", "1.5", "3.0")]["safe_for_new_addition"], "True")
            self.assertEqual(win_rows[("rec_rw_val", "1.5", "3.0")]["allowed_in_training_split"], "False")
            # Test sibling -> safe_for_new_addition=True, required_split=test, allowed_in_training_split=False
            self.assertEqual(win_rows[("rec_rw_tst", "1.5", "3.0")]["required_split"], "test")
            self.assertEqual(win_rows[("rec_rw_tst", "1.5", "3.0")]["recovery_status"], "new_sibling_must_stay_test")
            self.assertEqual(win_rows[("rec_rw_tst", "1.5", "3.0")]["safe_for_new_addition"], "True")
            self.assertEqual(win_rows[("rec_rw_tst", "1.5", "3.0")]["allowed_in_training_split"], "False")
            # Unrepresented recording -> unassigned_requires_grouped_split, allowed_in_training_split=False
            self.assertEqual(win_rows[("rec_rw_unrep", "0.0", "1.5")]["required_split"], "unassigned_requires_grouped_split")
            self.assertEqual(win_rows[("rec_rw_unrep", "0.0", "1.5")]["allowed_in_training_split"], "False")


if __name__ == "__main__":
    unittest.main()
