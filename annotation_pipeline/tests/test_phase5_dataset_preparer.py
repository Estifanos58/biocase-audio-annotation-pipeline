"""Tests for Phase 5: Audio Dataset Preparation and Export."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from annotation_pipeline.src.preparation.dataset_preparer import (
    AudioPreprocessingConfig,
    DatasetPreparer,
    Phase5PreparationConfig,
)


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _dominant_freq_hz(samples: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    return float(freqs[int(np.argmax(spectrum))])


class TestPhase5DatasetPreparer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.phase4_run = os.path.join(self.root, "annotation_pipeline", "runs", "run_test")
        self.pseudo_dir = os.path.join(self.phase4_run, "final", "pseudo_labeling")
        self.corpus_dir = os.path.join(self.root, "corpus")
        os.makedirs(self.pseudo_dir, exist_ok=True)
        os.makedirs(self.corpus_dir, exist_ok=True)

        # Create synthetic 3.9s stereo 44.1kHz audio for rec_p4_1:
        # [0.0, 1.5s] = 440 Hz, [1.5, 3.0s] = 880 Hz, [3.0, 3.9s] = 1320 Hz
        sr_44k = 44100
        t1 = np.arange(int(1.5 * sr_44k)) / sr_44k
        t2 = np.arange(int(1.5 * sr_44k)) / sr_44k
        t3 = np.arange(int(0.9 * sr_44k)) / sr_44k
        sig1 = np.concatenate([
            0.5 * np.sin(2 * np.pi * 440.0 * t1),
            0.5 * np.sin(2 * np.pi * 880.0 * t2),
            0.5 * np.sin(2 * np.pi * 1320.0 * t3),
        ]).astype(np.float32)
        stereo1 = np.stack([sig1, sig1], axis=1)
        self.audio_p4_1 = os.path.join(self.corpus_dir, "rec_p4_1.wav")
        sf.write(self.audio_p4_1, stereo1, sr_44k, subtype="PCM_16")

        # Create synthetic 3.0s mono 32kHz audio for Rwandan recordings
        # rec_rw_new_1 has 96003 samples (3.00009375s) to test effective_duration_sec=3.0 clipping to 96000 samples
        sr_32k = 32000
        self.rw_ids = ["rec_rw_shared", "rec_rw_new_1", "rec_rw_new_2", "rec_rw_new_3"]
        for i, rid in enumerate(self.rw_ids):
            n_samples = 96003 if rid == "rec_rw_new_1" else 96000
            t_rw = np.arange(n_samples) / sr_32k
            sig = (0.4 * np.sin(2 * np.pi * (500.0 + i * 100.0) * t_rw)).astype(np.float32)
            sf.write(os.path.join(self.corpus_dir, f"{rid}.wav"), sig, sr_32k, subtype="PCM_16")

        # Create synthetic 1.5s mono 32kHz audio for environment_sounds
        sig_env = (0.2 * np.sin(2 * np.pi * 250.0 * np.arange(int(1.5 * sr_32k)) / sr_32k)).astype(np.float32)
        sf.write(os.path.join(self.corpus_dir, "rec_env_1.wav"), sig_env, sr_32k, subtype="PCM_16")

        # Master manifest
        master_rows = [
            {
                "recording_id": "rec_p4_1",
                "file_path": "corpus/rec_p4_1.wav",
                "file_name": "rec_p4_1.wav",
                "source": "xeno_canto",
                "original_split": "not_applicable",
                "effective_duration_sec": "3.9",
                "sample_rate_hz": "44100",
                "channels": "2",
                "audio_format": "wav",
                "quality_quality_status": "ok",
                "sha256": _sha256(self.audio_p4_1),
            },
            {
                "recording_id": "rec_env_1",
                "file_path": "corpus/rec_env_1.wav",
                "file_name": "rec_env_1.wav",
                "source": "biodcase2026",
                "original_split": "not_applicable",
                "effective_duration_sec": "1.5",
                "sample_rate_hz": "32000",
                "channels": "1",
                "audio_format": "wav",
                "quality_quality_status": "ok",
                "sha256": _sha256(os.path.join(self.corpus_dir, "rec_env_1.wav")),
            },
        ]
        for rid in self.rw_ids:
            rw_wav = os.path.join(self.corpus_dir, f"{rid}.wav")
            master_rows.append({
                "recording_id": rid,
                "file_path": f"corpus/{rid}.wav",
                "file_name": f"{rid}.wav",
                "source": "rwandan_edge_impulse",
                "original_split": "training",
                "effective_duration_sec": "3.000094" if rid == "rec_rw_new_1" else "3.0",
                "sample_rate_hz": "32000",
                "channels": "1",
                "audio_format": "wav",
                "quality_quality_status": "ok",
                "sha256": _sha256(rw_wav),
            })
        self.master_path = os.path.join(self.root, "master.csv")
        _write_csv(self.master_path, list(master_rows[0].keys()), master_rows)

        # Phase 4 manifests
        with open(os.path.join(self.pseudo_dir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"git_commit": "test_sha"}, f)

        training_rows = [
            {
                "recording_id": "rec_p4_1",
                "comparison_id": "rec_p4_1_c001",
                "interval_start_sec": "0.0",
                "interval_end_sec": "1.5",
                "assigned_class": "common_bulbul",
                "source": "xeno_canto",
                "model_exposure": "external",
                "label_provenance": "phase2_external_birdnet_supported",
                "annotation_origin": "phase2_rule_engine",
            },
            {
                "recording_id": "rec_p4_1",
                "comparison_id": "rec_p4_1_c002",
                "interval_start_sec": "1.5",
                "interval_end_sec": "3.0",
                "assigned_class": "common_bulbul",
                "source": "xeno_canto",
                "model_exposure": "external",
                "label_provenance": "phase2_external_birdnet_supported",
                "annotation_origin": "phase2_rule_engine",
            },
            {
                "recording_id": "rec_p4_1",
                "comparison_id": "rec_p4_1_c003",
                "interval_start_sec": "3.0",
                "interval_end_sec": "3.9",
                "assigned_class": "common_bulbul",
                "source": "xeno_canto",
                "model_exposure": "external",
                "label_provenance": "phase2_external_birdnet_supported",
                "annotation_origin": "phase2_rule_engine",
            },
            {
                "recording_id": "rec_rw_shared",
                "comparison_id": "rec_rw_shared_c001",
                "interval_start_sec": "0.0",
                "interval_end_sec": "1.5",
                "assigned_class": "red_billed_quelea",
                "source": "rwandan_edge_impulse",
                "model_exposure": "in_sample",
                "label_provenance": "phase2_in_sample_source_supported",
                "annotation_origin": "phase2_rule_engine",
            },
            {
                "recording_id": "rec_env_1",
                "comparison_id": "rec_env_1_c001",
                "interval_start_sec": "0.0",
                "interval_end_sec": "1.5",
                "assigned_class": "environment_sounds",
                "source": "biodcase2026",
                "model_exposure": "external",
                "label_provenance": "phase2_external_birdnet_supported",
                "annotation_origin": "phase2_rule_engine",
            },
        ]
        _write_csv(os.path.join(self.pseudo_dir, "training_annotations.csv"), list(training_rows[0].keys()), training_rows)

        interval_split_rows = [
            {"recording_id": "rec_p4_1", "comparison_id": "rec_p4_1_c001", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_class": "common_bulbul", "split": "train", "annotation_origin": "phase2_rule_engine", "is_machine_generated": "True", "is_human_verified": "False"},
            {"recording_id": "rec_p4_1", "comparison_id": "rec_p4_1_c002", "interval_start_sec": "1.5", "interval_end_sec": "3.0", "assigned_class": "common_bulbul", "split": "train", "annotation_origin": "phase2_rule_engine", "is_machine_generated": "True", "is_human_verified": "False"},
            {"recording_id": "rec_p4_1", "comparison_id": "rec_p4_1_c003", "interval_start_sec": "3.0", "interval_end_sec": "3.9", "assigned_class": "common_bulbul", "split": "train", "annotation_origin": "phase2_rule_engine", "is_machine_generated": "True", "is_human_verified": "False"},
            {"recording_id": "rec_rw_shared", "comparison_id": "rec_rw_shared_c001", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_class": "red_billed_quelea", "split": "val", "annotation_origin": "phase2_rule_engine", "is_machine_generated": "True", "is_human_verified": "False"},
            {"recording_id": "rec_env_1", "comparison_id": "rec_env_1_c001", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "assigned_class": "environment_sounds", "split": "excluded_environment", "annotation_origin": "phase2_rule_engine", "is_machine_generated": "True", "is_human_verified": "False"},
        ]
        self.interval_split_path = os.path.join(self.pseudo_dir, "interval_split_manifest.csv")
        _write_csv(self.interval_split_path, list(interval_split_rows[0].keys()), interval_split_rows)

        rec_split_rows = [
            {"recording_id": "rec_p4_1", "split": "train", "primary_stratum_class": "common_bulbul", "interval_count": "3"},
            {"recording_id": "rec_rw_shared", "split": "val", "primary_stratum_class": "red_billed_quelea", "interval_count": "1"},
            {"recording_id": "rec_env_1", "split": "excluded_environment_only", "primary_stratum_class": "environment_sounds", "interval_count": "1"},
        ]
        _write_csv(os.path.join(self.pseudo_dir, "recording_split_manifest.csv"), list(rec_split_rows[0].keys()), rec_split_rows)

        _write_csv(
            os.path.join(self.pseudo_dir, "protected_held_out.csv"),
            ["recording_id", "comparison_id", "model_exposure", "source"],
            [{"recording_id": "rec_prot_1", "comparison_id": "rec_prot_1_c001", "model_exposure": "held_out_test", "source": "rwandan_edge_impulse"}],
        )
        _write_csv(
            os.path.join(self.pseudo_dir, "pseudo_label_decisions.csv"),
            ["recording_id", "comparison_id", "label_tier", "source", "model_exposure", "decision_rule"],
            [{"recording_id": "rec_cand_1", "comparison_id": "rec_cand_1_c001", "label_tier": "candidate", "source": "xeno_canto", "model_exposure": "external", "decision_rule": "external_birdnet_below_threshold_candidate"}],
        )

        # Rwandan window manifest (1 shared + 1 sibling window, 3 new recordings * 2 windows)
        rw_rows = [
            {"recording_id": "rec_rw_shared", "comparison_id": "rec_rw_shared_c001", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "recovery_status": "already_in_phase4_val", "required_split": "val", "is_sibling_of_phase4_recording": "False", "in_phase4": "True", "safe_for_new_addition": "False"},
            {"recording_id": "rec_rw_shared", "comparison_id": "rec_rw_shared_c002", "interval_start_sec": "1.5", "interval_end_sec": "3.0", "recovery_status": "new_sibling_must_stay_val", "required_split": "val", "is_sibling_of_phase4_recording": "True", "in_phase4": "False", "safe_for_new_addition": "True"},
        ]
        for rid in ["rec_rw_new_1", "rec_rw_new_2", "rec_rw_new_3"]:
            rw_rows.append({"recording_id": rid, "comparison_id": f"{rid}_c001", "interval_start_sec": "0.0", "interval_end_sec": "1.5", "recovery_status": "new_unrepresented_recording_requires_grouped_split", "required_split": "unassigned_requires_grouped_split", "is_sibling_of_phase4_recording": "False", "in_phase4": "False", "safe_for_new_addition": "True"})
            rw_rows.append({"recording_id": rid, "comparison_id": f"{rid}_c002", "interval_start_sec": "1.5", "interval_end_sec": "3.0", "recovery_status": "new_unrepresented_recording_requires_grouped_split", "required_split": "unassigned_requires_grouped_split", "is_sibling_of_phase4_recording": "False", "in_phase4": "False", "safe_for_new_addition": "True"})
        self.rw_path = os.path.join(self.root, "rwandan_training_window_manifest.csv")
        _write_csv(self.rw_path, list(rw_rows[0].keys()), rw_rows)

        # Source inventory with protected, overlap, duplicate, quality-review, and unverified BioDCASE
        inv_rows = [
            {"recording_id": "rec_prot_1", "recovery_assessment": "must_exclude_protected_held_out", "is_duplicate_copy": "False", "is_held_out_overlap_flagged": "False", "source": "rwandan_edge_impulse", "model_exposure": "held_out_test"},
            {"recording_id": "rec_ovlp_1", "recovery_assessment": "quarantine_held_out_overlap_review", "is_duplicate_copy": "False", "is_held_out_overlap_flagged": "True", "source": "rwandan_edge_impulse", "model_exposure": "in_sample"},
            {"recording_id": "rec_dup_1", "recovery_assessment": "must_exclude_duplicate_copy", "is_duplicate_copy": "True", "is_held_out_overlap_flagged": "False", "source": "non_target_bird", "model_exposure": "external"},
            {"recording_id": "rec_qrev_1", "recovery_assessment": "source_labeled_requires_quality_review", "is_duplicate_copy": "False", "is_held_out_overlap_flagged": "False", "source": "rwandan_edge_impulse", "model_exposure": "in_sample"},
            {"recording_id": "rec_bio_unv_1", "recovery_assessment": "unverified_aviary_level_only", "is_duplicate_copy": "False", "is_held_out_overlap_flagged": "False", "source": "biodcase2026", "model_exposure": "external"},
        ]
        self.inv_path = os.path.join(self.root, "source_labeled_audio_inventory.csv")
        _write_csv(self.inv_path, list(inv_rows[0].keys()), inv_rows)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_config(self, out_dir: str | None = None) -> Phase5PreparationConfig:
        return Phase5PreparationConfig(
            project_root=self.root,
            phase4_run_dir=self.phase4_run,
            master_manifest_path=self.master_path,
            rwandan_window_manifest_path=self.rw_path,
            source_inventory_path=self.inv_path,
            excluded_recovery_audit_path=os.path.join(self.root, "missing_optional.csv"),
            output_dir=out_dir,
            reconcile_expected_counts=False,
            audio=AudioPreprocessingConfig(target_sample_rate_hz=32000),
        )

    def test_exact_interval_extraction_duration_and_reproducibility(self) -> None:
        out_a = os.path.join(self.root, "out_a")
        out_b = os.path.join(self.root, "out_b")
        summary_a = DatasetPreparer(self._make_config(out_a)).prepare()
        summary_b = DatasetPreparer(self._make_config(out_b)).prepare()

        self.assertEqual(summary_a["primary_dataset"]["total_samples"], 4)
        self.assertEqual(summary_a["environment_sounds_held_separate"]["total_samples"], 1)
        self.assertEqual(summary_a["rwandan_supplementary_clip_level"]["total_parent_clips"], 4)

        # Verify exact frequency content & sample counts of extracted intervals
        with open(os.path.join(out_a, "manifests", "primary_sample_manifest.csv"), "r", encoding="utf-8") as f:
            rows_a = {r["sample_id"]: r for r in csv.DictReader(f)}
        with open(os.path.join(out_b, "manifests", "primary_sample_manifest.csv"), "r", encoding="utf-8") as f:
            rows_b = {r["sample_id"]: r for r in csv.DictReader(f)}

        self.assertEqual(int(rows_a["rec_p4_1_c001"]["sample_count"]), 48000)
        self.assertEqual(int(rows_a["rec_p4_1_c003"]["sample_count"]), int(round(0.9 * 32000)))
        self.assertAlmostEqual(float(rows_a["rec_p4_1_c003"]["duration_sec"]), 0.9, places=4)

        for sid in rows_a:
            self.assertEqual(rows_a[sid]["file_checksum"], rows_b[sid]["file_checksum"])

        s1, sr1 = sf.read(os.path.join(out_a, rows_a["rec_p4_1_c001"]["extracted_path"]))
        s2, sr2 = sf.read(os.path.join(out_a, rows_a["rec_p4_1_c002"]["extracted_path"]))
        s3, sr3 = sf.read(os.path.join(out_a, rows_a["rec_p4_1_c003"]["extracted_path"]))
        self.assertEqual((sr1, sr2, sr3), (32000, 32000, 32000))
        self.assertAlmostEqual(_dominant_freq_hz(s1, sr1), 440.0, delta=5.0)
        self.assertAlmostEqual(_dominant_freq_hz(s2, sr2), 880.0, delta=5.0)
        self.assertAlmostEqual(_dominant_freq_hz(s3, sr3), 1320.0, delta=5.0)

        # Verify Rwandan shared recording inherited 'val' split and explicit clip-level status
        with open(os.path.join(out_a, "manifests", "rwandan_weak_label_sample_manifest.csv"), "r", encoding="utf-8") as f:
            rw_rows = {r["recording_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(rw_rows["rec_rw_shared"]["split"], "val")
        self.assertEqual(
            rw_rows["rec_rw_new_1"]["verification_status"],
            "clip_level_source_label_only_unverified_at_interval",
        )

        # Verify non-overwriting policy
        with self.assertRaises(FileExistsError):
            DatasetPreparer(self._make_config(out_a)).prepare()

    def test_missing_and_corrupt_audio_fail_closed(self) -> None:
        os.remove(self.audio_p4_1)
        with self.assertRaises(FileNotFoundError):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_missing"))).prepare()

        # Recreate as corrupt file with matching sha256 to specifically test decode failure
        with open(self.audio_p4_1, "wb") as f:
            f.write(b"not_a_valid_wav_file")
        with open(self.master_path, "r", encoding="utf-8") as f:
            m_rows = list(csv.DictReader(f))
        m_rows[0]["sha256"] = _sha256(self.audio_p4_1)
        _write_csv(self.master_path, list(m_rows[0].keys()), m_rows)
        with self.assertRaises(RuntimeError):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_corrupt"))).prepare()

    def test_modified_source_file_fails_checksum_closed(self) -> None:
        data, sr = sf.read(self.audio_p4_1, dtype="float32")
        sf.write(self.audio_p4_1, data * 0.5, sr, subtype="PCM_16")
        with self.assertRaisesRegex(ValueError, "Source SHA-256 mismatch"):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_sha_mismatch"))).prepare()

    def test_rwandan_parent_clip_uses_effective_duration_96000_samples(self) -> None:
        out_dir = os.path.join(self.root, "out_rw_96k")
        DatasetPreparer(self._make_config(out_dir)).prepare()
        with open(os.path.join(out_dir, "manifests", "rwandan_weak_label_sample_manifest.csv"), "r", encoding="utf-8") as f:
            rw_rows = {r["recording_id"]: r for r in csv.DictReader(f)}
        rec_row = rw_rows["rec_rw_new_1"]
        self.assertEqual(int(rec_row["sample_count"]), 96000)
        self.assertEqual(float(rec_row["duration_sec"]), 3.0)
        info = sf.info(os.path.join(out_dir, rec_row["extracted_path"]))
        self.assertEqual(info.frames, 96000)
        self.assertEqual(info.samplerate, 32000)

    def test_duplicate_sample_fails_closed(self) -> None:
        with open(self.interval_split_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows.append(dict(rows[0]))
        _write_csv(self.interval_split_path, list(rows[0].keys()), rows)
        with self.assertRaises(ValueError):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_dup"))).prepare()

    def test_exclusion_enforcement_fails_closed(self) -> None:
        with open(self.interval_split_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["recording_id"] = "rec_prot_1"
        _write_csv(self.interval_split_path, list(rows[0].keys()), rows)
        with self.assertRaises(AssertionError):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_leak"))).prepare()

    def test_recording_split_leakage_fails_closed(self) -> None:
        with open(self.interval_split_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # Assign c002 of rec_p4_1 to val while rec_p4_1 is train in recording_split_manifest
        rows[1]["split"] = "val"
        _write_csv(self.interval_split_path, list(rows[0].keys()), rows)
        with self.assertRaises(AssertionError):
            DatasetPreparer(self._make_config(os.path.join(self.root, "out_split_leak"))).prepare()


if __name__ == "__main__":
    unittest.main()
