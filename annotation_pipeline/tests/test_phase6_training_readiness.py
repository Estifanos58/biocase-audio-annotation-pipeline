"""Focused unit tests for Phase 6A Training Data Readiness and Baseline Preparation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from annotation_pipeline.src.preparation.training_readiness import (
    Phase6Config,
    TrainingReadinessPreparer,
)


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_wav_and_sha(path: str, n_samples: int, sr: int = 32000) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sig = (0.2 * np.sin(2 * np.pi * 440.0 * np.arange(n_samples) / sr)).astype(np.float32)
    sf.write(path, sig, sr, subtype="PCM_16")
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class TestPhase6TrainingReadiness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.p5_dir = os.path.join(self.root, "p5")
        self.p5_manifests = os.path.join(self.p5_dir, "manifests")
        self.p4_pseudo = os.path.join(self.root, "p4", "final", "pseudo_labeling")
        self.out_dir = os.path.join(self.root, "out_p6")
        os.makedirs(self.p5_manifests, exist_ok=True)
        os.makedirs(self.p4_pseudo, exist_ok=True)

        # Build 5 primary samples:
        # 1. rec_ok_ext (train, common_bulbul, ok, 48000, external) -> BASELINE
        # 2. rec_qrev (val, common_bulbul, review, 48000, external) -> EXCLUDED (quality_review_required)
        # 3. rec_qrev_short (val, non_target_bird, review, 32000, external) -> EXCLUDED (quality_review_short_duration)
        # 4. rec_partial (test, village_weaver, ok, 32000, external) -> EXCLUDED (quality_approved_partial_duration)
        # 5. rec_rw_in (train, red_billed_quelea, ok, 48000, rwandan_edge_impulse) -> EXCLUDED (rwandan_in_sample)
        samples_spec = [
            ("rec_ok_ext", "rec_ok_ext_c001", "common_bulbul", "train", "xeno_canto", "external", "ok", True, 48000),
            ("rec_qrev", "rec_qrev_c001", "common_bulbul", "val", "xeno_canto", "external", "review", False, 48000),
            ("rec_qrev_short", "rec_qrev_short_c001", "non_target_bird", "val", "non_target_bird", "external", "review", False, 32000),
            ("rec_partial", "rec_partial_c001", "village_weaver", "test", "xeno_canto", "external", "ok", True, 32000),
            ("rec_rw_in", "rec_rw_in_c001", "red_billed_quelea", "train", "rwandan_edge_impulse", "in_sample", "ok", True, 48000),
        ]

        prim_rows = []
        inv_rows = []
        rec_split_rows = []
        for rid, sid, cls_name, sp, src, exp, q_st, q_elig, n_samp in samples_spec:
            rel_wav = f"audio/primary/{sp}/{cls_name}/{sid}.wav"
            sha = _write_wav_and_sha(os.path.join(self.p5_dir, rel_wav), n_samp)
            prim_rows.append({
                "recording_id": rid,
                "sample_id": sid,
                "extracted_path": rel_wav,
                "duration_sec": str(n_samp / 32000.0),
                "sample_count": str(n_samp),
                "sample_rate_hz": "32000",
                "channels": "1",
                "assigned_class": cls_name,
                "split": sp,
                "source": src,
                "label_provenance": "phase2_external_birdnet_supported",
                "model_exposure": exp,
                "quality_status": q_st,
                "verification_status": "machine_generated_unverified",
                "parent_recording_id": rid,
                "file_checksum": sha,
            })
            inv_rows.append({
                "recording_id": rid,
                "source": src,
                "model_exposure": exp,
                "audio_quality_status": q_st,
                "audio_quality_eligible": str(q_elig),
                "recovery_assessment": "ok",
            })
            rec_split_rows.append({"recording_id": rid, "split": sp})

        self.prim_path = os.path.join(self.p5_manifests, "primary_sample_manifest.csv")
        _write_csv(self.prim_path, list(prim_rows[0].keys()), prim_rows)

        # Environment sample
        env_rel = "audio/env/rec_env_c001.wav"
        env_sha = _write_wav_and_sha(os.path.join(self.p5_dir, env_rel), 48000)
        _write_csv(
            os.path.join(self.p5_manifests, "environment_sample_manifest.csv"),
            list(prim_rows[0].keys()),
            [{
                "recording_id": "rec_env",
                "sample_id": "rec_env_c001",
                "extracted_path": env_rel,
                "duration_sec": "1.5",
                "sample_count": "48000",
                "sample_rate_hz": "32000",
                "channels": "1",
                "assigned_class": "environment_sounds",
                "split": "excluded_environment",
                "source": "biodcase2026",
                "label_provenance": "phase2_external_birdnet_supported",
                "model_exposure": "external",
                "quality_status": "review",
                "verification_status": "machine_generated_unverified",
                "parent_recording_id": "rec_env",
                "file_checksum": env_sha,
            }],
        )

        # Rwandan 3-second clip
        rw_rel = "audio/rw/train/red_billed_quelea/rec_rw_in_clip.wav"
        rw_sha = _write_wav_and_sha(os.path.join(self.p5_dir, rw_rel), 96000)
        self.rw_clip_path = os.path.join(self.p5_manifests, "rwandan_weak_label_sample_manifest.csv")
        _write_csv(
            self.rw_clip_path,
            list(prim_rows[0].keys()) + ["in_phase4", "has_phase4_sibling_windows"],
            [{
                "recording_id": "rec_rw_in",
                "sample_id": "rec_rw_in_clip",
                "extracted_path": rw_rel,
                "duration_sec": "3.0",
                "sample_count": "96000",
                "sample_rate_hz": "32000",
                "channels": "1",
                "assigned_class": "red_billed_quelea",
                "split": "train",
                "source": "rwandan_edge_impulse",
                "label_provenance": "rwandan_source_label_clip_level_only",
                "model_exposure": "in_sample",
                "quality_status": "ok",
                "verification_status": "clip_level_source_label_only_unverified_at_interval",
                "parent_recording_id": "rec_rw_in",
                "file_checksum": rw_sha,
                "in_phase4": "True",
                "has_phase4_sibling_windows": "True",
            }],
        )

        rw_win_rows = [{
            "recording_id": "rec_rw_in",
            "interval_start_sec": "0.0",
            "interval_end_sec": "1.5",
            "assigned_recording_split": "train",
            "is_sibling_of_phase4_recording": "False",
            "in_phase4": "True",
            "recovery_status": "already_in_phase4_train",
        }]
        self.rw_trace_path = os.path.join(self.p5_manifests, "rwandan_derived_windows_traceability_manifest.csv")
        _write_csv(self.rw_trace_path, list(rw_win_rows[0].keys()), rw_win_rows)
        _write_csv(os.path.join(self.root, "rwandan_training_window_manifest.csv"), list(rw_win_rows[0].keys()), rw_win_rows)

        _write_csv(
            os.path.join(self.p5_manifests, "exclusion_manifest.csv"),
            ["exclusion_level", "recording_id", "sample_id", "exclusion_category"],
            [{"exclusion_level": "recording", "recording_id": "rec_prot", "sample_id": "", "exclusion_category": "protected_held_out_recording"}],
        )

        self.inv_path = os.path.join(self.root, "source_labeled_audio_inventory.csv")
        _write_csv(self.inv_path, list(inv_rows[0].keys()), inv_rows)
        _write_csv(
            os.path.join(self.p4_pseudo, "protected_held_out.csv"),
            ["recording_id", "comparison_id", "model_exposure"],
            [{"recording_id": "rec_prot", "comparison_id": "rec_prot_c001", "model_exposure": "held_out_test"}],
        )
        self.rec_split_path = os.path.join(self.p4_pseudo, "recording_split_manifest.csv")
        _write_csv(self.rec_split_path, ["recording_id", "split"], rec_split_rows)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _cfg(self) -> Phase6Config:
        return Phase6Config(
            project_root=self.root,
            phase5_run_dir=self.p5_dir,
            phase4_run_dir=os.path.join(self.root, "p4"),
            output_dir=self.out_dir,
            reconcile_expected_counts=False,
        )

    def test_strict_baseline_filtering_and_non_overlapping_exclusions(self) -> None:
        contract = TrainingReadinessPreparer(self._cfg()).run()
        self.assertEqual(contract["reconciliation"]["phase5_primary_total"], 5)
        self.assertEqual(contract["reconciliation"]["baseline_candidate_total"], 1)
        self.assertEqual(contract["reconciliation"]["excluded_primary_total"], 4)
        self.assertEqual(
            contract["reconciliation"]["exclusion_reasons"],
            {
                "quality_approved_partial_duration": 1,
                "quality_review_required": 1,
                "quality_review_short_duration": 1,
                "rwandan_in_sample_excluded_from_external_baseline": 1,
            },
        )
        self.assertFalse(contract["label_provenance_contract"]["is_human_verified"])
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, "phase6_training_readiness_report.md")))
        self.assertTrue(os.path.exists(os.path.join(self.out_dir, "rwandan_weak_label_summary.json")))

    def test_checksum_mismatch_fails_closed(self) -> None:
        wav_path = os.path.join(self.p5_dir, "audio/primary/train/common_bulbul/rec_ok_ext_c001.wav")
        _write_wav_and_sha(wav_path, 48000)  # overwrite with same length or modify bytes
        with open(wav_path, "ab") as f:
            f.write(b"\x00\x00")
        with self.assertRaisesRegex(AssertionError, "checksum mismatch"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_protected_held_out_leakage_fails_closed(self) -> None:
        with open(self.prim_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["recording_id"] = "rec_prot"
        _write_csv(self.prim_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "Protected held-out"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_split_mismatch_fails_closed(self) -> None:
        with open(self.prim_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["split"] = "test"
        _write_csv(self.prim_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "Split mismatch"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_source_or_model_exposure_mismatch_fails_closed(self) -> None:
        with open(self.prim_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["source"] = "biodcase2026"
        _write_csv(self.prim_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "Source mismatch"):
            TrainingReadinessPreparer(self._cfg()).run()

        rows[0]["source"] = "xeno_canto"
        rows[0]["model_exposure"] = "in_sample"
        _write_csv(self.prim_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "Model exposure mismatch"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_duplicate_inventory_recording_id_fails_closed(self) -> None:
        with open(self.inv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows.append(dict(rows[0]))
        _write_csv(self.inv_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(ValueError, "Duplicate recording_id in source_labeled_audio_inventory"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_rwandan_clip_metadata_or_parent_id_mismatch_fails_closed(self) -> None:
        with open(self.rw_clip_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["parent_recording_id"] = "wrong_parent"
        _write_csv(self.rw_clip_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "parent_recording_id"):
            TrainingReadinessPreparer(self._cfg()).run()

        rows[0]["parent_recording_id"] = "rec_rw_in"
        rows[0]["assigned_class"] = "common_bulbul"
        _write_csv(self.rw_clip_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "unexpected class"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_rwandan_traceability_mismatch_fails_closed(self) -> None:
        with open(self.rw_trace_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[0]["interval_end_sec"] = "2.5"
        _write_csv(self.rw_trace_path, list(rows[0].keys()), rows)
        with self.assertRaisesRegex(AssertionError, "Rwandan traceability window mismatch"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_baseline_rwandan_parent_overlap_fails_closed(self) -> None:
        # Mark rec_ok_ext as also present in Rwandan clip manifest (with Rwandan metadata)
        with open(self.rw_clip_path, "r", encoding="utf-8") as f:
            rw_rows = list(csv.DictReader(f))
        dup_rw = dict(rw_rows[0])
        dup_rw["recording_id"] = "rec_ok_ext"
        dup_rw["parent_recording_id"] = "rec_ok_ext"
        dup_rw["sample_id"] = "rec_ok_ext_clip"
        dup_rw["in_phase4"] = "True"
        rw_rows.append(dup_rw)
        _write_csv(self.rw_clip_path, list(rw_rows[0].keys()), rw_rows)
        with self.assertRaisesRegex(AssertionError, "Cross-dataset leakage"):
            TrainingReadinessPreparer(self._cfg()).run()

    def test_protected_held_out_leakage_in_supplementary_fails_closed(self) -> None:
        with open(self.rw_clip_path, "r", encoding="utf-8") as f:
            rw_rows = list(csv.DictReader(f))
        rw_rows[0]["recording_id"] = "rec_prot"
        rw_rows[0]["parent_recording_id"] = "rec_prot"
        _write_csv(self.rw_clip_path, list(rw_rows[0].keys()), rw_rows)
        with self.assertRaisesRegex(AssertionError, "Protected recording"):
            TrainingReadinessPreparer(self._cfg()).run()


if __name__ == "__main__":
    unittest.main()
