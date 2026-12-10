"""Focused unit tests for Phase 6B 4-class audio baseline training."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from annotation_pipeline.scripts.infer_phase6b_baseline import infer_single_wav
from annotation_pipeline.src.training.dataset import (
    CLASSES,
    BaselineSample,
    CachedLogMelDataset,
    _validate_strict_baseline_counts,
    load_validated_baseline_samples,
)
from annotation_pipeline.src.training.features import (
    FeatureConfig,
    extract_log_mel_from_waveform,
    precompute_feature_cache,
)
from annotation_pipeline.src.training.model import CompactLogMelCNN2D, count_parameters
from annotation_pipeline.src.training.trainer import (
    compute_inv_sqrt_class_weights,
    run_phase6b_pipeline,
    select_device,
)


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestPhase6BTraining(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.p5_dir = os.path.join(self.root, "p5")
        self.manifest_path = os.path.join(self.root, "baseline_candidate_manifest.csv")
        self.reports_dir = os.path.join(self.root, "reports_p6b")
        self.runs_root = os.path.join(self.root, "runs")

        # Create 16 synthetic 1.5s 32kHz mono WAVs (8 train, 4 val, 4 test) across 4 classes
        sr = 32000
        t = np.arange(48000) / sr
        freqs = {
            "common_bulbul": 800.0,
            "non_target_bird": 1600.0,
            "red_billed_quelea": 3200.0,
            "village_weaver": 4800.0,
        }
        rows = []
        idx = 0
        for sp, n_per_cls in (("train", 2), ("val", 1), ("test", 1)):
            for cls_name in CLASSES:
                for k in range(n_per_cls):
                    idx += 1
                    rid = f"rec_{sp}_{cls_name}_{k}"
                    sid = f"{rid}_c001"
                    rel = f"audio/{sp}/{cls_name}/{sid}.wav"
                    abs_w = os.path.join(self.p5_dir, rel)
                    os.makedirs(os.path.dirname(abs_w), exist_ok=True)
                    sig = (0.3 * np.sin(2 * np.pi * freqs[cls_name] * t)).astype(np.float32)
                    sf.write(abs_w, sig, sr, subtype="PCM_16")
                    with open(abs_w, "rb") as wav_file:
                        checksum = hashlib.sha256(wav_file.read()).hexdigest()
                    rows.append({
                        "dataset_group": "primary_phase4_intervals",
                        "sample_id": sid,
                        "recording_id": rid,
                        "parent_recording_id": rid,
                        "assigned_class": cls_name,
                        "split": sp,
                        "extracted_path": rel,
                        "source": "xeno_canto",
                        "model_exposure": "external",
                        "quality_status": "ok",
                        "sample_count": "48000",
                        "sample_rate_hz": "32000",
                        "channels": "1",
                        "file_checksum": checksum,
                        "verification_status": "machine_generated_unverified",
                        "is_machine_generated": "true",
                        "is_human_verified": "false",
                    })
        self.rows = rows
        _write_csv(self.manifest_path, list(rows[0].keys()), rows)

        self.cfg_path = os.path.join(self.root, "training_config.json")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump({
                "seed": 42,
                "baseline_manifest_path": "baseline_candidate_manifest.csv",
                "phase5_run_dir": "p5",
                "runs_root": "runs",
                "reports_dir": "reports_p6b",
                "strict_baseline_validation": False,
                "feature_cache_dir": None,
                "classes": list(CLASSES),
                "features": {
                    "sample_rate_hz": 32000,
                    "expected_samples": 48000,
                    "duration_sec": 1.5,
                    "n_fft": 1024,
                    "hop_length": 320,
                    "n_mels": 64,
                    "fmin_hz": 100.0,
                    "fmax_hz": 16000.0,
                    "power": 2.0,
                    "log_eps": 1e-6,
                    "center": True,
                    "augmentation": "disabled",
                },
                "model": {
                    "architecture": "CompactLogMelCNN2D",
                    "channels": [8, 16, 32, 48],
                    "dropout_conv": [0.0, 0.0, 0.0, 0.0],
                    "dropout_head": 0.0,
                    "num_classes": 4,
                },
                "training": {
                    "device": "auto",
                    "batch_size": 4,
                    "num_workers": 0,
                    "max_epochs": 2,
                    "early_stopping_patience": 2,
                    "optimizer": "AdamW",
                    "learning_rate": 0.001,
                    "weight_decay": 0.0001,
                    "selection_metric": "val_macro_f1",
                },
            }, f)

    def _write_manifest(self, rows: list[dict], name: str = "modified_manifest.csv") -> str:
        path = os.path.join(self.root, name)
        _write_csv(path, list(rows[0].keys()), rows)
        return path

    @staticmethod
    def _checksum(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as wav_file:
            for chunk in iter(lambda: wav_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_feature_extraction_shape_and_guards(self) -> None:
        cfg = FeatureConfig()
        wav = np.zeros(48000, dtype=np.float32)
        feat = extract_log_mel_from_waveform(wav, 32000, cfg)
        self.assertEqual(feat.shape, (64, 151))
        self.assertEqual(feat.dtype, np.float32)

        with self.assertRaises(ValueError):
            extract_log_mel_from_waveform(np.zeros(16000, dtype=np.float32), 32000, cfg)

    def test_dataset_restrictions_and_leakage_fail_closed(self) -> None:
        bad_rows = [dict(r) for r in self.rows]
        bad_rows[0]["source"] = "rwandan_edge_impulse"
        bad_path = os.path.join(self.root, "bad_rw.csv")
        _write_csv(bad_path, list(bad_rows[0].keys()), bad_rows)
        with self.assertRaisesRegex(AssertionError, "Rwandan sample"):
            load_validated_baseline_samples(bad_path, self.p5_dir)

        # Recording leakage across splits
        leak_rows = [dict(r) for r in self.rows]
        leak_rows[8]["recording_id"] = leak_rows[0]["recording_id"]
        leak_rows[8]["parent_recording_id"] = leak_rows[0]["recording_id"]
        leak_path = os.path.join(self.root, "bad_leak.csv")
        _write_csv(leak_path, list(leak_rows[0].keys()), leak_rows)
        with self.assertRaisesRegex(AssertionError, "Recording-level split leakage"):
            load_validated_baseline_samples(leak_path, self.p5_dir)

    def test_device_selection_without_gpu(self) -> None:
        with mock.patch("annotation_pipeline.src.training.trainer.torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device("auto"), torch.device("cpu"))
            self.assertEqual(select_device("cpu"), torch.device("cpu"))
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                select_device("cuda")

    def test_device_selection_prefers_available_cuda(self) -> None:
        with mock.patch("annotation_pipeline.src.training.trainer.torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device("auto"), torch.device("cuda"))
            self.assertEqual(select_device("cpu"), torch.device("cpu"))

    def test_manifest_checksum_and_audio_metadata_are_verified(self) -> None:
        valid = load_validated_baseline_samples(
            self.manifest_path, self.p5_dir, strict_baseline=False
        )
        self.assertEqual(sum(len(rows) for rows in valid.values()), len(self.rows))

        modified_rows = [dict(row) for row in self.rows]
        modified_wav = os.path.join(self.p5_dir, modified_rows[0]["extracted_path"])
        with open(modified_wav, "ab") as wav_file:
            wav_file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_validated_baseline_samples(
                self._write_manifest(modified_rows, "modified_wav.csv"),
                self.p5_dir,
                strict_baseline=False,
            )

    def test_missing_wav_and_malformed_checksum_fail_closed(self) -> None:
        missing_rows = [dict(row) for row in self.rows]
        missing_wav = os.path.join(self.p5_dir, missing_rows[0]["extracted_path"])
        os.remove(missing_wav)
        with self.assertRaisesRegex(FileNotFoundError, "Missing baseline WAV"):
            load_validated_baseline_samples(
                self._write_manifest(missing_rows, "missing_wav.csv"),
                self.p5_dir,
                strict_baseline=False,
            )

        # Restore the file from its sibling fixture record for the malformed-checksum assertion.
        original = self.rows[0]
        time_axis = np.arange(48000) / 32000
        signal = (0.3 * np.sin(2 * np.pi * 800.0 * time_axis)).astype(np.float32)
        sf.write(missing_wav, signal, 32000, subtype="PCM_16")
        bad_checksum_rows = [dict(row) for row in self.rows]
        bad_checksum_rows[0]["file_checksum"] = "not-a-sha256"
        with self.assertRaisesRegex(ValueError, "Malformed SHA-256"):
            load_validated_baseline_samples(
                self._write_manifest(bad_checksum_rows, "bad_checksum.csv"),
                self.p5_dir,
                strict_baseline=False,
            )
        self.assertEqual(original["file_checksum"], self._checksum(missing_wav))

    def test_invalid_audio_metadata_fails_even_with_matching_checksum(self) -> None:
        rows = [dict(row) for row in self.rows]
        wav_path = os.path.join(self.p5_dir, rows[0]["extracted_path"])
        signal = np.zeros(48000, dtype=np.float32)
        sf.write(wav_path, signal, 32000, subtype="PCM_24")
        rows[0]["file_checksum"] = self._checksum(wav_path)
        with self.assertRaisesRegex(ValueError, "Audio metadata mismatch"):
            load_validated_baseline_samples(
                self._write_manifest(rows, "invalid_metadata.csv"),
                self.p5_dir,
                strict_baseline=False,
            )

    def test_provenance_fields_and_weak_label_exclusion(self) -> None:
        cases = (
            ("dataset_group", "rwandan_supplementary_clip_level", "dataset_group"),
            ("parent_recording_id", "another_recording", "Parent recording mismatch"),
            ("model_exposure", "held_out_test", "Non-external or Rwandan"),
            ("verification_status", "clip_level_source_label_only_unverified_at_interval", "verification_status"),
            ("is_machine_generated", "false", "Non-machine-generated"),
            ("is_human_verified", "true", "Human-verified"),
        )
        for field, value, error in cases:
            with self.subTest(field=field):
                rows = [dict(row) for row in self.rows]
                rows[0][field] = value
                with self.assertRaisesRegex(AssertionError, error):
                    load_validated_baseline_samples(
                        self._write_manifest(rows, f"bad_{field}.csv"),
                        self.p5_dir,
                        strict_baseline=False,
                    )

    def test_strict_baseline_counts_and_class_split_contract(self) -> None:
        with self.assertRaisesRegex(ValueError, "must contain 5856"):
            load_validated_baseline_samples(self.manifest_path, self.p5_dir)

        samples_by_split = {"train": [], "val": [], "test": []}
        sample_index = 0
        expected = {
            "train": (1314, 2040, 306, 512),
            "val": (353, 388, 40, 117),
            "test": (272, 386, 52, 76),
        }
        for split, class_counts in expected.items():
            for cls_name, count in zip(CLASSES, class_counts):
                for _ in range(count):
                    sample_index += 1
                    samples_by_split[split].append(BaselineSample(
                        sample_id=f"sample_{sample_index}",
                        recording_id=f"recording_{sample_index}",
                        assigned_class=cls_name,
                        label_idx=CLASSES.index(cls_name),
                        split=split,
                        wav_path="unused.wav",
                        source="xeno_canto",
                        model_exposure="external",
                        sample_count=48000,
                        sample_rate_hz=32000,
                        channels=1,
                    ))
        _validate_strict_baseline_counts(samples_by_split)

        train_common = next(
            i for i, sample in enumerate(samples_by_split["train"])
            if sample.assigned_class == "common_bulbul"
        )
        val_non_target = next(
            i for i, sample in enumerate(samples_by_split["val"])
            if sample.assigned_class == "non_target_bird"
        )
        samples_by_split["train"][train_common] = replace(
            samples_by_split["train"][train_common],
            assigned_class="non_target_bird",
        )
        samples_by_split["val"][val_non_target] = replace(
            samples_by_split["val"][val_non_target],
            assigned_class="common_bulbul",
        )
        with self.assertRaisesRegex(ValueError, "class/split counts mismatch"):
            _validate_strict_baseline_counts(samples_by_split)

    def test_feature_cache_validation_and_configuration_isolation(self) -> None:
        sample = load_validated_baseline_samples(
            self.manifest_path, self.p5_dir, strict_baseline=False
        )["train"][0]
        cfg = FeatureConfig()
        cache_root = os.path.join(self.root, "feature_cache")
        feature_paths = precompute_feature_cache({"train": [sample]}, cache_root, cfg)
        feature_path = feature_paths[sample.sample_id]
        feature = np.load(feature_path, allow_pickle=False)
        self.assertEqual(feature.shape, (64, 151))
        self.assertEqual(feature.dtype, np.float32)
        self.assertTrue(np.isfinite(feature).all())

        metadata_path = os.path.join(os.path.dirname(os.path.dirname(feature_path)), "cache_metadata.json")
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        self.assertEqual(metadata["feature_config"]["center"], True)

        dataset = CachedLogMelDataset([sample], feature_paths, expected_shape=(64, 151))
        self.assertEqual(tuple(dataset[0][0].shape), (1, 64, 151))

        other_paths = precompute_feature_cache(
            {"train": [sample]}, cache_root, replace(cfg, power=1.0)
        )
        self.assertNotEqual(feature_path, other_paths[sample.sample_id])

        invalid_arrays = (
            np.zeros((64, 150), dtype=np.float32),
            np.zeros((64, 151), dtype=np.float64),
            np.full((64, 151), np.nan, dtype=np.float32),
        )
        for invalid in invalid_arrays:
            with self.subTest(invalid_shape=invalid.shape, invalid_dtype=invalid.dtype):
                np.save(feature_path, invalid)
                refreshed = precompute_feature_cache({"train": [sample]}, cache_root, cfg)
                refreshed_feature = np.load(refreshed[sample.sample_id], allow_pickle=False)
                self.assertEqual(refreshed_feature.shape, (64, 151))
                self.assertEqual(refreshed_feature.dtype, np.float32)
                self.assertTrue(np.isfinite(refreshed_feature).all())

    def test_inv_sqrt_class_weights_normalized(self) -> None:
        by_split = load_validated_baseline_samples(
            self.manifest_path, self.p5_dir, strict_baseline=False
        )
        weights, w_map = compute_inv_sqrt_class_weights(by_split["train"], CLASSES)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)
        self.assertEqual(len(w_map), 4)

    def test_compact_cnn_parameter_budget(self) -> None:
        model = CompactLogMelCNN2D()
        n_params = count_parameters(model)
        self.assertLess(n_params, 150000)

    def test_end_to_end_training_and_single_wav_inference(self) -> None:
        summary = run_phase6b_pipeline(self.cfg_path, project_root=self.root)
        self.assertIn(summary["selected_experiment"], {"exp1_cross_entropy_baseline", "exp2_inv_sqrt_weighted_ce"})
        self.assertTrue(os.path.exists(os.path.join(self.reports_dir, "training_report.md")))
        self.assertTrue(os.path.exists(os.path.join(self.reports_dir, "experiment_summary.json")))
        self.assertTrue(os.path.exists(os.path.join(self.reports_dir, "metrics.json")))
        self.assertTrue(os.path.exists(os.path.join(self.reports_dir, "model_feature_spec.json")))

        ckpt_path = os.path.join(self.root, summary["resources"]["selected_checkpoint_path"])
        norm_path = os.path.join(self.root, summary["resources"]["norm_stats_path"])
        wav_path = os.path.join(self.p5_dir, self.rows[0]["extracted_path"])
        pred = infer_single_wav(wav_path, ckpt_path, norm_path)
        self.assertIn(pred["predicted_class"], CLASSES)
        self.assertAlmostEqual(sum(pred["probabilities"].values()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
