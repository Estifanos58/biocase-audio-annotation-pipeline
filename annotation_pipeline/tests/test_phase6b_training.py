"""Focused unit tests for Phase 6B 4-class audio baseline training."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from annotation_pipeline.scripts.infer_phase6b_baseline import infer_single_wav
from annotation_pipeline.src.training.dataset import CLASSES, load_validated_baseline_samples
from annotation_pipeline.src.training.features import FeatureConfig, extract_log_mel_from_waveform, fit_train_normalization_stats
from annotation_pipeline.src.training.model import CompactLogMelCNN2D, count_parameters
from annotation_pipeline.src.training.trainer import compute_inv_sqrt_class_weights, run_phase6b_pipeline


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
                    rows.append({
                        "sample_id": sid,
                        "recording_id": rid,
                        "assigned_class": cls_name,
                        "split": sp,
                        "extracted_path": rel,
                        "source": "xeno_canto",
                        "model_exposure": "external",
                        "quality_status": "ok",
                        "sample_count": "48000",
                        "sample_rate_hz": "32000",
                        "channels": "1",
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
                    "device": "cpu",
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
        leak_path = os.path.join(self.root, "bad_leak.csv")
        _write_csv(leak_path, list(leak_rows[0].keys()), leak_rows)
        with self.assertRaisesRegex(AssertionError, "Recording-level split leakage"):
            load_validated_baseline_samples(leak_path, self.p5_dir)

    def test_inv_sqrt_class_weights_normalized(self) -> None:
        by_split = load_validated_baseline_samples(self.manifest_path, self.p5_dir)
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
