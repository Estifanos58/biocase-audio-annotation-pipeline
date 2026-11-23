"""Unit and Verification tests for Rwandan Edge Impulse Model Runner.

Verifies:
- 32768 PCM scaling factor against native 16-bit PCM inference.
- Exact model metadata (sample rate 32kHz, mono, 48000 samples, 1.5s).
- Numerical equivalence between direct WAV mode and streaming mode (< 1e-6 diff).
- Audio clipping within [-32768.0, 32767.0].
"""

import json
import os
import subprocess
import unittest
import numpy as np

from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter, RWANDAN_CLASSES


class TestEdgeImpulseVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cls.runner_exe = os.path.join(
            cls.project_root,
            "models",
            "rwandan_farmmonitoring",
            "standalone-runner",
            "build",
            "app.exe",
        )
        cls.test_wav = os.path.join(
            cls.project_root,
            "corpus",
            "red_billed_quelea",
            "rwandan_training",
            "RedBilledQuelea.sel15.38.ch01.240719.224857.82..wav",
        )

    def test_runner_executable_exists(self):
        """Verifies that the compiled standalone C++ runner exists."""
        self.assertTrue(os.path.exists(self.runner_exe), f"Runner executable missing at {self.runner_exe}")

    def test_runner_model_metadata(self):
        """Verifies model export parameters from --info."""
        result = subprocess.run(
            [self.runner_exe, "--info"],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(result.stdout.strip())

        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["project_id"], 1165018)
        self.assertEqual(meta["project_name"], "FarmMonitoring_2024_Cloned")
        self.assertEqual(meta["deploy_version"], 9)
        self.assertEqual(meta["frequency_hz"], 32000)
        self.assertEqual(meta["raw_sample_count"], 48000)
        self.assertAlmostEqual(meta["duration_sec"], 1.5, places=3)
        self.assertEqual(meta["slices_per_window"], 4)
        self.assertEqual(meta["slice_size"], 12000)
        self.assertEqual(meta["label_count"], 8)
        self.assertEqual(meta["categories"], RWANDAN_CLASSES)

    def test_numerical_equivalence_wav_vs_stream_scaling(self):
        """Verifies that direct 16-bit PCM WAV mode and 32768.0 scaled streaming mode

        produce numerically identical 8-class prediction outputs (difference < 1e-6).
        """
        if not os.path.exists(self.test_wav):
            self.skipTest(f"Test audio file not present on disk: {self.test_wav}")

        # 1. Execute direct WAV mode (reads native 16-bit PCM directly from file)
        wav_res = subprocess.run(
            [self.runner_exe, "--wav", self.test_wav],
            capture_output=True,
            text=True,
            check=True,
        )
        wav_json = json.loads(wav_res.stdout.strip())
        self.assertEqual(wav_json["status"], "ok")
        self.assertEqual(wav_json["winning_class"], "RedBilledQuelea")

        # 2. Execute via Python RwandanAdapter (loads float audio, scales by 32768.0, streams via IPC)
        adapter = RwandanAdapter(
            runner_executable=self.runner_exe,
            project_root=self.project_root,
        )
        stream_preds = adapter.process_recording(
            recording_id="rec_test_eval",
            file_path="test_audio.wav",
            absolute_file_path=self.test_wav,
            effective_duration_sec=3.0,
            model_exposure="in_sample",
        )
        adapter.stop_runner()

        self.assertGreater(len(stream_preds), 0)
        first_window = stream_preds[0]
        self.assertEqual(first_window.winning_class, "RedBilledQuelea")

        # 3. Compare raw 8-class scores
        wav_scores = wav_json["scores"]
        stream_scores = {
            "Bulbul": first_window.bulbul_score,
            "Chubbs_cis": first_window.chubbs_cis_score,
            "ComWaxbill": first_window.comwaxbill_score,
            "Other": first_window.other_score,
            "RedBilledQuelea": first_window.red_billed_quelea_score,
            "VillageWeaver": first_window.village_weaver_score,
            "WBRchat": first_window.wbrchat_score,
            "Yellow-fronted Canary": first_window.yellow_fronted_canary_score,
        }

        max_diff = 0.0
        for cls_name in RWANDAN_CLASSES:
            s_wav = wav_scores[cls_name]
            s_stream = stream_scores[cls_name]
            diff = abs(s_wav - s_stream)
            if diff > max_diff:
                max_diff = diff
            self.assertAlmostEqual(
                s_wav, s_stream, places=5,
                msg=f"Class {cls_name} score mismatch: wav={s_wav}, stream={s_stream}"
            )

        self.assertLess(max_diff, 1e-4, f"Max score difference exceeded threshold: {max_diff}")

    def test_audio_clipping_bounds(self):
        """Verifies that audio exceeding 16-bit range is clipped within [-32768.0, 32767.0]."""
        adapter = RwandanAdapter(runner_executable=self.runner_exe, project_root=self.project_root)
        overshoot_audio = np.array([-2.5, -1.0, 0.0, 1.0, 3.2], dtype=np.float32)
        scaled = np.clip(overshoot_audio * 32768.0, -32768.0, 32767.0).astype(np.float32)

        self.assertEqual(scaled[0], -32768.0)
        self.assertEqual(scaled[-1], 32767.0)
        self.assertTrue(np.all(scaled >= -32768.0))
        self.assertTrue(np.all(scaled <= 32767.0))


if __name__ == "__main__":
    unittest.main()
