"""Unit tests for Rwandan Standalone Inference Runner Adapter."""

import os
import tempfile
import unittest
import numpy as np
import soundfile as sf

from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter


class TestRwandanAdapter(unittest.TestCase):
    def setUp(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        exe_path = os.path.join(root, "models", "rwandan_farmmonitoring", "standalone-runner", "build", "app.exe")
        self.adapter = RwandanAdapter(runner_executable=exe_path, project_root=root)

    def test_model_metadata(self):
        """Verifies model metadata matches known Edge Impulse deployment specifications."""
        meta = self.adapter.get_model_metadata()
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["project_id"], 1165018)
        self.assertEqual(meta["deploy_version"], 9)
        self.assertEqual(meta["frequency_hz"], 32000)
        self.assertEqual(meta["raw_sample_count"], 48000)
        self.assertEqual(meta["duration_sec"], 1.5)
        self.assertEqual(meta["label_count"], 8)
        expected_cats = [
            "Bulbul",
            "Chubbs_cis",
            "ComWaxbill",
            "Other",
            "RedBilledQuelea",
            "VillageWeaver",
            "WBRchat",
            "Yellow-fronted Canary",
        ]
        self.assertEqual(meta["categories"], expected_cats)

    def test_single_window_inference(self):
        """Tests sending a single 48,000 float32 window to the streaming runner."""
        self.adapter.start_runner()
        try:
            # Create synthetic silent window
            silence = np.zeros(48000, dtype=np.float32)
            res = self.adapter.infer_window(silence, window_id=101)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["window_id"], 101)
            self.assertIn("winning_class", res)
            self.assertIn("scores", res)
            self.assertEqual(len(res["scores"]), 8)
            self.assertIn("timing", res)
        finally:
            self.adapter.stop_runner()

    def _create_temp_wav(self, duration_sec: float, sample_rate: int = 32000, extra_samples: int = 0) -> str:
        num_samples = int(duration_sec * sample_rate) + extra_samples
        # Low-amplitude sine wave to simulate audio
        t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, audio, sample_rate, subtype="PCM_16")
        return tmp.name

    def test_window_generation_3_0_sec_recording(self):
        """A 3.0s recording must generate exactly two 1.5s windows, never three, even with extra trailing samples."""
        self.adapter.start_runner()
        try:
            # Case A: exactly 96,000 samples (3.000s)
            wav_exact = self._create_temp_wav(3.0, 32000, extra_samples=0)
            preds_exact = self.adapter.process_recording(
                recording_id="rec_3s_exact",
                file_path="test_3s_exact.wav",
                absolute_file_path=wav_exact,
                model_exposure="external",
                effective_duration_sec=3.0,
            )
            os.remove(wav_exact)
            self.assertEqual(len(preds_exact), 2, "3.0s exact recording must generate exactly 2 windows")
            self.assertEqual(preds_exact[0].start_sec, 0.0)
            self.assertEqual(preds_exact[0].end_sec, 1.5)
            self.assertEqual(preds_exact[0].real_samples, 48000)
            self.assertEqual(preds_exact[0].padding_samples, 0)
            self.assertEqual(preds_exact[0].status, "ok")
            self.assertEqual(preds_exact[1].start_sec, 1.5)
            self.assertEqual(preds_exact[1].end_sec, 3.0)
            self.assertEqual(preds_exact[1].real_samples, 48000)
            self.assertEqual(preds_exact[1].status, "ok")

            # Case B: 3.0s recording with 3 extra samples (96,003 samples, typical MP3 decode jitter)
            wav_jitter = self._create_temp_wav(3.0, 32000, extra_samples=3)
            preds_jitter = self.adapter.process_recording(
                recording_id="rec_3s_jitter",
                file_path="test_3s_jitter.wav",
                absolute_file_path=wav_jitter,
                model_exposure="external",
                effective_duration_sec=3.0,
            )
            os.remove(wav_jitter)
            self.assertEqual(len(preds_jitter), 2, "3.0s recording with trailing samples must generate exactly 2 windows, not 3")
            self.assertEqual(preds_jitter[0].end_sec, 1.5)
            self.assertEqual(preds_jitter[1].end_sec, 3.0)
            self.assertEqual(preds_jitter[1].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_window_generation_2_75_sec_recording(self):
        """A 2.75s recording must generate 2 windows, with window 1 being a legitimate partial window (1.25s real audio)."""
        self.adapter.start_runner()
        try:
            wav = self._create_temp_wav(2.75, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_2_75s",
                file_path="test_2_75s.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=2.75,
            )
            os.remove(wav)
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0].start_sec, 0.0)
            self.assertEqual(preds[0].end_sec, 1.5)
            self.assertFalse(preds[0].is_padded)
            self.assertEqual(preds[0].status, "ok")

            self.assertEqual(preds[1].start_sec, 1.5)
            self.assertEqual(preds[1].end_sec, 2.75)
            self.assertTrue(preds[1].is_padded)
            self.assertEqual(preds[1].real_samples, 40000)  # 1.25s * 32000
            self.assertEqual(preds[1].padding_samples, 8000)
            self.assertAlmostEqual(preds[1].valid_audio_fraction, 40000 / 48000, places=3)
            self.assertEqual(preds[1].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_window_generation_1_5_sec_recording(self):
        """A 1.5s recording must generate exactly one valid window."""
        self.adapter.start_runner()
        try:
            wav = self._create_temp_wav(1.5, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_1_5s",
                file_path="test_1_5s.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=1.5,
            )
            os.remove(wav)
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0].start_sec, 0.0)
            self.assertEqual(preds[0].end_sec, 1.5)
            self.assertEqual(preds[0].real_samples, 48000)
            self.assertEqual(preds[0].padding_samples, 0)
            self.assertFalse(preds[0].is_padded)
            self.assertEqual(preds[0].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_window_generation_shorter_than_1_5_sec_recording(self):
        """A 1.0s recording (shorter than 1.5s but >= 0.5s) must be preserved as legitimate partial window."""
        self.adapter.start_runner()
        try:
            wav = self._create_temp_wav(1.0, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_1_0s",
                file_path="test_1_0s.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=1.0,
            )
            os.remove(wav)
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0].start_sec, 0.0)
            self.assertEqual(preds[0].end_sec, 1.0)
            self.assertTrue(preds[0].is_padded)
            self.assertEqual(preds[0].real_samples, 32000)
            self.assertEqual(preds[0].padding_samples, 16000)
            self.assertAlmostEqual(preds[0].valid_audio_fraction, 32000 / 48000, places=3)
            self.assertEqual(preds[0].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_window_generation_extremely_short_recording(self):
        """An extremely short recording (0.15s, below 0.50s minimum) must be marked as insufficient_audio."""
        self.adapter.start_runner()
        try:
            wav = self._create_temp_wav(0.15, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_short",
                file_path="test_short.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=0.15,
            )
            os.remove(wav)
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0].start_sec, 0.0)
            self.assertEqual(preds[0].end_sec, 0.15)
            self.assertEqual(preds[0].real_samples, 4800)  # 0.15s * 32000
            self.assertEqual(preds[0].padding_samples, 43200)
            self.assertAlmostEqual(preds[0].valid_audio_fraction, 0.1, places=3)
            self.assertEqual(preds[0].status, "insufficient_audio")
            self.assertEqual(preds[0].winning_class, "none")
            self.assertEqual(preds[0].winning_score, 0.0)
            self.assertEqual(preds[0].mapped_target_class, "")
            self.assertEqual(preds[0].other_score, 0.0)
        finally:
            self.adapter.stop_runner()


    def test_window_generation_2_75s_manifest_with_3s_decoded_audio(self):
        """Regression Test: 2.75s manifest with 3.0s decoded audio bounds window 1 to exactly 1.25s real audio, never passing extra samples."""
        self.adapter.start_runner()
        try:
            # 3.0s audio decoded (96,000 samples), but manifest says 2.75s
            wav = self._create_temp_wav(3.0, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_2_75s_manifest",
                file_path="test_2_75s_manifest.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=2.75,
            )
            os.remove(wav)
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0].start_sec, 0.0)
            self.assertEqual(preds[0].end_sec, 1.5)
            self.assertEqual(preds[0].real_samples, 48000)
            self.assertEqual(preds[0].status, "ok")

            # Second window must be bounded to 2.75s - 1.5s = 1.25s real audio (40,000 samples)
            self.assertEqual(preds[1].start_sec, 1.5)
            self.assertEqual(preds[1].end_sec, 2.75)
            self.assertEqual(preds[1].real_samples, 40000, "Window 1 must contain exactly 1.25s (40,000 samples), not 1.5s")
            self.assertEqual(preds[1].padding_samples, 8000)
            self.assertEqual(preds[1].window_real_duration_sec, 1.25)
            self.assertEqual(preds[1].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_decoded_shorter_than_manifest_never_fabricates_samples(self):
        """Regression Test: Decoded audio (2.0s) shorter than manifest (3.0s) never fabricates missing samples."""
        self.adapter.start_runner()
        try:
            wav = self._create_temp_wav(2.0, 32000)
            preds = self.adapter.process_recording(
                recording_id="rec_shorter_decoded",
                file_path="test_shorter_decoded.wav",
                absolute_file_path=wav,
                model_exposure="external",
                effective_duration_sec=3.0,  # Manifest claims 3.0s, but file is 2.0s
            )
            os.remove(wav)
            self.assertEqual(len(preds), 2)
            self.assertEqual(preds[0].real_samples, 48000)
            self.assertEqual(preds[0].end_sec, 1.5)
            # Window 1 only has remaining 0.5s (16,000 samples), NOT fabricated 1.5s
            self.assertEqual(preds[1].start_sec, 1.5)
            self.assertEqual(preds[1].end_sec, 2.0)
            self.assertEqual(preds[1].real_samples, 16000)
            self.assertEqual(preds[1].padding_samples, 32000)
            self.assertEqual(preds[1].window_real_duration_sec, 0.5)
            self.assertEqual(preds[1].status, "ok")
        finally:
            self.adapter.stop_runner()

    def test_boundary_cases_at_0_499s_and_0_50s(self):
        """Regression Test: Boundary test at 0.499s (insufficient) and exactly 0.50s (legitimate partial window)."""
        self.adapter.start_runner()
        try:
            # 0.499s (15,968 samples < 16,000)
            wav_under = self._create_temp_wav(0.499, 32000)
            preds_under = self.adapter.process_recording(
                recording_id="rec_0_499s",
                file_path="test_0_499s.wav",
                absolute_file_path=wav_under,
                model_exposure="external",
                effective_duration_sec=0.499,
            )
            os.remove(wav_under)
            self.assertEqual(len(preds_under), 1)
            self.assertEqual(preds_under[0].status, "insufficient_audio")
            self.assertEqual(preds_under[0].winning_class, "none")
            self.assertEqual(preds_under[0].winning_score, 0.0)

            # Exactly 0.50s (16,000 samples)
            wav_exact = self._create_temp_wav(0.50, 32000)
            preds_exact = self.adapter.process_recording(
                recording_id="rec_0_50s",
                file_path="test_0_50s.wav",
                absolute_file_path=wav_exact,
                model_exposure="external",
                effective_duration_sec=0.50,
            )
            os.remove(wav_exact)
            self.assertEqual(len(preds_exact), 1)
            self.assertEqual(preds_exact[0].status, "ok")
            self.assertEqual(preds_exact[0].real_samples, 16000)
            self.assertEqual(preds_exact[0].padding_samples, 32000)
            self.assertEqual(preds_exact[0].window_real_duration_sec, 0.50)
        finally:
            self.adapter.stop_runner()


    def test_nominal_duration_tolerance_boundaries(self):
        """Regression Test: Boundary tests around 5.0ms normalization tolerance (below, within, at, above)."""
        from annotation_pipeline.src.inventory.manifest_loader import NOMINAL_DURATION_TOLERANCE_SEC
        self.assertEqual(NOMINAL_DURATION_TOLERANCE_SEC, 0.005, "Authoritative tolerance must be exactly 5.0ms (0.005s)")

        self.adapter.start_runner()
        try:
            # 1. Within tolerance: 3.002s (diff = 2.0ms <= 5.0ms) with 3.002s audio -> normalized to 3.0s, exactly 2 full windows
            wav_within = self._create_temp_wav(3.002, 32000)
            preds_within = self.adapter.process_recording(
                recording_id="rec_3_002s",
                file_path="test_3_002s.wav",
                absolute_file_path=wav_within,
                model_exposure="in_sample",
                effective_duration_sec=3.002,
            )
            os.remove(wav_within)
            self.assertEqual(len(preds_within), 2, "3.002s (within 5ms) must normalize to exactly 2 windows")
            self.assertEqual(preds_within[0].real_samples, 48000)
            self.assertEqual(preds_within[1].real_samples, 48000)

            # 2. At boundary: 3.005s (diff = 5.0ms <= 5.0ms) with 3.005s audio -> normalized to 3.0s, exactly 2 full windows
            wav_boundary = self._create_temp_wav(3.005, 32000)
            preds_boundary = self.adapter.process_recording(
                recording_id="rec_3_005s",
                file_path="test_3_005s.wav",
                absolute_file_path=wav_boundary,
                model_exposure="in_sample",
                effective_duration_sec=3.005,
            )
            os.remove(wav_boundary)
            self.assertEqual(len(preds_boundary), 2, "3.005s (exact 5ms boundary) must normalize to exactly 2 windows")
            self.assertEqual(preds_boundary[0].real_samples, 48000)
            self.assertEqual(preds_boundary[1].real_samples, 48000)

            # 3. Above boundary: 3.006s (diff = 6.0ms > 5.0ms) with 3.006s audio -> NOT normalized to 3.0s
            # 3.006s audio @ 32kHz = 96,192 samples -> 2 full windows (96,000) + 1 underfilled tail window (192 samples < 16,000)
            wav_above = self._create_temp_wav(3.006, 32000)
            preds_above = self.adapter.process_recording(
                recording_id="rec_3_006s",
                file_path="test_3_006s.wav",
                absolute_file_path=wav_above,
                model_exposure="in_sample",
                effective_duration_sec=3.006,
            )
            os.remove(wav_above)
            self.assertEqual(len(preds_above), 3, "3.006s (above 5ms boundary) must not normalize; emits 3 windows")
            self.assertEqual(preds_above[2].real_samples, 192)
            self.assertEqual(preds_above[2].status, "insufficient_audio")

            # 4. Below boundary: 2.994s (diff = 6.0ms > 5.0ms) with 2.994s audio -> NOT normalized to 3.0s
            # 2.994s audio @ 32kHz = 95,808 samples -> window 0: 48,000; window 1: 47,808 samples (1.494s real audio, ok)
            wav_below = self._create_temp_wav(2.994, 32000)
            preds_below = self.adapter.process_recording(
                recording_id="rec_2_994s",
                file_path="test_2_994s.wav",
                absolute_file_path=wav_below,
                model_exposure="in_sample",
                effective_duration_sec=2.994,
            )
            os.remove(wav_below)
            self.assertEqual(len(preds_below), 2)
            self.assertEqual(preds_below[1].real_samples, 47808)
            self.assertEqual(preds_below[1].padding_samples, 192)
            self.assertEqual(preds_below[1].status, "ok")
        finally:
            self.adapter.stop_runner()


if __name__ == "__main__":
    unittest.main()
