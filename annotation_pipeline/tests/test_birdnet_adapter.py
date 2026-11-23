"""Unit tests for BirdNET Adapter."""

import csv
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from annotation_pipeline.src.birdnet.birdnet_adapter import (
    BIRDNET_MODEL_FILE,
    BIRDNET_MODEL_SHA256,
    BIRDNET_MODEL_SIZE_BYTES,
    BIRDNET_MODEL_VERSION,
    BirdNetAdapter,
    BirdNetPrediction,
)


class TestBirdNetAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = BirdNetAdapter(min_conf=0.10, overlap=0.0)

    def test_model_verification_constants(self):
        """Verifies exact model filename, version, size and SHA-256."""
        self.assertEqual(BIRDNET_MODEL_FILE, "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite")
        self.assertEqual(BIRDNET_MODEL_VERSION, "2.4.0")
        self.assertEqual(BIRDNET_MODEL_SIZE_BYTES, 51726412)
        self.assertEqual(
            BIRDNET_MODEL_SHA256,
            "55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c",
        )

    def test_inference_config_json(self):
        """Verifies inference configuration contains expected CPU parameters."""
        cfg = json.loads(self.adapter._config_json)
        self.assertEqual(cfg["device"], "cpu")
        self.assertEqual(cfg["min_conf"], 0.10)
        self.assertEqual(cfg["overlap"], 0.0)
        self.assertEqual(cfg["window_duration_sec"], 3.0)

    def test_export_predictions_csv(self):
        """Tests exporting BirdNET predictions to CSV."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_csv = os.path.join(tmp_dir, "birdnet_preds.csv")
            pred = BirdNetPrediction(
                recording_id="rec_01",
                file_path="test.wav",
                start_sec=0.0,
                end_sec=3.0,
                scientific_name="Quelea quelea",
                common_name="Red-billed Quelea",
                confidence=0.89,
                mapped_target_class="red_billed_quelea",
                is_target_species=True,
                detection_status="detected",
                model_version="2.4.0",
                inference_config="{}",
            )
            self.adapter.export_predictions_csv([pred], out_csv)
            self.assertTrue(os.path.exists(out_csv))

            with open(out_csv, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 1)
                self.assertEqual(reader[0]["common_name"], "Red-billed Quelea")
                self.assertEqual(reader[0]["mapped_target_class"], "red_billed_quelea")
                self.assertEqual(float(reader[0]["confidence"]), 0.89)

    @patch("subprocess.run")
    def test_process_recording_inference_failure(self, mock_run):
        """Tests graceful failure handling when subprocess returns non-zero exit code."""
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.stderr = "CUDA out of memory or binary missing"
        mock_run.return_value = mock_proc

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        try:
            preds = self.adapter.process_recording(
                recording_id="rec_fail",
                file_path="fail.wav",
                absolute_file_path=temp_wav,
                effective_duration_sec=3.0,
            )
            self.assertEqual(len(preds), 1)
            self.assertEqual(preds[0].detection_status, "inference_failed")
            self.assertEqual(preds[0].confidence, 0.0)
        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)


if __name__ == "__main__":
    unittest.main()
