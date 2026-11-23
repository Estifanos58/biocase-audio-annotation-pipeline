"""Rwandan Model Inference Adapter.

Manages execution of the compiled C++ Edge Impulse standalone runner, streaming audio
windows, collecting all 8 raw class scores and timing, and mapping native classes
to the target taxonomy.
"""

import csv
import json
import logging
import os
import struct
import subprocess
from dataclasses import asdict, dataclass
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa

from ..inventory.manifest_loader import NOMINAL_DURATION_TOLERANCE_SEC

logger = logging.getLogger(__name__)

# Output categories in exact order from model_variables.h
RWANDAN_CLASSES = [
    "Bulbul",
    "Chubbs_cis",
    "ComWaxbill",
    "Other",
    "RedBilledQuelea",
    "VillageWeaver",
    "WBRchat",
    "Yellow-fronted Canary",
]

# Exact mapping to 5-class target taxonomy
# NOTE: 'Other' is a mixed background category containing non-target birds and environmental sounds.
# It MUST NOT be mapped automatically to environment_sounds or non_target_bird.
RWANDAN_TAXONOMY_MAP = {
    "Bulbul": "common_bulbul",
    "Chubbs_cis": "non_target_bird",
    "ComWaxbill": "non_target_bird",
    "Other": "",  # Unmapped (mixed background)
    "RedBilledQuelea": "red_billed_quelea",
    "VillageWeaver": "village_weaver",
    "WBRchat": "non_target_bird",
    "Yellow-fronted Canary": "non_target_bird",
}


@dataclass
class RwandanPrediction:
    recording_id: str
    file_path: str
    start_sec: float
    end_sec: float
    window_index: int
    is_padded: bool
    padding_samples: int
    bulbul_score: float
    chubbs_cis_score: float
    comwaxbill_score: float
    other_score: float
    red_billed_quelea_score: float
    village_weaver_score: float
    wbrchat_score: float
    yellow_fronted_canary_score: float
    winning_index: int
    winning_class: str
    winning_score: float
    mapped_target_class: str
    model_version: str
    model_exposure: str
    dsp_time_ms: float
    classification_time_ms: float
    status: str
    real_samples: int = 48000
    actual_duration_sec: float = 1.5
    valid_audio_fraction: float = 1.0
    window_real_duration_sec: float = 1.5

    def to_dict(self) -> Dict:
        return asdict(self)


class RwandanAdapter:
    def __init__(
        self,
        runner_executable: str = "models/rwandan_farmmonitoring/standalone-runner/build/app.exe",
        project_root: Optional[str] = None,
        sample_rate_hz: int = 32000,
        window_duration_sec: float = 1.5,
        hop_duration_sec: float = 1.5,
        scale_factor: float = 32768.0,
        model_version: str = "FarmMonitoring_2024_Cloned_v9_float32",
        min_usable_audio_sec: float = 0.50,
    ):
        self.project_root = project_root or os.getcwd()
        self.runner_executable = os.path.normpath(
            os.path.join(self.project_root, runner_executable)
            if not os.path.isabs(runner_executable)
            else runner_executable
        )
        self.sample_rate_hz = sample_rate_hz
        self.window_duration_sec = window_duration_sec
        self.hop_duration_sec = hop_duration_sec
        self.window_samples = int(sample_rate_hz * window_duration_sec)
        self.hop_samples = int(sample_rate_hz * hop_duration_sec)
        self.scale_factor = scale_factor
        self.model_version = model_version
        self.min_usable_audio_sec = min_usable_audio_sec
        self.min_usable_samples = int(sample_rate_hz * min_usable_audio_sec)
        self._proc: Optional[subprocess.Popen] = None

    def start_runner(self) -> None:
        """Starts the C++ standalone runner in binary streaming mode."""
        if not os.path.exists(self.runner_executable):
            raise FileNotFoundError(f"Rwandan runner executable not found: {self.runner_executable}")

        logger.info("Starting Rwandan runner process: %s", self.runner_executable)
        self._proc = subprocess.Popen(
            [self.runner_executable, "--stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def stop_runner(self) -> None:
        """Stops the streaming runner cleanly."""
        if self._proc is not None:
            try:
                # Send termination signal (-1)
                self._proc.stdin.write(struct.pack("<ii", -1, 0))
                self._proc.stdin.flush()
                self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception as e:
                logger.warning("Error stopping runner process: %s. Terminating.", e)
                self._proc.terminate()
            finally:
                if self._proc.stdout:
                    self._proc.stdout.close()
                if self._proc.stderr:
                    self._proc.stderr.close()
                self._proc = None

    def get_model_metadata(self) -> Dict:
        """Invokes the runner with --info and returns model metadata."""
        if not os.path.exists(self.runner_executable):
            raise FileNotFoundError(f"Rwandan runner executable not found: {self.runner_executable}")

        result = subprocess.run(
            [self.runner_executable, "--info"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout.strip())

    def _load_audio_resampled(self, file_path: str) -> np.ndarray:
        """Loads audio, handles mono conversion and resamples to target sample rate."""
        # Use soundfile first; fall back to librosa if needed
        try:
            audio, sr = sf.read(file_path, always_2d=False)
        except Exception:
            audio, sr = librosa.load(file_path, sr=None, mono=False)

        # Convert to mono if multi-channel
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample to 32,000 Hz if necessary
        if sr != self.sample_rate_hz:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate_hz)

        # Scale float [-1.0, 1.0] to 16-bit PCM amplitude scale and clip to valid range
        scaled_audio = np.clip(audio * self.scale_factor, -32768.0, 32767.0).astype(np.float32)
        return scaled_audio

    def infer_window(
        self,
        samples: np.ndarray,
        window_id: int,
    ) -> Dict:
        """Sends a single 48,000 sample float32 window to the streaming runner."""
        if self._proc is None or self._proc.poll() is not None:
            self.start_runner()

        if len(samples) != self.window_samples:
            raise ValueError(
                f"Expected {self.window_samples} samples, got {len(samples)}"
            )

        # Ensure float32 contiguous array
        if samples.dtype != np.float32 or not samples.flags["C_CONTIGUOUS"]:
            samples = np.ascontiguousarray(samples, dtype=np.float32)

        header = struct.pack("<ii", window_id, self.window_samples)
        payload = header + samples.tobytes()

        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

        line = self._proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            stderr_err = self._proc.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Runner process returned empty response. Stderr: {stderr_err}")

        return json.loads(line)

    def process_recording(
        self,
        recording_id: str,
        file_path: str,
        absolute_file_path: str,
        model_exposure: str,
        effective_duration_sec: float,
    ) -> List[RwandanPrediction]:
        """Processes an entire recording, extracting valid 1.5s windows according to actual audio length."""
        predictions = []

        try:
            audio = self._load_audio_resampled(absolute_file_path)
        except Exception as e:
            logger.error("Failed to load audio for %s: %s", recording_id, e)
            # Create a single inference_failed record
            fail_pred = RwandanPrediction(
                recording_id=recording_id,
                file_path=file_path,
                start_sec=0.0,
                end_sec=effective_duration_sec,
                window_index=0,
                is_padded=False,
                padding_samples=0,
                bulbul_score=0.0,
                chubbs_cis_score=0.0,
                comwaxbill_score=0.0,
                other_score=0.0,
                red_billed_quelea_score=0.0,
                village_weaver_score=0.0,
                wbrchat_score=0.0,
                yellow_fronted_canary_score=0.0,
                winning_index=-1,
                winning_class="none",
                winning_score=0.0,
                mapped_target_class="",
                model_version=self.model_version,
                model_exposure=model_exposure,
                dsp_time_ms=0.0,
                classification_time_ms=0.0,
                status="inference_failed",
                real_samples=0,
                actual_duration_sec=effective_duration_sec,
                valid_audio_fraction=0.0,
                window_real_duration_sec=0.0,
            )
            return [fail_pred]

        decoded_samples = len(audio)
        if decoded_samples == 0:
            return []

        recording_actual_duration_sec = round(decoded_samples / self.sample_rate_hz, 4)

        # Standardize 3.0s nominal duration when within minor container jitter (<= 5.0ms)
        eff_dur = effective_duration_sec
        if eff_dur > 0 and abs(eff_dur - 3.0) <= NOMINAL_DURATION_TOLERANCE_SEC:
            eff_dur = 3.0

        # Compute effective sample boundary from decoded sample count and manifest duration
        if eff_dur > 0:
            manifest_max_samples = int(round(eff_dur * self.sample_rate_hz))
            effective_sample_boundary = min(decoded_samples, manifest_max_samples)
        else:
            effective_sample_boundary = decoded_samples

        # Never pass samples beyond that boundary to the model
        bounded_audio = audio[:effective_sample_boundary]
        total_samples = len(bounded_audio)
        if total_samples == 0:
            return []

        actual_duration_sec = recording_actual_duration_sec

        start_idx = 0
        window_idx = 0

        while start_idx < total_samples:
            remaining_samples = total_samples - start_idx
            if remaining_samples <= 0:
                break

            real_samples = min(self.window_samples, remaining_samples)
            padding_samples = self.window_samples - real_samples
            is_padded = padding_samples > 0
            valid_audio_fraction = round(real_samples / self.window_samples, 4)
            window_real_duration_sec = round(real_samples / self.sample_rate_hz, 4)

            start_sec = round(start_idx / self.sample_rate_hz, 4)
            end_sec = round((start_idx + real_samples) / self.sample_rate_hz, 4)

            # Reject zero-duration or inverted intervals
            if end_sec <= start_sec:
                break

            # Minimum usable-audio policy:
            # Incomplete final windows containing less than min_usable_audio_sec (default 0.50s / 16,000 samples)
            # are marked as 'insufficient_audio' rather than zero-padded to inference (which hallucinated 'Other: 1.0').
            # Legitimate partial windows with >= min_usable_audio_sec are preserved and inferred.
            if real_samples < self.min_usable_samples:
                pred = RwandanPrediction(
                    recording_id=recording_id,
                    file_path=file_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    window_index=window_idx,
                    is_padded=is_padded,
                    padding_samples=padding_samples,
                    bulbul_score=0.0,
                    chubbs_cis_score=0.0,
                    comwaxbill_score=0.0,
                    other_score=0.0,
                    red_billed_quelea_score=0.0,
                    village_weaver_score=0.0,
                    wbrchat_score=0.0,
                    yellow_fronted_canary_score=0.0,
                    winning_index=-1,
                    winning_class="none",
                    winning_score=0.0,
                    mapped_target_class="",
                    model_version=self.model_version,
                    model_exposure=model_exposure,
                    dsp_time_ms=0.0,
                    classification_time_ms=0.0,
                    status="insufficient_audio",
                    real_samples=real_samples,
                    actual_duration_sec=actual_duration_sec,
                    valid_audio_fraction=valid_audio_fraction,
                    window_real_duration_sec=window_real_duration_sec,
                )
                predictions.append(pred)
                break

            # Legitimate window (sufficient real audio >= min_usable_audio_sec)
            chunk = bounded_audio[start_idx : start_idx + real_samples]
            if is_padded:
                chunk = np.pad(chunk, (0, padding_samples), mode="constant")

            try:
                res = self.infer_window(chunk, window_idx)
                status = res.get("status", "ok")
                scores = res.get("scores", {})
                timing = res.get("timing", {})

                winning_class = res.get("winning_class", "")
                mapped_class = RWANDAN_TAXONOMY_MAP.get(winning_class, "")

                pred = RwandanPrediction(
                    recording_id=recording_id,
                    file_path=file_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    window_index=window_idx,
                    is_padded=is_padded,
                    padding_samples=padding_samples,
                    bulbul_score=scores.get("Bulbul", 0.0),
                    chubbs_cis_score=scores.get("Chubbs_cis", 0.0),
                    comwaxbill_score=scores.get("ComWaxbill", 0.0),
                    other_score=scores.get("Other", 0.0),
                    red_billed_quelea_score=scores.get("RedBilledQuelea", 0.0),
                    village_weaver_score=scores.get("VillageWeaver", 0.0),
                    wbrchat_score=scores.get("WBRchat", 0.0),
                    yellow_fronted_canary_score=scores.get("Yellow-fronted Canary", 0.0),
                    winning_index=res.get("winning_index", -1),
                    winning_class=winning_class,
                    winning_score=res.get("winning_score", 0.0),
                    mapped_target_class=mapped_class,
                    model_version=self.model_version,
                    model_exposure=model_exposure,
                    dsp_time_ms=timing.get("dsp_ms", 0.0),
                    classification_time_ms=timing.get("classification_ms", 0.0),
                    status=status,
                    real_samples=real_samples,
                    actual_duration_sec=actual_duration_sec,
                    valid_audio_fraction=valid_audio_fraction,
                    window_real_duration_sec=window_real_duration_sec,
                )
            except Exception as e:
                logger.error("Inference error for window %d of %s: %s", window_idx, recording_id, e)
                pred = RwandanPrediction(
                    recording_id=recording_id,
                    file_path=file_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    window_index=window_idx,
                    is_padded=is_padded,
                    padding_samples=padding_samples,
                    bulbul_score=0.0,
                    chubbs_cis_score=0.0,
                    comwaxbill_score=0.0,
                    other_score=0.0,
                    red_billed_quelea_score=0.0,
                    village_weaver_score=0.0,
                    wbrchat_score=0.0,
                    yellow_fronted_canary_score=0.0,
                    winning_index=-1,
                    winning_class="none",
                    winning_score=0.0,
                    mapped_target_class="",
                    model_version=self.model_version,
                    model_exposure=model_exposure,
                    dsp_time_ms=0.0,
                    classification_time_ms=0.0,
                    status="inference_failed",
                    real_samples=real_samples,
                    actual_duration_sec=actual_duration_sec,
                    valid_audio_fraction=valid_audio_fraction,
                    window_real_duration_sec=window_real_duration_sec,
                )

            predictions.append(pred)
            window_idx += 1
            start_idx += self.hop_samples

            # If audio has been completely covered (including tail), finish
            if start_idx >= total_samples or (is_padded and start_idx + self.hop_samples >= total_samples):
                break

        return predictions

    @staticmethod
    def export_predictions_csv(predictions: List[RwandanPrediction], output_csv_path: str) -> None:
        """Exports predictions to rwandan_model_predictions.csv."""
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        fieldnames = [
            "recording_id",
            "file_path",
            "start_sec",
            "end_sec",
            "window_index",
            "is_padded",
            "padding_samples",
            "real_samples",
            "actual_duration_sec",
            "window_real_duration_sec",
            "valid_audio_fraction",
            "bulbul_score",
            "chubbs_cis_score",
            "comwaxbill_score",
            "other_score",
            "red_billed_quelea_score",
            "village_weaver_score",
            "wbrchat_score",
            "yellow_fronted_canary_score",
            "winning_index",
            "winning_class",
            "winning_score",
            "mapped_target_class",
            "model_version",
            "model_exposure",
            "dsp_time_ms",
            "classification_time_ms",
            "status",
        ]
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for p in predictions:
                writer.writerow(p.to_dict())
        logger.info("Exported %d Rwandan model predictions to %s", len(predictions), output_csv_path)
