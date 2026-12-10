"""Log-Mel spectrogram feature extraction, caching, and train-only normalization."""

from __future__ import annotations

import os
import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf

from annotation_pipeline.src.training.dataset import BaselineSample, validate_feature_array

CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate_hz: int = 32000
    expected_samples: int = 48000
    n_fft: int = 1024
    hop_length: int = 320
    n_mels: int = 64
    fmin_hz: float = 100.0
    fmax_hz: float = 16000.0
    power: float = 2.0
    log_eps: float = 1e-6
    center: bool = True


def expected_feature_shape(cfg: FeatureConfig) -> Tuple[int, int]:
    if cfg.center:
        n_frames = 1 + cfg.expected_samples // cfg.hop_length
    else:
        n_frames = 1 + max(0, (cfg.expected_samples - cfg.n_fft) // cfg.hop_length)
    return cfg.n_mels, n_frames


def _cache_identity(cfg: FeatureConfig) -> Tuple[str, Dict[str, object]]:
    metadata: Dict[str, object] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "feature_config": {
            "sample_rate_hz": cfg.sample_rate_hz,
            "expected_samples": cfg.expected_samples,
            "n_fft": cfg.n_fft,
            "hop_length": cfg.hop_length,
            "n_mels": cfg.n_mels,
            "fmin_hz": cfg.fmin_hz,
            "fmax_hz": cfg.fmax_hz,
            "power": cfg.power,
            "log_eps": cfg.log_eps,
            "center": cfg.center,
            "window": "hann",
            "pad_mode": "constant",
            "htk": False,
            "mel_norm": "slaney",
        },
        "librosa_version": librosa.__version__,
    }
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), metadata


def extract_log_mel_from_waveform(waveform: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """Computes log-power Mel spectrogram (n_mels, n_frames) float32 from a 1D waveform."""
    if sr != cfg.sample_rate_hz:
        raise ValueError(f"Expected sample rate {cfg.sample_rate_hz} Hz, got {sr} Hz")
    if waveform.ndim != 1:
        raise ValueError(f"Expected 1D mono waveform, got shape {waveform.shape}")
    if len(waveform) != cfg.expected_samples:
        raise ValueError(f"Expected {cfg.expected_samples} samples, got {len(waveform)}")

    mel_spec = librosa.feature.melspectrogram(
        y=waveform.astype(np.float32, copy=False),
        sr=cfg.sample_rate_hz,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin_hz,
        fmax=cfg.fmax_hz,
        power=cfg.power,
        center=cfg.center,
        window="hann",
        pad_mode="constant",
        htk=False,
        norm="slaney",
    )
    log_mel = np.log(np.maximum(mel_spec, cfg.log_eps)).astype(np.float32)
    return validate_feature_array(log_mel, expected_feature_shape(cfg), "newly extracted feature")


def extract_log_mel_from_wav(wav_path: str, cfg: FeatureConfig) -> np.ndarray:
    """Loads a WAV file, validates mono/rate/length, and extracts log-Mel spectrogram."""
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        raise ValueError(f"Expected mono WAV, got shape {data.shape} for {wav_path}")
    return extract_log_mel_from_waveform(data, int(sr), cfg)


def precompute_feature_cache(
    samples_by_split: Dict[str, Sequence[BaselineSample]],
    cache_dir: str,
    cfg: FeatureConfig,
) -> Dict[str, str]:
    """Extracts and caches .npy log-Mel spectrograms per sample without loading dataset into RAM."""
    cache_id, metadata = _cache_identity(cfg)
    config_cache_dir = os.path.join(cache_dir, cache_id)
    metadata_path = os.path.join(config_cache_dir, "cache_metadata.json")
    if os.path.isdir(config_cache_dir) and not os.path.exists(metadata_path):
        # A cache directory without a matching record cannot be trusted or overwritten.
        config_cache_dir = os.path.join(cache_dir, f"{cache_id}_unverified_{uuid.uuid4().hex}")
        metadata_path = os.path.join(config_cache_dir, "cache_metadata.json")
    os.makedirs(config_cache_dir, exist_ok=True)
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            existing_metadata = json.load(metadata_file)
        if existing_metadata != metadata:
            raise ValueError(f"Feature cache metadata mismatch: {metadata_path}")
    else:
        with open(metadata_path, "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)

    feature_paths: Dict[str, str] = {}
    for sp, samples in samples_by_split.items():
        sp_dir = os.path.join(config_cache_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        for s in samples:
            out_path = os.path.join(sp_dir, f"{s.sample_id}.npy")
            valid_existing = False
            if os.path.exists(out_path):
                try:
                    validate_feature_array(
                        np.load(out_path, allow_pickle=False),
                        expected_feature_shape(cfg),
                        out_path,
                    )
                    valid_existing = True
                except (OSError, ValueError):
                    valid_existing = False
            if not valid_existing:
                feat = extract_log_mel_from_wav(s.wav_path, cfg)
                temporary_path = f"{out_path}.{uuid.uuid4().hex}.tmp"
                try:
                    with open(temporary_path, "wb") as feature_file:
                        np.save(feature_file, feat, allow_pickle=False)
                    os.replace(temporary_path, out_path)
                finally:
                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)
            feature_paths[s.sample_id] = out_path
    return feature_paths


def fit_train_normalization_stats(
    train_samples: Sequence[BaselineSample],
    feature_paths: Dict[str, str],
    eps: float = 1e-6,
    expected_shape: Tuple[int, int] = (64, 151),
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits per-frequency-bin mean and std strictly on the training split (streaming)."""
    if not train_samples:
        raise ValueError("Cannot fit normalization stats on empty training split")

    first = validate_feature_array(
        np.load(feature_paths[train_samples[0].sample_id], allow_pickle=False),
        expected_shape,
        feature_paths[train_samples[0].sample_id],
    )
    n_mels = first.shape[0]
    sum_c = np.zeros(n_mels, dtype=np.float64)
    sum_sq_c = np.zeros(n_mels, dtype=np.float64)
    total_frames = 0

    for s in train_samples:
        path = feature_paths[s.sample_id]
        feat = validate_feature_array(
            np.load(path, allow_pickle=False),
            expected_shape,
            path,
        ).astype(np.float64)
        sum_c += feat.sum(axis=1)
        sum_sq_c += np.square(feat).sum(axis=1)
        total_frames += feat.shape[1]

    mean = (sum_c / total_frames).reshape(n_mels, 1).astype(np.float32)
    var = np.maximum((sum_sq_c / total_frames) - np.square(mean.reshape(n_mels)), eps)
    std = np.sqrt(var).reshape(n_mels, 1).astype(np.float32)
    return mean, std
