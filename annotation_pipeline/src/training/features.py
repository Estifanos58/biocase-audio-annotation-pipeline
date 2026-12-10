"""Log-Mel spectrogram feature extraction, caching, and train-only normalization."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf

from annotation_pipeline.src.training.dataset import BaselineSample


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
    )
    log_mel = np.log(np.maximum(mel_spec, cfg.log_eps)).astype(np.float32)
    return log_mel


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
    os.makedirs(cache_dir, exist_ok=True)
    feature_paths: Dict[str, str] = {}
    for sp, samples in samples_by_split.items():
        sp_dir = os.path.join(cache_dir, sp)
        os.makedirs(sp_dir, exist_ok=True)
        for s in samples:
            out_path = os.path.join(sp_dir, f"{s.sample_id}.npy")
            if not os.path.exists(out_path):
                feat = extract_log_mel_from_wav(s.wav_path, cfg)
                np.save(out_path, feat)
            feature_paths[s.sample_id] = out_path
    return feature_paths


def fit_train_normalization_stats(
    train_samples: Sequence[BaselineSample],
    feature_paths: Dict[str, str],
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits per-frequency-bin mean and std strictly on the training split (streaming)."""
    if not train_samples:
        raise ValueError("Cannot fit normalization stats on empty training split")

    first = np.load(feature_paths[train_samples[0].sample_id])
    n_mels = first.shape[0]
    sum_c = np.zeros(n_mels, dtype=np.float64)
    sum_sq_c = np.zeros(n_mels, dtype=np.float64)
    total_frames = 0

    for s in train_samples:
        feat = np.load(feature_paths[s.sample_id]).astype(np.float64)
        sum_c += feat.sum(axis=1)
        sum_sq_c += np.square(feat).sum(axis=1)
        total_frames += feat.shape[1]

    mean = (sum_c / total_frames).reshape(n_mels, 1).astype(np.float32)
    var = np.maximum((sum_sq_c / total_frames) - np.square(mean.reshape(n_mels)), eps)
    std = np.sqrt(var).reshape(n_mels, 1).astype(np.float32)
    return mean, std
