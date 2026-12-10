"""Dataset loading, strict restriction enforcement, and lazy PyTorch Dataset."""

from __future__ import annotations

import csv
import hashlib
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

CLASSES: Tuple[str, ...] = (
    "common_bulbul",
    "non_target_bird",
    "red_billed_quelea",
    "village_weaver",
)
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
VALID_SPLITS: Tuple[str, ...] = ("train", "val", "test")
EXPECTED_BASELINE_SPLIT_COUNTS = {"train": 4172, "val": 898, "test": 786}
EXPECTED_BASELINE_CLASS_COUNTS = {
    "common_bulbul": 1939,
    "non_target_bird": 2814,
    "red_billed_quelea": 398,
    "village_weaver": 705,
}
EXPECTED_BASELINE_CLASS_SPLIT_COUNTS = {
    "train": {
        "common_bulbul": 1314,
        "non_target_bird": 2040,
        "red_billed_quelea": 306,
        "village_weaver": 512,
    },
    "val": {
        "common_bulbul": 353,
        "non_target_bird": 388,
        "red_billed_quelea": 40,
        "village_weaver": 117,
    },
    "test": {
        "common_bulbul": 272,
        "non_target_bird": 386,
        "red_billed_quelea": 52,
        "village_weaver": 76,
    },
}


def validate_feature_array(
    feature: np.ndarray,
    expected_shape: Tuple[int, int],
    feature_path: str = "feature",
) -> np.ndarray:
    """Rejects cached feature arrays that do not match the baseline representation."""
    if feature.shape != expected_shape:
        raise ValueError(f"Invalid feature shape in {feature_path}: {feature.shape} != {expected_shape}")
    if feature.dtype != np.float32:
        raise ValueError(f"Invalid feature dtype in {feature_path}: {feature.dtype} != float32")
    if not np.isfinite(feature).all():
        raise ValueError(f"Non-finite feature values in {feature_path}")
    return feature


def _read_manifest_bool(value: str, column: str, sample_id: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Invalid boolean value for {column} in baseline sample {sample_id}: {value!r}")
    return normalized == "true"


def _resolve_wav_path(dataset_root: str, extracted_path: str, sample_id: str) -> str:
    if not extracted_path.strip():
        raise ValueError(f"Empty extracted_path in baseline sample {sample_id}")

    root = Path(dataset_root).resolve()
    candidate = (root / extracted_path.strip()).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"WAV path escapes configured dataset root for {sample_id}: {extracted_path}"
        ) from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing baseline WAV file for {sample_id}: {candidate}")
    return str(candidate)


def _verify_wav_file(
    wav_path: str,
    expected_checksum: str,
    sample_id: str,
    expected_sample_rate_hz: int,
    expected_samples: int,
    expected_channels: int,
) -> None:
    checksum = expected_checksum.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
        raise ValueError(f"Malformed SHA-256 checksum in baseline sample {sample_id}: {checksum!r}")

    digest = hashlib.sha256()
    with open(wav_path, "rb") as wav_file:
        for chunk in iter(lambda: wav_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_checksum = digest.hexdigest()
    if actual_checksum.lower() != checksum.lower():
        raise ValueError(
            f"WAV checksum mismatch for {sample_id}: expected {checksum.lower()}, got {actual_checksum}"
        )

    info = sf.info(wav_path)
    actual = {
        "format": info.format,
        "subtype": info.subtype,
        "sample_rate_hz": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
    }
    expected = {
        "format": "WAV",
        "subtype": "PCM_16",
        "sample_rate_hz": expected_sample_rate_hz,
        "channels": expected_channels,
        "frames": expected_samples,
    }
    if actual != expected:
        raise ValueError(f"Audio metadata mismatch for {sample_id}: expected {expected}, got {actual}")


def _validate_strict_baseline_counts(
    samples_by_split: Dict[str, List["BaselineSample"]],
) -> None:
    total = sum(len(samples) for samples in samples_by_split.values())
    if total != 5856:
        raise ValueError(f"Strict Phase 6A baseline must contain 5856 samples, got {total}")

    split_counts = {split: len(samples) for split, samples in samples_by_split.items()}
    if split_counts != EXPECTED_BASELINE_SPLIT_COUNTS:
        raise ValueError(
            f"Strict Phase 6A split counts mismatch: expected {EXPECTED_BASELINE_SPLIT_COUNTS}, got {split_counts}"
        )

    class_counts: Dict[str, int] = defaultdict(int)
    class_split_counts: Dict[str, Dict[str, int]] = {
        split: defaultdict(int) for split in VALID_SPLITS
    }
    for split, samples in samples_by_split.items():
        for sample in samples:
            class_counts[sample.assigned_class] += 1
            class_split_counts[split][sample.assigned_class] += 1

    actual_class_counts = {name: class_counts[name] for name in CLASSES}
    if actual_class_counts != EXPECTED_BASELINE_CLASS_COUNTS:
        raise ValueError(
            "Strict Phase 6A class counts mismatch: "
            f"expected {EXPECTED_BASELINE_CLASS_COUNTS}, got {actual_class_counts}"
        )

    actual_class_split_counts = {
        split: {name: class_split_counts[split][name] for name in CLASSES}
        for split in VALID_SPLITS
    }
    if actual_class_split_counts != EXPECTED_BASELINE_CLASS_SPLIT_COUNTS:
        raise ValueError(
            "Strict Phase 6A class/split counts mismatch: "
            f"expected {EXPECTED_BASELINE_CLASS_SPLIT_COUNTS}, got {actual_class_split_counts}"
        )


@dataclass(frozen=True)
class BaselineSample:
    sample_id: str
    recording_id: str
    assigned_class: str
    label_idx: int
    split: str
    wav_path: str
    source: str
    model_exposure: str
    sample_count: int
    sample_rate_hz: int
    channels: int


def load_validated_baseline_samples(
    manifest_path: str,
    phase5_run_dir: str,
    expected_sample_rate_hz: int = 32000,
    expected_samples: int = 48000,
    expected_channels: int = 1,
    allowed_classes: Sequence[str] = CLASSES,
    strict_baseline: bool = True,
) -> Dict[str, List[BaselineSample]]:
    """Loads and validates baseline_candidate_manifest.csv, returning samples grouped by split."""
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Baseline manifest not found: {manifest_path}")

    class_map = {c: i for i, c in enumerate(allowed_classes)}
    by_split: Dict[str, List[BaselineSample]] = {sp: [] for sp in VALID_SPLITS}
    seen_ids: Set[str] = set()
    rec_splits: Dict[str, Set[str]] = defaultdict(set)

    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "sample_id",
            "recording_id",
            "assigned_class",
            "split",
            "extracted_path",
            "source",
            "model_exposure",
            "quality_status",
            "sample_count",
            "sample_rate_hz",
            "channels",
            "dataset_group",
            "parent_recording_id",
            "file_checksum",
            "verification_status",
            "is_machine_generated",
            "is_human_verified",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Baseline manifest missing columns: {sorted(missing)}")

        for row in reader:
            sid = row["sample_id"].strip()
            rid = row["recording_id"].strip()
            cls_name = row["assigned_class"].strip()
            sp = row["split"].strip()
            src = row["source"].strip()
            exposure = row["model_exposure"].strip()
            q_status = row["quality_status"].strip()
            n_samp = int(row["sample_count"])
            sr = int(row["sample_rate_hz"])
            ch = int(row["channels"])
            dataset_group = row["dataset_group"].strip()
            parent_recording_id = row["parent_recording_id"].strip()

            if not sid or not rid:
                raise ValueError("Baseline manifest contains an empty sample_id or recording_id")
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample_id in baseline manifest: {sid}")
            seen_ids.add(sid)

            if cls_name not in class_map:
                raise AssertionError(f"Forbidden or unexpected class '{cls_name}' in baseline ({sid})")
            if sp not in VALID_SPLITS:
                raise AssertionError(f"Invalid split '{sp}' in baseline ({sid})")
            if src == "rwandan_edge_impulse" or exposure != "external":
                raise AssertionError(f"Non-external or Rwandan sample leaked into baseline: {sid} ({src}, {exposure})")
            if q_status != "ok":
                raise AssertionError(f"Non-ok quality_status '{q_status}' in baseline ({sid})")
            if dataset_group != "primary_phase4_intervals":
                raise AssertionError(f"Unexpected dataset_group '{dataset_group}' in baseline ({sid})")
            if parent_recording_id != rid:
                raise AssertionError(
                    f"Parent recording mismatch for {sid}: {parent_recording_id} != {rid}"
                )
            if row["verification_status"].strip() != "machine_generated_unverified":
                raise AssertionError(f"Unexpected verification_status in baseline ({sid})")
            if not _read_manifest_bool(row["is_machine_generated"], "is_machine_generated", sid):
                raise AssertionError(f"Non-machine-generated sample in baseline ({sid})")
            if _read_manifest_bool(row["is_human_verified"], "is_human_verified", sid):
                raise AssertionError(f"Human-verified sample is outside the Phase 6A baseline ({sid})")
            if n_samp != expected_samples or sr != expected_sample_rate_hz or ch != expected_channels:
                raise AssertionError(
                    f"Audio dimension mismatch in baseline ({sid}): {n_samp}@{sr}Hz ch={ch}"
                )

            wav_path = _resolve_wav_path(phase5_run_dir, row["extracted_path"], sid)
            _verify_wav_file(
                wav_path,
                row["file_checksum"],
                sid,
                expected_sample_rate_hz,
                expected_samples,
                expected_channels,
            )

            rec_splits[rid].add(sp)
            by_split[sp].append(
                BaselineSample(
                    sample_id=sid,
                    recording_id=rid,
                    assigned_class=cls_name,
                    label_idx=class_map[cls_name],
                    split=sp,
                    wav_path=wav_path,
                    source=src,
                    model_exposure=exposure,
                    sample_count=n_samp,
                    sample_rate_hz=sr,
                    channels=ch,
                )
            )

    leaks = {rid: sorted(sps) for rid, sps in rec_splits.items() if len(sps) > 1}
    if leaks:
        raise AssertionError(f"Recording-level split leakage in baseline manifest: {leaks}")

    if strict_baseline:
        if tuple(allowed_classes) != CLASSES:
            raise ValueError("Strict Phase 6A validation requires the canonical four-class taxonomy")
        _validate_strict_baseline_counts(by_split)

    return by_split


class CachedLogMelDataset(Dataset):
    """Lazy-loading PyTorch Dataset reading precomputed per-sample .npy log-Mel spectrograms."""

    def __init__(
        self,
        samples: Sequence[BaselineSample],
        feature_paths: Dict[str, str],
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        expected_shape: Tuple[int, int] = (64, 151),
    ) -> None:
        self.samples = list(samples)
        self.feature_paths = feature_paths
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None
        self.expected_shape = expected_shape

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        feature_path = self.feature_paths[sample.sample_id]
        feat = validate_feature_array(
            np.load(feature_path, allow_pickle=False),
            self.expected_shape,
            feature_path,
        )
        if self.mean is not None and self.std is not None:
            feat = (feat - self.mean) / self.std
        # Shape: (1, n_mels, n_frames)
        tensor = torch.from_numpy(feat).unsqueeze(0)
        return tensor, sample.label_idx
