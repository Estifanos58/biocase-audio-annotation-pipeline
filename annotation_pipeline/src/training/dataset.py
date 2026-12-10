"""Dataset loading, strict restriction enforcement, and lazy PyTorch Dataset."""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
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
    verify_wav_exists: bool = True,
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
            if n_samp != expected_samples or sr != expected_sample_rate_hz or ch != expected_channels:
                raise AssertionError(
                    f"Audio dimension mismatch in baseline ({sid}): {n_samp}@{sr}Hz ch={ch}"
                )

            wav_path = os.path.normpath(os.path.join(phase5_run_dir, row["extracted_path"].strip().replace("/", os.sep)))
            if verify_wav_exists and not os.path.exists(wav_path):
                raise FileNotFoundError(f"Missing baseline WAV file for {sid}: {wav_path}")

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

    return by_split


class CachedLogMelDataset(Dataset):
    """Lazy-loading PyTorch Dataset reading precomputed per-sample .npy log-Mel spectrograms."""

    def __init__(
        self,
        samples: Sequence[BaselineSample],
        feature_paths: Dict[str, str],
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
    ) -> None:
        self.samples = list(samples)
        self.feature_paths = feature_paths
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        feat = np.load(self.feature_paths[sample.sample_id]).astype(np.float32, copy=False)
        if self.mean is not None and self.std is not None:
            feat = (feat - self.mean) / self.std
        # Shape: (1, n_mels, n_frames)
        tensor = torch.from_numpy(feat).unsqueeze(0)
        return tensor, sample.label_idx
