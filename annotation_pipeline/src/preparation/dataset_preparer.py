"""Phase 5: Reproducible Audio Dataset Preparation and Export.

Extracts validated audio intervals from the audited Phase 4 manifests and
separate Rwandan clip-level supplementary manifests, enforces all Phase 4.5
exclusions, and exports organized WAV datasets with complete provenance,
checksums, summary JSON, and Markdown preparation report.

This stage performs dataset preparation only: no model training, no new
inference, no annotation rule modification, and no threshold tuning.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import logging
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from annotation_pipeline.src.inventory.manifest_loader import (
    NOMINAL_DURATION_TOLERANCE_SEC,
    ManifestLoader,
    RecordingRecord,
)

logger = logging.getLogger(__name__)

PRIMARY_BIRD_CLASSES: Tuple[str, ...] = (
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
)

EXPECTED_PRIMARY_TOTAL: int = 7892
EXPECTED_PRIMARY_CLASS_COUNTS: Dict[str, int] = {
    "red_billed_quelea": 469,
    "village_weaver": 851,
    "common_bulbul": 2452,
    "non_target_bird": 4120,
}
EXPECTED_ENVIRONMENT_TOTAL: int = 1
EXPECTED_RWANDAN_APPROVED_RECORDINGS: int = 397
EXPECTED_RWANDAN_APPROVED_WINDOWS: int = 794
EXPECTED_RWANDAN_UNREPRESENTED_WINDOWS: int = 750
EXPECTED_RWANDAN_SIBLING_WINDOWS: int = 19

VALID_SPLITS: Set[str] = {"train", "val", "test"}

SAMPLE_MANIFEST_COLUMNS: List[str] = [
    "recording_id",
    "sample_id",
    "dataset_group",
    "source_path",
    "extracted_path",
    "start_sec",
    "end_sec",
    "duration_sec",
    "sample_count",
    "sample_rate_hz",
    "channels",
    "assigned_class",
    "split",
    "source",
    "label_provenance",
    "model_exposure",
    "quality_status",
    "verification_status",
    "parent_recording_id",
    "file_checksum",
    "annotation_origin",
    "is_machine_generated",
    "is_human_verified",
    "source_sample_rate_hz",
    "source_channels",
    "source_format",
    "in_phase4",
    "has_phase4_sibling_windows",
]

EXCLUSION_MANIFEST_COLUMNS: List[str] = [
    "exclusion_level",
    "recording_id",
    "sample_id",
    "source",
    "model_exposure",
    "exclusion_category",
    "exclusion_reason",
    "provenance_source",
]


@dataclass(frozen=True)
class AudioPreprocessingConfig:
    """Canonical audio export configuration."""

    target_sample_rate_hz: int = 32000
    target_channels: int = 1
    output_format: str = "wav"
    subtype: str = "PCM_16"
    resampling_method: str = "scipy_resample_poly"
    duration_tolerance_sec: float = NOMINAL_DURATION_TOLERANCE_SEC
    min_duration_sec: float = 0.50

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Phase5PreparationConfig:
    """Paths and deterministic settings for Phase 5 preparation."""

    project_root: str = "."
    phase4_run_dir: str = "annotation_pipeline/runs/run_full_production_002_repaired"
    master_manifest_path: str = "reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv"
    rwandan_window_manifest_path: str = "rwandan_training_window_manifest.csv"
    source_inventory_path: str = "source_labeled_audio_inventory.csv"
    excluded_recovery_audit_path: str = "excluded_interval_recovery_audit.csv"
    output_dir: Optional[str] = None
    rwandan_split_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    reconcile_expected_counts: bool = True
    audio: AudioPreprocessingConfig = field(default_factory=AudioPreprocessingConfig)


def _resolve_path(project_root: str, path: str) -> str:
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(project_root, path))


def _read_required_csv(path: str, required_cols: Set[str], label: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required {label} manifest not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = required_cols - fieldnames
        if missing:
            raise ValueError(
                f"Invalid {label} manifest {path}: missing required columns {sorted(missing)}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"Invalid {label} manifest {path}: contains zero rows")
    return rows


def _write_csv(path: str, fieldnames: List[str], rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_float(val: Any, name: str) -> float:
    if val is None or str(val).strip() == "":
        raise ValueError(f"Missing numeric value for '{name}'")
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite numeric value '{val}' for '{name}'")
    return parsed


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def next_non_overwriting_run_dir(runs_root: str, prefix: str = "run_phase5_dataset_preparation") -> str:
    """Returns the next available non-overwriting run directory path."""
    os.makedirs(runs_root, exist_ok=True)
    idx = 1
    while True:
        candidate = os.path.join(runs_root, f"{prefix}_{idx:03d}")
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def load_mono_source_audio(
    audio_path: str,
    cfg: AudioPreprocessingConfig,
) -> Tuple[np.ndarray, int, int]:
    """Loads an audio file, validates integrity, and downmixes to mono at source sample rate.

    Returns:
        (mono_float32_audio, source_sample_rate_hz, source_channels)
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Source audio file does not exist: {audio_path}")

    try:
        data, src_sr = sf.read(audio_path, dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode audio file '{audio_path}': {exc}") from exc

    if data.size == 0 or data.shape[0] == 0:
        raise ValueError(f"Decoded audio is empty: {audio_path}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Decoded audio contains non-finite samples: {audio_path}")

    src_channels = int(data.shape[1])
    if cfg.target_channels == 1:
        mono = data[:, 0] if src_channels == 1 else np.mean(data, axis=1, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported target_channels={cfg.target_channels}; only mono (1) is supported")

    if src_sr <= 0:
        raise ValueError(f"Invalid source sample rate {src_sr} for {audio_path}")

    return mono, int(src_sr), src_channels


def resample_audio_clip(
    mono: np.ndarray,
    src_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resamples a mono float32 clip from src_sr to target_sr and clips to [-1.0, 1.0]."""
    if src_sr != target_sr:
        g = math.gcd(src_sr, target_sr)
        up = target_sr // g
        down = src_sr // g
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)
    return np.clip(mono, -1.0, 1.0)


def slice_exact_interval(
    audio: np.ndarray,
    src_sr: int,
    start_sec: float,
    end_sec: float,
    cfg: AudioPreprocessingConfig,
    recording_id: str,
) -> np.ndarray:
    """Slices exact [start_sec, end_sec] samples at src_sr and resamples to target_sr."""
    if start_sec < 0.0:
        raise ValueError(f"{recording_id}: negative interval start {start_sec}")
    if end_sec <= start_sec:
        raise ValueError(f"{recording_id}: interval end {end_sec} <= start {start_sec}")

    dur = end_sec - start_sec
    if dur + 1e-6 < cfg.min_duration_sec:
        raise ValueError(
            f"{recording_id}: interval duration {dur:.4f}s < min_duration_sec {cfg.min_duration_sec:.4f}s"
        )

    actual_dur = len(audio) / float(src_sr)
    if end_sec - actual_dur > cfg.duration_tolerance_sec:
        raise ValueError(
            f"{recording_id}: interval end {end_sec:.6f}s exceeds decoded audio duration "
            f"{actual_dur:.6f}s beyond tolerance {cfg.duration_tolerance_sec:.6f}s"
        )

    start_idx = int(round(start_sec * src_sr))
    end_idx = min(int(round(end_sec * src_sr)), len(audio))
    if end_idx <= start_idx:
        raise ValueError(f"{recording_id}: empty sample slice [{start_idx}:{end_idx}]")

    clip = audio[start_idx:end_idx]
    return resample_audio_clip(clip, src_sr, cfg.target_sample_rate_hz)


def export_wav_and_verify(
    samples: np.ndarray,
    out_path: str,
    cfg: AudioPreprocessingConfig,
    expected_duration_sec: float,
) -> Tuple[int, float, str]:
    """Writes a WAV file, verifies sample count and duration, and returns (samples, dur, sha256)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, samples, cfg.target_sample_rate_hz, subtype=cfg.subtype, format="WAV")

    info = sf.info(out_path)
    if info.samplerate != cfg.target_sample_rate_hz:
        raise AssertionError(
            f"Exported sample rate mismatch for {out_path}: {info.samplerate} != {cfg.target_sample_rate_hz}"
        )
    if info.channels != cfg.target_channels:
        raise AssertionError(
            f"Exported channel mismatch for {out_path}: {info.channels} != {cfg.target_channels}"
        )
    if info.frames != len(samples):
        raise AssertionError(
            f"Exported frame count mismatch for {out_path}: {info.frames} != {len(samples)}"
        )

    actual_dur = info.frames / float(info.samplerate)
    if abs(actual_dur - expected_duration_sec) > cfg.duration_tolerance_sec:
        raise AssertionError(
            f"Exported duration mismatch for {out_path}: {actual_dur:.6f}s vs expected {expected_duration_sec:.6f}s"
        )

    checksum = _sha256_file(out_path)
    return int(info.frames), round(actual_dur, 6), checksum


def assign_deterministic_grouped_splits(
    recording_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """Assigns recording IDs deterministically to train/val/test preserving ratios."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")
    unique_ids = sorted(set(recording_ids))
    n = len(unique_ids)
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)
    n_test = n - n_train - n_val
    if n > 0 and n_test < 0:
        n_train = max(0, n_train + n_test)
        n_test = n - n_train - n_val

    assignments: Dict[str, str] = {}
    for idx, rid in enumerate(unique_ids):
        if idx < n_train:
            assignments[rid] = "train"
        elif idx < n_train + n_val:
            assignments[rid] = "val"
        else:
            assignments[rid] = "test"
    return assignments


class DatasetPreparer:
    """Orchestrates Phase 5 audio extraction, validation, exclusion enforcement, and export."""

    def __init__(self, config: Phase5PreparationConfig) -> None:
        self.cfg = config
        self.project_root = os.path.abspath(config.project_root)

    def _resolve_output_dir(self) -> str:
        if self.cfg.output_dir:
            out_dir = _resolve_path(self.project_root, self.cfg.output_dir)
            if os.path.exists(out_dir) and os.listdir(out_dir):
                raise FileExistsError(
                    f"Output directory already exists and is non-empty (non-overwriting policy): {out_dir}"
                )
            return out_dir
        runs_root = _resolve_path(self.project_root, "annotation_pipeline/runs")
        return next_non_overwriting_run_dir(runs_root)

    def _load_master_records(self) -> Dict[str, RecordingRecord]:
        master_path = _resolve_path(self.project_root, self.cfg.master_manifest_path)
        loader = ManifestLoader(manifest_path=master_path, project_root=self.project_root)
        records = loader.load()
        by_id: Dict[str, RecordingRecord] = {}
        for rec in records:
            if rec.recording_id in by_id:
                raise ValueError(f"Duplicate recording_id in master manifest: {rec.recording_id}")
            by_id[rec.recording_id] = rec
        return by_id

    def _build_exclusion_manifest(
        self,
        pseudo_dir: str,
        source_inv_rows: List[Dict[str, str]],
        protected_rows: List[Dict[str, str]],
        decisions_rows: List[Dict[str, str]],
        excluded_audit_rows: Optional[List[Dict[str, str]]],
    ) -> Tuple[List[Dict[str, Any]], Set[str], Set[str], Set[str], Dict[str, int]]:
        """Builds the complete exclusion manifest and returns protected/excluded ID sets."""
        exclusions: List[Dict[str, Any]] = []
        protected_rec_ids: Set[str] = set()
        excluded_rec_ids: Set[str] = set()
        excluded_sample_ids: Set[str] = set()
        category_counts: Counter = Counter()

        # 1. Recording-level exclusions from source_labeled_audio_inventory.csv
        for r in source_inv_rows:
            rid = r["recording_id"].strip()
            assess = r.get("recovery_assessment", "").strip()
            is_dup = _parse_bool(r.get("is_duplicate_copy", False))
            is_ovlp = _parse_bool(r.get("is_held_out_overlap_flagged", False))

            cat: Optional[str] = None
            reason = ""
            if assess == "must_exclude_protected_held_out":
                cat = "protected_held_out_recording"
                reason = "Rwandan testing recording protected from training"
                protected_rec_ids.add(rid)
            elif is_ovlp or assess == "quarantine_held_out_overlap_review":
                cat = "held_out_overlap_quarantined_recording"
                reason = "Quarantined due to held-out overlap"
            elif is_dup or assess == "must_exclude_duplicate_copy":
                cat = "duplicate_recording"
                reason = "Decoded audio duplicate copy"
            elif assess == "source_labeled_requires_quality_review":
                cat = "rwandan_quality_review_recording"
                reason = f"Audio quality status requires review ({r.get('quality_issue_flags', '')})"
            elif assess == "unverified_aviary_level_only":
                cat = "unverified_biodcase_recording"
                reason = "Unverified BioDCASE aviary-level metadata only"

            if cat:
                excluded_rec_ids.add(rid)
                category_counts[cat] += 1
                exclusions.append({
                    "exclusion_level": "recording",
                    "recording_id": rid,
                    "sample_id": "",
                    "source": r.get("source", "").strip(),
                    "model_exposure": r.get("model_exposure", "").strip(),
                    "exclusion_category": cat,
                    "exclusion_reason": reason,
                    "provenance_source": "source_labeled_audio_inventory.csv",
                })

        # 2. Protected held-out intervals (490)
        for r in protected_rows:
            rid = r["recording_id"].strip()
            cid = r["comparison_id"].strip()
            protected_rec_ids.add(rid)
            excluded_rec_ids.add(rid)
            excluded_sample_ids.add(cid)
            category_counts["protected_held_out_interval"] += 1
            exclusions.append({
                "exclusion_level": "interval",
                "recording_id": rid,
                "sample_id": cid,
                "source": r.get("source", "").strip(),
                "model_exposure": r.get("model_exposure", "").strip(),
                "exclusion_category": "protected_held_out_interval",
                "exclusion_reason": "Protected held-out test interval",
                "provenance_source": "protected_held_out.csv",
            })

        # 3. Excluded Phase 2 intervals (dual-agreement candidates, single-model-only, etc.)
        if excluded_audit_rows is not None:
            for r in excluded_audit_rows:
                rid = r["recording_id"].strip()
                cid = r["comparison_id"].strip()
                tier = r.get("recovery_tier", "").strip()
                src = r.get("source", "").strip()
                if tier == "candidate_external_dual_agreement_requires_validation":
                    cat = "external_dual_agreement_candidate_xeno_or_nontarget"
                elif tier == "unverified_external_dual_agreement_candidate":
                    cat = "external_dual_agreement_candidate_biodcase"
                elif tier == "excluded_single_model_rwandan_only":
                    cat = "single_model_only_rwandan_candidate"
                elif tier in {
                    "must_exclude_protected_held_out",
                    "quarantine_held_out_overlap_review",
                    "must_exclude_duplicate_copy",
                }:
                    cat = f"phase2_{tier}"
                else:
                    cat = f"phase2_{tier or 'excluded'}"
                excluded_sample_ids.add(cid)
                category_counts[cat] += 1
                exclusions.append({
                    "exclusion_level": "interval",
                    "recording_id": rid,
                    "sample_id": cid,
                    "source": src,
                    "model_exposure": r.get("model_exposure", "").strip(),
                    "exclusion_category": cat,
                    "exclusion_reason": r.get("exclusion_reason", "").strip() or tier,
                    "provenance_source": "excluded_interval_recovery_audit.csv",
                })

        # 4. Phase 3 candidate / unlabeled decisions
        for r in decisions_rows:
            tier = r.get("label_tier", "").strip()
            if tier in {"candidate", "unlabeled"}:
                rid = r["recording_id"].strip()
                cid = r["comparison_id"].strip()
                cat = f"phase3_{tier}"
                excluded_sample_ids.add(cid)
                category_counts[cat] += 1
                exclusions.append({
                    "exclusion_level": "interval",
                    "recording_id": rid,
                    "sample_id": cid,
                    "source": r.get("source", "").strip(),
                    "model_exposure": r.get("model_exposure", "").strip(),
                    "exclusion_category": cat,
                    "exclusion_reason": r.get("decision_rule", "").strip() or f"Phase 3 {tier}",
                    "provenance_source": "pseudo_label_decisions.csv",
                })

        return exclusions, protected_rec_ids, excluded_rec_ids, excluded_sample_ids, dict(sorted(category_counts.items()))

    def prepare(self) -> Dict[str, Any]:
        """Executes the full Phase 5 dataset preparation and export."""
        phase4_pseudo_dir = _resolve_path(
            self.project_root,
            os.path.join(self.cfg.phase4_run_dir, "final", "pseudo_labeling"),
        )

        # Fail-closed check on summary JSON
        summary_json_path = os.path.join(phase4_pseudo_dir, "pseudo_label_summary.json")
        if not os.path.exists(summary_json_path):
            raise FileNotFoundError(f"Required pseudo_label_summary.json not found: {summary_json_path}")
        with open(summary_json_path, "r", encoding="utf-8") as f:
            phase4_summary = json.load(f)

        # Load authoritative master manifest
        master_records = self._load_master_records()

        # Load Phase 4 manifests
        training_rows = _read_required_csv(
            os.path.join(phase4_pseudo_dir, "training_annotations.csv"),
            {"recording_id", "comparison_id", "interval_start_sec", "interval_end_sec", "assigned_class", "label_provenance"},
            "training_annotations",
        )
        interval_split_rows = _read_required_csv(
            os.path.join(phase4_pseudo_dir, "interval_split_manifest.csv"),
            {"recording_id", "comparison_id", "interval_start_sec", "interval_end_sec", "assigned_class", "split"},
            "interval_split_manifest",
        )
        recording_split_rows = _read_required_csv(
            os.path.join(phase4_pseudo_dir, "recording_split_manifest.csv"),
            {"recording_id", "split", "primary_stratum_class", "interval_count"},
            "recording_split_manifest",
        )
        protected_rows = _read_required_csv(
            os.path.join(phase4_pseudo_dir, "protected_held_out.csv"),
            {"recording_id", "comparison_id", "model_exposure"},
            "protected_held_out",
        )
        decisions_rows = _read_required_csv(
            os.path.join(phase4_pseudo_dir, "pseudo_label_decisions.csv"),
            {"recording_id", "comparison_id", "label_tier"},
            "pseudo_label_decisions",
        )

        # Load Phase 4.5 / source inventory manifests
        rw_window_rows = _read_required_csv(
            _resolve_path(self.project_root, self.cfg.rwandan_window_manifest_path),
            {
                "recording_id",
                "interval_start_sec",
                "interval_end_sec",
                "recovery_status",
                "required_split",
                "is_sibling_of_phase4_recording",
                "in_phase4",
                "safe_for_new_addition",
            },
            "rwandan_training_window_manifest",
        )
        source_inv_rows = _read_required_csv(
            _resolve_path(self.project_root, self.cfg.source_inventory_path),
            {"recording_id", "recovery_assessment", "is_duplicate_copy", "is_held_out_overlap_flagged"},
            "source_labeled_audio_inventory",
        )

        excluded_audit_path = _resolve_path(self.project_root, self.cfg.excluded_recovery_audit_path)
        excluded_audit_rows = None
        if os.path.exists(excluded_audit_path):
            excluded_audit_rows = _read_required_csv(
                excluded_audit_path,
                {"recording_id", "comparison_id", "recovery_tier"},
                "excluded_interval_recovery_audit",
            )

        # Build exclusion manifest and forbidden ID sets
        exclusions, protected_rec_ids, excluded_rec_ids, excluded_sample_ids, exclusion_counts = self._build_exclusion_manifest(
            phase4_pseudo_dir,
            source_inv_rows,
            protected_rows,
            decisions_rows,
            excluded_audit_rows,
        )

        # Index training_annotations by comparison_id and recording_split_manifest by recording_id
        ta_by_cid = {r["comparison_id"].strip(): r for r in training_rows}
        rec_split_map = {r["recording_id"].strip(): r["split"].strip() for r in recording_split_rows}

        # Reconcile Phase 4 interval counts (all 7,892 bird + 1 env) and enforce Section 4 exclusions
        reconciled_bird_intervals: List[Dict[str, str]] = []
        bird_intervals: List[Dict[str, str]] = []
        excluded_from_primary_rows: List[Dict[str, str]] = []
        env_intervals: List[Dict[str, str]] = []
        seen_cids: Set[str] = set()
        for r in interval_split_rows:
            cid = r["comparison_id"].strip()
            if cid in seen_cids:
                raise ValueError(f"Duplicate comparison_id in interval_split_manifest: {cid}")
            seen_cids.add(cid)

            rid = r["recording_id"].strip()
            cls_name = r["assigned_class"].strip()
            sp = r["split"].strip()

            if rid in protected_rec_ids or cid in excluded_sample_ids:
                raise AssertionError(f"Protected or excluded interval {cid} ({rid}) leaked into Phase 4 interval_split_manifest")

            if cls_name == "environment_sounds":
                if sp != "excluded_environment":
                    raise ValueError(f"environment_sounds interval {cid} has unexpected split '{sp}'")
                env_intervals.append(r)
            elif cls_name in PRIMARY_BIRD_CLASSES:
                if sp not in VALID_SPLITS:
                    raise ValueError(f"Bird interval {cid} has invalid split '{sp}'")
                if rec_split_map.get(rid) != sp:
                    raise AssertionError(
                        f"Split mismatch for {cid} ({rid}): interval split '{sp}' != recording split '{rec_split_map.get(rid)}'"
                    )
                reconciled_bird_intervals.append(r)
                if rid in excluded_rec_ids:
                    excluded_from_primary_rows.append(r)
                    exclusions.append({
                        "exclusion_level": "interval",
                        "recording_id": rid,
                        "sample_id": cid,
                        "source": r.get("source", "").strip(),
                        "model_exposure": r.get("model_exposure", "").strip(),
                        "exclusion_category": "phase4_interval_excluded_by_phase4_5_policy",
                        "exclusion_reason": "Recording flagged in Phase 4.5 (duplicate, overlap quarantine, quality review, or unverified BioDCASE)",
                        "provenance_source": "interval_split_manifest.csv",
                    })
                    exclusion_counts["phase4_interval_excluded_by_phase4_5_policy"] = (
                        exclusion_counts.get("phase4_interval_excluded_by_phase4_5_policy", 0) + 1
                    )
                else:
                    bird_intervals.append(r)
            else:
                raise ValueError(f"Unexpected assigned_class '{cls_name}' in interval_split_manifest")

        if self.cfg.reconcile_expected_counts:
            if len(reconciled_bird_intervals) != EXPECTED_PRIMARY_TOTAL:
                raise AssertionError(
                    f"Expected {EXPECTED_PRIMARY_TOTAL} bird intervals, found {len(reconciled_bird_intervals)}"
                )
            cls_counts = Counter(r["assigned_class"].strip() for r in reconciled_bird_intervals)
            for cls_name, expected_cnt in EXPECTED_PRIMARY_CLASS_COUNTS.items():
                if cls_counts[cls_name] != expected_cnt:
                    raise AssertionError(
                        f"Class count mismatch for {cls_name}: {cls_counts[cls_name]} != {expected_cnt}"
                    )
            if len(env_intervals) != EXPECTED_ENVIRONMENT_TOTAL:
                raise AssertionError(
                    f"Expected {EXPECTED_ENVIRONMENT_TOTAL} environment_sounds interval, found {len(env_intervals)}"
                )

        # Single-recording cache (manifests are sorted by recording_id) to keep memory low
        out_dir = self._resolve_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        cached_rid: Optional[str] = None
        cached_audio: Optional[Tuple[np.ndarray, int, int]] = None
        verified_source_rids: Set[str] = set()

        def _get_audio(rid: str) -> Tuple[np.ndarray, int, int, RecordingRecord]:
            nonlocal cached_rid, cached_audio
            if rid not in master_records:
                raise KeyError(f"Recording '{rid}' missing from authoritative master manifest")
            rec = master_records[rid]
            if rid not in verified_source_rids:
                if not os.path.exists(rec.absolute_file_path):
                    raise FileNotFoundError(f"Source audio file does not exist: {rec.absolute_file_path}")
                expected_sha = (rec.sha256 or "").strip().lower()
                if not expected_sha:
                    raise ValueError(f"Recording '{rid}' missing authoritative sha256 in master manifest")
                actual_sha = _sha256_file(rec.absolute_file_path).lower()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Source SHA-256 mismatch for '{rid}' ({rec.absolute_file_path}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                verified_source_rids.add(rid)
            if cached_rid != rid or cached_audio is None:
                cached_audio = load_mono_source_audio(rec.absolute_file_path, self.cfg.audio)
                cached_rid = rid
            mono, src_sr, src_ch = cached_audio
            return mono, src_sr, src_ch, rec

        primary_manifest_rows: List[Dict[str, Any]] = []
        env_manifest_rows: List[Dict[str, Any]] = []

        # Extract primary Phase 4 bird intervals and separate environment interval
        for group_name, rows_to_export, target_list in (
            ("primary_phase4_intervals", sorted(bird_intervals, key=lambda x: (x["recording_id"], float(x["interval_start_sec"]))), primary_manifest_rows),
            ("environment_sounds_held_separate", env_intervals, env_manifest_rows),
        ):
            total_grp = len(rows_to_export)
            for idx_row, r in enumerate(rows_to_export, start=1):
                rid = r["recording_id"].strip()
                cid = r["comparison_id"].strip()
                start_s = _parse_float(r["interval_start_sec"], "interval_start_sec")
                end_s = _parse_float(r["interval_end_sec"], "interval_end_sec")
                cls_name = r["assigned_class"].strip()
                sp = r["split"].strip()

                mono, src_sr, src_ch, rec = _get_audio(rid)
                ta_row = ta_by_cid.get(cid)
                if ta_row is None:
                    raise KeyError(f"comparison_id '{cid}' missing from training_annotations.csv")

                sliced = slice_exact_interval(mono, src_sr, start_s, end_s, self.cfg.audio, rid)
                rel_out = f"audio/{group_name}/{sp}/{cls_name}/{cid}.wav"
                abs_out = os.path.join(out_dir, rel_out.replace("/", os.sep))
                sample_cnt, actual_dur, checksum = export_wav_and_verify(
                    sliced, abs_out, self.cfg.audio, end_s - start_s
                )
                if idx_row % 1000 == 0 or idx_row == total_grp:
                    logger.info("%s: exported %d / %d samples", group_name, idx_row, total_grp)

                target_list.append({
                    "recording_id": rid,
                    "sample_id": cid,
                    "dataset_group": group_name,
                    "source_path": rec.file_path,
                    "extracted_path": rel_out,
                    "start_sec": round(start_s, 6),
                    "end_sec": round(end_s, 6),
                    "duration_sec": actual_dur,
                    "sample_count": sample_cnt,
                    "sample_rate_hz": self.cfg.audio.target_sample_rate_hz,
                    "channels": self.cfg.audio.target_channels,
                    "assigned_class": cls_name,
                    "split": sp,
                    "source": rec.source,
                    "label_provenance": ta_row.get("label_provenance", "").strip(),
                    "model_exposure": rec.model_exposure,
                    "quality_status": rec.quality_quality_status or "unknown",
                    "verification_status": "machine_generated_unverified",
                    "parent_recording_id": rid,
                    "file_checksum": checksum,
                    "annotation_origin": r.get("annotation_origin", "").strip(),
                    "is_machine_generated": _parse_bool(r.get("is_machine_generated", True)),
                    "is_human_verified": _parse_bool(r.get("is_human_verified", False)),
                    "source_sample_rate_hz": src_sr,
                    "source_channels": src_ch,
                    "source_format": rec.audio_format,
                    "in_phase4": True,
                    "has_phase4_sibling_windows": False,
                })

        # Prepare Rwandan supplementary clip-level weak-label dataset separately
        rw_by_rec: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in rw_window_rows:
            rid = r["recording_id"].strip()
            if rid in excluded_rec_ids:
                raise AssertionError(f"Excluded recording_id {rid} leaked into rwandan_training_window_manifest.csv")
            rw_by_rec[rid].append(r)

        if self.cfg.reconcile_expected_counts:
            if len(rw_by_rec) != EXPECTED_RWANDAN_APPROVED_RECORDINGS:
                raise AssertionError(
                    f"Expected {EXPECTED_RWANDAN_APPROVED_RECORDINGS} Rwandan recordings, found {len(rw_by_rec)}"
                )
            if len(rw_window_rows) != EXPECTED_RWANDAN_APPROVED_WINDOWS:
                raise AssertionError(
                    f"Expected {EXPECTED_RWANDAN_APPROVED_WINDOWS} Rwandan windows, found {len(rw_window_rows)}"
                )

        # Determine split per Rwandan parent recording:
        # - Recordings already represented in Phase 4 inherit their Phase 4 split.
        # - Previously unrepresented recordings receive deterministic grouped split (70/15/15, seed=42).
        unrepresented_rids: List[str] = []
        rw_parent_splits: Dict[str, str] = {}
        rw_parent_flags: Dict[str, Tuple[bool, bool]] = {}

        for rid, win_rows in sorted(rw_by_rec.items()):
            in_p4_any = any(_parse_bool(w["in_phase4"]) for w in win_rows)
            sib_any = any(_parse_bool(w["is_sibling_of_phase4_recording"]) for w in win_rows)
            rw_parent_flags[rid] = (in_p4_any, sib_any)
            if rid in rec_split_map:
                p4_sp = rec_split_map[rid]
                for w in win_rows:
                    req = w["required_split"].strip()
                    if req in VALID_SPLITS and req != p4_sp:
                        raise AssertionError(
                            f"Rwandan recording {rid} required_split '{req}' != Phase 4 split '{p4_sp}'"
                        )
                rw_parent_splits[rid] = p4_sp
            else:
                if in_p4_any or sib_any:
                    raise AssertionError(
                        f"Rwandan recording {rid} marked in_phase4/sibling but missing from recording_split_manifest"
                    )
                unrepresented_rids.append(rid)

        unrep_splits = assign_deterministic_grouped_splits(
            unrepresented_rids,
            train_ratio=self.cfg.train_ratio,
            val_ratio=self.cfg.val_ratio,
            test_ratio=self.cfg.test_ratio,
            seed=self.cfg.rwandan_split_seed,
        )
        rw_parent_splits.update(unrep_splits)

        rwandan_clip_manifest_rows: List[Dict[str, Any]] = []
        for rid in sorted(rw_by_rec.keys()):
            sp = rw_parent_splits[rid]
            in_p4_any, sib_any = rw_parent_flags[rid]
            mono, src_sr, src_ch, rec = _get_audio(rid)
            if rec.effective_duration_sec <= 0.0:
                raise ValueError(
                    f"Rwandan recording '{rid}' has invalid effective_duration_sec={rec.effective_duration_sec}"
                )
            clip_dur = rec.effective_duration_sec
            clip_audio = slice_exact_interval(mono, src_sr, 0.0, clip_dur, self.cfg.audio, rid)
            sample_id = f"{rid}_clip"
            rel_out = f"audio/rwandan_supplementary_clip_level/{sp}/red_billed_quelea/{sample_id}.wav"
            abs_out = os.path.join(out_dir, rel_out.replace("/", os.sep))
            sample_cnt, actual_dur, checksum = export_wav_and_verify(
                clip_audio, abs_out, self.cfg.audio, clip_dur
            )
            rwandan_clip_manifest_rows.append({
                "recording_id": rid,
                "sample_id": sample_id,
                "dataset_group": "rwandan_supplementary_clip_level",
                "source_path": rec.file_path,
                "extracted_path": rel_out,
                "start_sec": 0.0,
                "end_sec": actual_dur,
                "duration_sec": actual_dur,
                "sample_count": sample_cnt,
                "sample_rate_hz": self.cfg.audio.target_sample_rate_hz,
                "channels": self.cfg.audio.target_channels,
                "assigned_class": "red_billed_quelea",
                "split": sp,
                "source": rec.source,
                "label_provenance": "rwandan_source_label_clip_level_only",
                "model_exposure": rec.model_exposure,
                "quality_status": rec.quality_quality_status or "ok",
                "verification_status": "clip_level_source_label_only_unverified_at_interval",
                "parent_recording_id": rid,
                "file_checksum": checksum,
                "annotation_origin": "rwandan_source_clip_label",
                "is_machine_generated": False,
                "is_human_verified": False,
                "source_sample_rate_hz": src_sr,
                "source_channels": src_ch,
                "source_format": rec.audio_format,
                "in_phase4": in_p4_any,
                "has_phase4_sibling_windows": sib_any,
            })

        # Preserve 1.5s derived-window manifest for traceability (not verified interval ground truth)
        rw_traceability_rows: List[Dict[str, Any]] = []
        sibling_count = 0
        unrep_win_count = 0
        for r in rw_window_rows:
            rid = r["recording_id"].strip()
            assigned_sp = rw_parent_splits[rid]
            is_sib = _parse_bool(r["is_sibling_of_phase4_recording"])
            if is_sib:
                sibling_count += 1
            if r["recovery_status"].strip() == "new_unrepresented_recording_requires_grouped_split":
                unrep_win_count += 1
            start_w = _parse_float(r["interval_start_sec"], "interval_start_sec")
            end_w = _parse_float(r["interval_end_sec"], "interval_end_sec")
            win_id = r.get("comparison_id", "").strip() or f"{rid}_{start_w:.2f}_{end_w:.2f}"
            rw_traceability_rows.append({
                "recording_id": rid,
                "window_id": win_id,
                "interval_start_sec": start_w,
                "interval_end_sec": end_w,
                "source_label": r.get("source_label", "RedBilledQuelea").strip(),
                "mapped_class": r.get("mapped_class", "red_billed_quelea").strip(),
                "recovery_status": r["recovery_status"].strip(),
                "required_split": r["required_split"].strip(),
                "assigned_recording_split": assigned_sp,
                "is_sibling_of_phase4_recording": is_sib,
                "in_phase4": _parse_bool(r["in_phase4"]),
                "safe_for_new_addition": _parse_bool(r["safe_for_new_addition"]),
                "label_scope": "derived_1_5s_window_traceability_only",
                "verification_status": "clip_level_source_label_only_unverified_at_interval",
            })

        if self.cfg.reconcile_expected_counts:
            if sibling_count != EXPECTED_RWANDAN_SIBLING_WINDOWS:
                raise AssertionError(
                    f"Expected {EXPECTED_RWANDAN_SIBLING_WINDOWS} sibling windows, found {sibling_count}"
                )
            if unrep_win_count != EXPECTED_RWANDAN_UNREPRESENTED_WINDOWS:
                raise AssertionError(
                    f"Expected {EXPECTED_RWANDAN_UNREPRESENTED_WINDOWS} unrepresented windows, found {unrep_win_count}"
                )

        # Verify zero recording-level split leakage in both datasets
        self._assert_no_recording_split_leakage(primary_manifest_rows, "primary_phase4_intervals")
        self._assert_no_recording_split_leakage(rwandan_clip_manifest_rows, "rwandan_supplementary_clip_level")

        # Write manifests
        manifests_dir = os.path.join(out_dir, "manifests")
        _write_csv(os.path.join(manifests_dir, "primary_sample_manifest.csv"), SAMPLE_MANIFEST_COLUMNS, primary_manifest_rows)
        _write_csv(os.path.join(manifests_dir, "environment_sample_manifest.csv"), SAMPLE_MANIFEST_COLUMNS, env_manifest_rows)
        _write_csv(os.path.join(manifests_dir, "rwandan_weak_label_sample_manifest.csv"), SAMPLE_MANIFEST_COLUMNS, rwandan_clip_manifest_rows)
        if rw_traceability_rows:
            _write_csv(
                os.path.join(manifests_dir, "rwandan_derived_windows_traceability_manifest.csv"),
                list(rw_traceability_rows[0].keys()),
                rw_traceability_rows,
            )
        _write_csv(os.path.join(manifests_dir, "exclusion_manifest.csv"), EXCLUSION_MANIFEST_COLUMNS, exclusions)

        summary = self._build_summary(
            out_dir=out_dir,
            phase4_summary=phase4_summary,
            reconciled_bird_count=len(reconciled_bird_intervals),
            excluded_from_primary_count=len(excluded_from_primary_rows),
            source_checksums_verified=len(verified_source_rids),
            primary_rows=primary_manifest_rows,
            env_rows=env_manifest_rows,
            rw_rows=rwandan_clip_manifest_rows,
            rw_trace_rows=rw_traceability_rows,
            exclusion_counts=exclusion_counts,
            total_exclusions=len(exclusions),
        )
        summary_path = os.path.join(out_dir, "preparation_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        report_path = os.path.join(out_dir, "preparation_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(self._render_markdown_report(summary))

        return summary

    @staticmethod
    def _assert_no_recording_split_leakage(rows: List[Dict[str, Any]], label: str) -> None:
        splits_by_rec: Dict[str, Set[str]] = defaultdict(set)
        for r in rows:
            splits_by_rec[r["recording_id"]].add(r["split"])
        leaks = {rid: sorted(sps) for rid, sps in splits_by_rec.items() if len(sps) > 1}
        if leaks:
            raise AssertionError(f"Recording-level split leakage in {label}: {leaks}")

    def _build_summary(
        self,
        out_dir: str,
        phase4_summary: Dict[str, Any],
        reconciled_bird_count: int,
        excluded_from_primary_count: int,
        source_checksums_verified: int,
        primary_rows: List[Dict[str, Any]],
        env_rows: List[Dict[str, Any]],
        rw_rows: List[Dict[str, Any]],
        rw_trace_rows: List[Dict[str, Any]],
        exclusion_counts: Dict[str, int],
        total_exclusions: int,
    ) -> Dict[str, Any]:
        primary_by_class = dict(sorted(Counter(r["assigned_class"] for r in primary_rows).items()))
        primary_by_split = dict(sorted(Counter(r["split"] for r in primary_rows).items()))
        primary_split_x_class: Dict[str, Dict[str, int]] = {}
        for sp in ("train", "val", "test"):
            sp_rows = [r for r in primary_rows if r["split"] == sp]
            primary_split_x_class[sp] = dict(sorted(Counter(r["assigned_class"] for r in sp_rows).items()))

        rw_by_split = dict(sorted(Counter(r["split"] for r in rw_rows).items()))
        rw_new_by_split = dict(
            sorted(Counter(r["split"] for r in rw_rows if not r["in_phase4"]).items())
        )
        rw_sibling_by_split = dict(
            sorted(
                Counter(
                    r["assigned_recording_split"]
                    for r in rw_trace_rows
                    if r["is_sibling_of_phase4_recording"]
                ).items()
            )
        )

        return {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "output_dir": out_dir,
            "source_phase4_run_dir": _resolve_path(self.project_root, self.cfg.phase4_run_dir),
            "source_phase4_git_commit": phase4_summary.get("git_commit", ""),
            "preprocessing": self.cfg.audio.to_dict(),
            "label_disclaimer": (
                "Labels remain machine-generated or source-provided labels, not human-verified "
                "ground truth. No model training, inference, or threshold tuning was performed."
            ),
            "source_integrity": {
                "source_checksums_verified": source_checksums_verified,
                "source_checksum_mismatches": 0,
            },
            "primary_dataset": {
                "reconciled_phase4_input_intervals": reconciled_bird_count,
                "excluded_by_phase4_5_policy": excluded_from_primary_count,
                "total_samples": len(primary_rows),
                "unique_recordings": len({r["recording_id"] for r in primary_rows}),
                "by_class": primary_by_class,
                "by_split": primary_by_split,
                "by_split_and_class": primary_split_x_class,
                "extraction_failures": 0,
            },
            "environment_sounds_held_separate": {
                "total_samples": len(env_rows),
                "sample_ids": [r["sample_id"] for r in env_rows],
            },
            "rwandan_supplementary_clip_level": {
                "total_parent_clips": len(rw_rows),
                "by_split_all_parent_clips": rw_by_split,
                "new_unrepresented_parent_clips": sum(1 for r in rw_rows if not r["in_phase4"]),
                "new_unrepresented_by_split": rw_new_by_split,
                "split_seed": self.cfg.rwandan_split_seed,
                "verification_status": "clip_level_source_label_only_unverified_at_interval",
                "derived_1_5s_windows_traceability_total": len(rw_trace_rows),
                "sibling_windows_total": sum(1 for r in rw_trace_rows if r["is_sibling_of_phase4_recording"]),
                "sibling_windows_by_split": rw_sibling_by_split,
                "extraction_failures": 0,
            },
            "exclusions": {
                "total_exclusion_records": total_exclusions,
                "by_category": exclusion_counts,
            },
        }

    @staticmethod
    def _render_markdown_report(summary: Dict[str, Any]) -> str:
        p = summary["primary_dataset"]
        rw = summary["rwandan_supplementary_clip_level"]
        prep = summary["preprocessing"]
        lines = [
            "# Phase 5 Audio Dataset Preparation Report",
            "",
            f"- **Generated (UTC):** {summary['generated_at_utc']}",
            f"- **Output Directory:** `{summary['output_dir']}`",
            f"- **Source Phase 4 Run:** `{summary['source_phase4_run_dir']}`",
            "",
            "> **Important:** " + summary["label_disclaimer"],
            "",
            "## Canonical Audio Preprocessing",
            f"- **Sample Rate:** {prep['target_sample_rate_hz']} Hz",
            f"- **Channels:** {prep['target_channels']} (mono downmix by channel averaging)",
            f"- **Format / Encoding:** {prep['output_format'].upper()} ({prep['subtype']})",
            f"- **Resampling:** `{prep['resampling_method']}`",
            f"- **Duration Handling:** Exact manifest interval boundaries preserved (no silent cropping, padding, merging, or mixing; tolerance {prep['duration_tolerance_sec']}s).",
            "",
            "## Primary Phase 4 Bird Dataset",
            f"- **Total Extracted Samples:** {p['total_samples']} across {p['unique_recordings']} unique recordings",
            f"- **Extraction Failures:** {p['extraction_failures']}",
            "",
            "### Class Counts",
        ]
        for cls_name, cnt in p["by_class"].items():
            lines.append(f"- `{cls_name}`: {cnt}")
        lines.extend(["", "### Split Distribution"])
        for sp, cnt in p["by_split"].items():
            lines.append(f"- `{sp}`: {cnt} ({p['by_split_and_class'][sp]})")

        lines.extend([
            "",
            "## Environment Sounds (Held Separate)",
            f"- **Total Samples:** {summary['environment_sounds_held_separate']['total_samples']} "
            f"({', '.join(summary['environment_sounds_held_separate']['sample_ids'])})",
            "",
            "## Rwandan Supplementary Clip-Level Weak-Label Dataset",
            f"- **Total 3-Second Parent Clips:** {rw['total_parent_clips']}",
            f"- **Verification Status:** `{rw['verification_status']}`",
            f"- **All Parent Clips by Split:** {rw['by_split_all_parent_clips']}",
            f"- **New Unrepresented Recordings ({rw['new_unrepresented_parent_clips']}, seed={rw['split_seed']}):** {rw['new_unrepresented_by_split']}",
            f"- **Derived 1.5s Traceability Windows:** {rw['derived_1_5s_windows_traceability_total']} (sibling windows: {rw['sibling_windows_total']} -> {rw['sibling_windows_by_split']})",
            "",
            "## Enforced Exclusions",
            f"- **Total Exclusion Records:** {summary['exclusions']['total_exclusion_records']}",
        ])
        for cat, cnt in summary["exclusions"]["by_category"].items():
            lines.append(f"- `{cat}`: {cnt}")
        lines.append("")
        return "\n".join(lines)
