"""Phase 6A: Training Data Readiness Audit and Baseline Dataset Preparation.

Audits Phase 5 Run 002 outputs against Phase 4/4.5 provenance and protection
manifests, verifies on-disk WAV files and SHA-256 checksums, builds the strict
5,856-sample 4-class baseline candidate manifest, records all 1,986 primary
exclusions with explicit non-overlapping reasons, keeps the 397 Rwandan 3-second
weak-label clips and the single environment_sounds sample separate, and exports a
machine-readable training data contract and Markdown readiness report.

This stage performs readiness auditing and manifest preparation only: no model
training, no inference, no threshold tuning, and no modification of Phase 2-5
artifacts.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import soundfile as sf

PRIMARY_BIRD_CLASSES: Tuple[str, ...] = (
    "common_bulbul",
    "non_target_bird",
    "red_billed_quelea",
    "village_weaver",
)
VALID_SPLITS: Tuple[str, ...] = ("train", "val", "test")

EXPECTED_PRIMARY_TOTAL: int = 7842
EXPECTED_BASELINE_TOTAL: int = 5856
EXPECTED_BASELINE_BY_SPLIT: Dict[str, int] = {"train": 4172, "val": 898, "test": 786}
EXPECTED_BASELINE_BY_CLASS: Dict[str, int] = {
    "common_bulbul": 1939,
    "non_target_bird": 2814,
    "red_billed_quelea": 398,
    "village_weaver": 705,
}
EXPECTED_EXCLUDED_PRIMARY_TOTAL: int = 1986
EXPECTED_RWANDAN_CLIPS: int = 397
EXPECTED_RWANDAN_WINDOWS: int = 794


@dataclass
class Phase6Config:
    """Configuration for Phase 6A training readiness audit and manifest export."""

    project_root: str = "."
    phase5_run_dir: str = "annotation_pipeline/runs/run_phase5_dataset_preparation_002"
    phase4_run_dir: str = "annotation_pipeline/runs/run_full_production_002_repaired"
    source_inventory_path: str = "source_labeled_audio_inventory.csv"
    rwandan_window_manifest_path: str = "rwandan_training_window_manifest.csv"
    output_dir: str = "reports/phase6_training_preparation"
    expected_sample_rate_hz: int = 32000
    expected_channels: int = 1
    expected_baseline_samples_per_clip: int = 48000
    verify_audio_files_and_checksums: bool = True
    reconcile_expected_counts: bool = True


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


def _write_csv(path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


class TrainingReadinessPreparer:
    """Audits Phase 5 Run 002 and exports Phase 6A baseline & supplementary manifests."""

    def __init__(self, config: Phase6Config) -> None:
        self.cfg = config
        self.project_root = os.path.abspath(config.project_root)

    def _verify_sample_audio(self, rows: List[Dict[str, str]], phase5_dir: str, label: str) -> int:
        verified = 0
        for r in rows:
            rel_path = r["extracted_path"].strip()
            abs_path = os.path.join(phase5_dir, rel_path.replace("/", os.sep))
            if not os.path.exists(abs_path):
                raise FileNotFoundError(f"{label} sample {r['sample_id']} missing WAV file: {abs_path}")

            info = sf.info(abs_path)
            if info.samplerate != int(r["sample_rate_hz"]):
                raise AssertionError(
                    f"{label} sample {r['sample_id']}: sample_rate {info.samplerate} != {r['sample_rate_hz']}"
                )
            if info.channels != int(r["channels"]):
                raise AssertionError(
                    f"{label} sample {r['sample_id']}: channels {info.channels} != {r['channels']}"
                )
            if info.frames != int(r["sample_count"]):
                raise AssertionError(
                    f"{label} sample {r['sample_id']}: frames {info.frames} != {r['sample_count']}"
                )

            actual_sha = _sha256_file(abs_path).lower()
            expected_sha = r["file_checksum"].strip().lower()
            if not expected_sha or actual_sha != expected_sha:
                raise AssertionError(
                    f"{label} sample {r['sample_id']}: checksum mismatch ({actual_sha} != {expected_sha})"
                )
            verified += 1
        return verified

    def run(self) -> Dict[str, Any]:
        """Executes the Phase 6A audit and generates all readiness deliverables."""
        phase5_dir = _resolve_path(self.project_root, self.cfg.phase5_run_dir)
        phase5_manifests = os.path.join(phase5_dir, "manifests")
        phase4_pseudo = _resolve_path(
            self.project_root,
            os.path.join(self.cfg.phase4_run_dir, "final", "pseudo_labeling"),
        )
        out_dir = _resolve_path(self.project_root, self.cfg.output_dir)
        os.makedirs(out_dir, exist_ok=True)

        # Load Phase 5 Run 002 manifests
        required_sample_cols = {
            "recording_id",
            "sample_id",
            "extracted_path",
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
        }
        primary_rows = _read_required_csv(
            os.path.join(phase5_manifests, "primary_sample_manifest.csv"),
            required_sample_cols,
            "primary_sample_manifest",
        )
        env_rows = _read_required_csv(
            os.path.join(phase5_manifests, "environment_sample_manifest.csv"),
            required_sample_cols,
            "environment_sample_manifest",
        )
        rw_clip_rows = _read_required_csv(
            os.path.join(phase5_manifests, "rwandan_weak_label_sample_manifest.csv"),
            required_sample_cols | {"in_phase4", "has_phase4_sibling_windows"},
            "rwandan_weak_label_sample_manifest",
        )
        rw_trace_rows = _read_required_csv(
            os.path.join(phase5_manifests, "rwandan_derived_windows_traceability_manifest.csv"),
            {"recording_id", "assigned_recording_split", "is_sibling_of_phase4_recording", "in_phase4", "recovery_status"},
            "rwandan_derived_windows_traceability_manifest",
        )
        _read_required_csv(
            os.path.join(phase5_manifests, "exclusion_manifest.csv"),
            {"exclusion_level", "recording_id", "sample_id", "exclusion_category"},
            "exclusion_manifest",
        )

        # Load Phase 4 / 4.5 authoritative manifests
        inv_rows = _read_required_csv(
            _resolve_path(self.project_root, self.cfg.source_inventory_path),
            {
                "recording_id",
                "source",
                "model_exposure",
                "audio_quality_status",
                "audio_quality_eligible",
                "recovery_assessment",
            },
            "source_labeled_audio_inventory",
        )
        rw_orig_rows = _read_required_csv(
            _resolve_path(self.project_root, self.cfg.rwandan_window_manifest_path),
            {"recording_id", "interval_start_sec", "interval_end_sec", "recovery_status"},
            "rwandan_training_window_manifest",
        )
        protected_rows = _read_required_csv(
            os.path.join(phase4_pseudo, "protected_held_out.csv"),
            {"recording_id", "comparison_id", "model_exposure"},
            "protected_held_out",
        )
        rec_split_rows = _read_required_csv(
            os.path.join(phase4_pseudo, "recording_split_manifest.csv"),
            {"recording_id", "split"},
            "recording_split_manifest",
        )

        inv_by_rec: Dict[str, Dict[str, str]] = {}
        for r in inv_rows:
            rid = r["recording_id"].strip()
            if rid in inv_by_rec:
                raise ValueError(f"Duplicate recording_id in source_labeled_audio_inventory: {rid}")
            inv_by_rec[rid] = r

        p4_rec_splits: Dict[str, str] = {}
        for r in rec_split_rows:
            rid = r["recording_id"].strip()
            if rid in p4_rec_splits:
                raise ValueError(f"Duplicate recording_id in recording_split_manifest: {rid}")
            p4_rec_splits[rid] = r["split"].strip()

        protected_rec_ids = {r["recording_id"].strip() for r in protected_rows}
        protected_cids = {r["comparison_id"].strip() for r in protected_rows}

        # Verify on-disk WAV files and SHA-256 checksums if enabled
        verified_files = 0
        if self.cfg.verify_audio_files_and_checksums:
            verified_files += self._verify_sample_audio(primary_rows, phase5_dir, "primary")
            verified_files += self._verify_sample_audio(env_rows, phase5_dir, "environment")
            verified_files += self._verify_sample_audio(rw_clip_rows, phase5_dir, "rwandan_clip")

        # Audit primary rows and partition into strict baseline vs excluded primary
        seen_sample_ids: Set[str] = set()
        baseline_rows: List[Dict[str, Any]] = []
        excluded_primary_rows: List[Dict[str, Any]] = []
        exclusion_reason_counts: Counter = Counter()

        for r in primary_rows:
            sid = r["sample_id"].strip()
            rid = r["recording_id"].strip()
            cls_name = r["assigned_class"].strip()
            sp = r["split"].strip()
            src = r["source"].strip()
            exposure = r["model_exposure"].strip()
            q_status = r["quality_status"].strip()
            sample_cnt = int(r["sample_count"])
            sr_hz = int(r["sample_rate_hz"])
            ch = int(r["channels"])

            if sid in seen_sample_ids:
                raise ValueError(f"Duplicate sample_id in primary_sample_manifest: {sid}")
            seen_sample_ids.add(sid)

            if rid in protected_rec_ids or sid in protected_cids:
                raise AssertionError(f"Protected held-out sample {sid} ({rid}) leaked into primary_sample_manifest")
            if cls_name == "environment_sounds":
                raise AssertionError(f"environment_sounds sample {sid} leaked into primary_sample_manifest")
            if cls_name not in PRIMARY_BIRD_CLASSES:
                raise ValueError(f"Unexpected class '{cls_name}' in primary_sample_manifest ({sid})")
            if sp not in VALID_SPLITS:
                raise ValueError(f"Unexpected split '{sp}' in primary_sample_manifest ({sid})")
            if p4_rec_splits.get(rid) != sp:
                raise AssertionError(
                    f"Split mismatch for {sid} ({rid}): '{sp}' != Phase 4 recording split '{p4_rec_splits.get(rid)}'"
                )
            if r["parent_recording_id"].strip() != rid:
                raise AssertionError(f"Parent recording mismatch for {sid}: {r['parent_recording_id']} != {rid}")

            inv_rec = inv_by_rec.get(rid)
            if inv_rec is None:
                raise KeyError(f"Recording '{rid}' missing from source_labeled_audio_inventory.csv")
            inv_q_status = inv_rec["audio_quality_status"].strip()
            inv_q_elig = _parse_bool(inv_rec["audio_quality_eligible"])
            inv_src = inv_rec["source"].strip()
            inv_exposure = inv_rec["model_exposure"].strip()
            if inv_q_status != q_status:
                raise AssertionError(
                    f"Quality status mismatch for {sid} ({rid}): '{q_status}' != '{inv_q_status}'"
                )
            if inv_src != src:
                raise AssertionError(
                    f"Source mismatch for {sid} ({rid}): '{src}' != authoritative '{inv_src}'"
                )
            if inv_exposure != exposure:
                raise AssertionError(
                    f"Model exposure mismatch for {sid} ({rid}): '{exposure}' != authoritative '{inv_exposure}'"
                )

            # Determine strict baseline eligibility vs explicit non-overlapping exclusion reason
            is_qual_ok = (q_status == "ok") and inv_q_elig
            is_canonical_48k = (
                sample_cnt == self.cfg.expected_baseline_samples_per_clip
                and sr_hz == self.cfg.expected_sample_rate_hz
                and ch == self.cfg.expected_channels
            )
            is_external = (inv_src != "rwandan_edge_impulse") and (inv_exposure == "external")

            if not is_qual_ok:
                reason = "quality_review_short_duration" if not is_canonical_48k else "quality_review_required"
                excl_row = dict(r)
                excl_row["exclusion_reason"] = reason
                excl_row["exclusion_group"] = "quality_review"
                excl_row["audio_quality_eligible"] = inv_q_elig
                excluded_primary_rows.append(excl_row)
                exclusion_reason_counts[reason] += 1
            elif not is_canonical_48k:
                reason = "quality_approved_partial_duration"
                excl_row = dict(r)
                excl_row["exclusion_reason"] = reason
                excl_row["exclusion_group"] = "partial_duration"
                excl_row["audio_quality_eligible"] = inv_q_elig
                excluded_primary_rows.append(excl_row)
                exclusion_reason_counts[reason] += 1
            elif not is_external:
                reason = "rwandan_in_sample_excluded_from_external_baseline"
                excl_row = dict(r)
                excl_row["exclusion_reason"] = reason
                excl_row["exclusion_group"] = "rwandan_in_sample"
                excl_row["audio_quality_eligible"] = inv_q_elig
                excluded_primary_rows.append(excl_row)
                exclusion_reason_counts[reason] += 1
            else:
                base_row = dict(r)
                base_row["audio_quality_eligible"] = inv_q_elig
                baseline_rows.append(base_row)

        # Verify zero recording-level split leakage in baseline
        self._assert_no_recording_leakage(baseline_rows, "baseline_candidate")

        # Reconcile counts if enabled
        baseline_by_split = dict(sorted(Counter(r["split"] for r in baseline_rows).items()))
        baseline_by_class = dict(sorted(Counter(r["assigned_class"] for r in baseline_rows).items()))
        if self.cfg.reconcile_expected_counts:
            if len(primary_rows) != EXPECTED_PRIMARY_TOTAL:
                raise AssertionError(f"Expected {EXPECTED_PRIMARY_TOTAL} primary rows, found {len(primary_rows)}")
            if len(baseline_rows) != EXPECTED_BASELINE_TOTAL:
                raise AssertionError(f"Expected {EXPECTED_BASELINE_TOTAL} baseline rows, found {len(baseline_rows)}")
            if baseline_by_split != EXPECTED_BASELINE_BY_SPLIT:
                raise AssertionError(f"Baseline split mismatch: {baseline_by_split} != {EXPECTED_BASELINE_BY_SPLIT}")
            if baseline_by_class != EXPECTED_BASELINE_BY_CLASS:
                raise AssertionError(f"Baseline class mismatch: {baseline_by_class} != {EXPECTED_BASELINE_BY_CLASS}")
            if len(excluded_primary_rows) != EXPECTED_EXCLUDED_PRIMARY_TOTAL:
                raise AssertionError(
                    f"Expected {EXPECTED_EXCLUDED_PRIMARY_TOTAL} excluded primary rows, found {len(excluded_primary_rows)}"
                )
            if len(rw_clip_rows) != EXPECTED_RWANDAN_CLIPS:
                raise AssertionError(f"Expected {EXPECTED_RWANDAN_CLIPS} Rwandan clips, found {len(rw_clip_rows)}")
            if len(rw_trace_rows) != EXPECTED_RWANDAN_WINDOWS or len(rw_orig_rows) != EXPECTED_RWANDAN_WINDOWS:
                raise AssertionError("Rwandan derived window count mismatch")

        # Validate Rwandan weak-label clips (uniqueness, metadata, Phase 4 split inheritance, protection)
        rw_clip_splits: Dict[str, str] = {}
        seen_rw_sids: Set[str] = set()
        for r in rw_clip_rows:
            rid = r["recording_id"].strip()
            sid = r["sample_id"].strip()
            if rid in rw_clip_splits:
                raise ValueError(f"Duplicate recording_id in rwandan_weak_label_sample_manifest: {rid}")
            if sid in seen_rw_sids:
                raise ValueError(f"Duplicate sample_id in rwandan_weak_label_sample_manifest: {sid}")
            seen_rw_sids.add(sid)

            if rid in protected_rec_ids or sid in protected_cids:
                raise AssertionError(f"Protected recording {rid} ({sid}) leaked into Rwandan supplementary clips")
            if r["parent_recording_id"].strip() != rid:
                raise AssertionError(f"Rwandan clip {sid}: parent_recording_id '{r['parent_recording_id']}' != '{rid}'")
            if r["assigned_class"].strip() != "red_billed_quelea":
                raise AssertionError(f"Rwandan clip {sid}: unexpected class '{r['assigned_class']}'")
            if r["source"].strip() != "rwandan_edge_impulse":
                raise AssertionError(f"Rwandan clip {sid}: unexpected source '{r['source']}'")
            if r["model_exposure"].strip() != "in_sample":
                raise AssertionError(f"Rwandan clip {sid}: unexpected model_exposure '{r['model_exposure']}'")
            if (
                int(r["sample_count"]) != 96000
                or int(r["sample_rate_hz"]) != self.cfg.expected_sample_rate_hz
                or int(r["channels"]) != self.cfg.expected_channels
                or abs(float(r["duration_sec"]) - 3.0) > 1e-6
            ):
                raise AssertionError(
                    f"Rwandan clip {sid}: invalid audio dimensions "
                    f"(samples={r['sample_count']}, sr={r['sample_rate_hz']}, ch={r['channels']}, dur={r['duration_sec']})"
                )
            if r["verification_status"].strip() != "clip_level_source_label_only_unverified_at_interval":
                raise AssertionError(f"Rwandan clip {sid}: unexpected verification_status '{r['verification_status']}'")

            sp = r["split"].strip()
            if sp not in VALID_SPLITS:
                raise ValueError(f"Rwandan clip {sid}: invalid split '{sp}'")
            in_p4 = _parse_bool(r["in_phase4"])
            if rid in p4_rec_splits:
                if not in_p4:
                    raise AssertionError(f"Rwandan clip {rid} overlaps Phase 4 but in_phase4 is False")
                if sp != p4_rec_splits[rid]:
                    raise AssertionError(
                        f"Rwandan clip {rid} split '{sp}' != Phase 4 split '{p4_rec_splits[rid]}'"
                    )
            elif in_p4:
                raise AssertionError(f"Rwandan clip {rid} marked in_phase4=True but missing from recording_split_manifest")
            rw_clip_splits[rid] = sp

        self._assert_no_recording_leakage(rw_clip_rows, "rwandan_weak_label_clips")

        # Cross-dataset leakage check: no baseline recording may appear in Rwandan weak-label inventory
        baseline_rec_ids = {r["recording_id"].strip() for r in baseline_rows}
        cross_overlap = baseline_rec_ids & set(rw_clip_splits.keys())
        if cross_overlap:
            raise AssertionError(f"Cross-dataset leakage between baseline and Rwandan clips: {sorted(cross_overlap)}")

        # Traceability reconciliation: 794 Phase 5 rows vs rwandan_training_window_manifest.csv
        orig_win_keys: Set[Tuple[str, float, float]] = set()
        for r in rw_orig_rows:
            key = (
                r["recording_id"].strip(),
                round(float(r["interval_start_sec"]), 6),
                round(float(r["interval_end_sec"]), 6),
            )
            if key in orig_win_keys:
                raise ValueError(f"Duplicate window key in rwandan_training_window_manifest: {key}")
            orig_win_keys.add(key)

        trace_win_keys: Set[Tuple[str, float, float]] = set()
        for r in rw_trace_rows:
            rid = r["recording_id"].strip()
            if rid in protected_rec_ids:
                raise AssertionError(f"Protected recording {rid} leaked into Rwandan traceability windows")
            if rid not in rw_clip_splits:
                raise AssertionError(f"Traceability window recording {rid} missing from Rwandan clip inventory")
            if r["assigned_recording_split"].strip() != rw_clip_splits[rid]:
                raise AssertionError(
                    f"Traceability split mismatch for {rid}: '{r['assigned_recording_split']}' != '{rw_clip_splits[rid]}'"
                )
            if r.get("verification_status", "clip_level_source_label_only_unverified_at_interval").strip() != "clip_level_source_label_only_unverified_at_interval":
                raise AssertionError(f"Traceability window for {rid} must remain clip_level_source_label_only_unverified_at_interval")
            key = (
                rid,
                round(float(r["interval_start_sec"]), 6),
                round(float(r["interval_end_sec"]), 6),
            )
            if key in trace_win_keys:
                raise ValueError(f"Duplicate window key in rwandan_derived_windows_traceability_manifest: {key}")
            trace_win_keys.add(key)

        if trace_win_keys != orig_win_keys:
            raise AssertionError(
                f"Rwandan traceability window mismatch vs rwandan_training_window_manifest: "
                f"missing={len(orig_win_keys - trace_win_keys)}, extra={len(trace_win_keys - orig_win_keys)}"
            )

        # Verify environment sample isolation
        if len(env_rows) != 1 or env_rows[0]["assigned_class"].strip() != "environment_sounds":
            raise AssertionError("Expected exactly 1 environment_sounds sample held separate")
        if env_rows[0]["split"].strip() != "excluded_environment":
            raise AssertionError(f"Environment sample split must be 'excluded_environment', got '{env_rows[0]['split']}'")
        if env_rows[0]["recording_id"].strip() in protected_rec_ids or env_rows[0]["sample_id"].strip() in protected_cids:
            raise AssertionError("Protected held-out ID leaked into environment_sample_manifest")
        if env_rows[0]["sample_id"].strip() in seen_sample_ids:
            raise AssertionError("environment_sounds sample leaked into primary dataset")

        # Write baseline_candidate_manifest.csv and excluded_primary_manifest.csv
        baseline_cols = list(primary_rows[0].keys()) + ["audio_quality_eligible"]
        excluded_cols = list(primary_rows[0].keys()) + ["audio_quality_eligible", "exclusion_group", "exclusion_reason"]
        _write_csv(os.path.join(out_dir, "baseline_candidate_manifest.csv"), baseline_cols, baseline_rows)
        _write_csv(os.path.join(out_dir, "excluded_primary_manifest.csv"), excluded_cols, excluded_primary_rows)

        # Write separate Rwandan weak-label inventory and summary
        _write_csv(
            os.path.join(out_dir, "rwandan_weak_label_inventory.csv"),
            list(rw_clip_rows[0].keys()),
            rw_clip_rows,
        )

        rw_summary = self._build_rwandan_summary(rw_clip_rows, rw_trace_rows)
        with open(os.path.join(out_dir, "rwandan_weak_label_summary.json"), "w", encoding="utf-8") as f:
            json.dump(rw_summary, f, indent=2)

        # Build and write training_data_contract.json
        contract = self._build_training_contract(
            phase5_dir=phase5_dir,
            primary_total=len(primary_rows),
            baseline_rows=baseline_rows,
            excluded_rows=excluded_primary_rows,
            exclusion_reason_counts=dict(sorted(exclusion_reason_counts.items())),
            env_rows=env_rows,
            rw_summary=rw_summary,
            protected_rec_count=len(protected_rec_ids),
            protected_iv_count=len(protected_cids),
            verified_files=verified_files,
        )
        with open(os.path.join(out_dir, "training_data_contract.json"), "w", encoding="utf-8") as f:
            json.dump(contract, f, indent=2)

        # Write readiness report
        report_md = self._render_readiness_report(contract)
        with open(os.path.join(out_dir, "phase6_training_readiness_report.md"), "w", encoding="utf-8") as f:
            f.write(report_md)

        return contract

    @staticmethod
    def _assert_no_recording_leakage(rows: List[Dict[str, Any]], label: str) -> None:
        splits_by_rec: Dict[str, Set[str]] = defaultdict(set)
        for r in rows:
            splits_by_rec[r["recording_id"].strip()].add(r["split"].strip())
        leaks = {rid: sorted(sps) for rid, sps in splits_by_rec.items() if len(sps) > 1}
        if leaks:
            raise AssertionError(f"Recording-level split leakage in {label}: {leaks}")

    @staticmethod
    def _build_rwandan_summary(
        rw_clip_rows: List[Dict[str, str]],
        rw_trace_rows: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        clips_by_split = dict(sorted(Counter(r["split"].strip() for r in rw_clip_rows).items()))
        clips_by_class = dict(sorted(Counter(r["assigned_class"].strip() for r in rw_clip_rows).items()))
        overlap_clips = sum(1 for r in rw_clip_rows if _parse_bool(r["in_phase4"]))

        win_groups: Counter = Counter()
        for r in rw_trace_rows:
            if _parse_bool(r["in_phase4"]):
                win_groups["previously_existing_phase4"] += 1
            elif _parse_bool(r["is_sibling_of_phase4_recording"]):
                win_groups["sibling_of_phase4"] += 1
            else:
                win_groups["newly_assigned_unrepresented"] += 1

        return {
            "dataset_role": "separate_weak_label_supplementary_only",
            "merged_into_baseline": False,
            "total_parent_clips": len(rw_clip_rows),
            "clip_duration_sec": 3.0,
            "clip_sample_count": 96000,
            "sample_rate_hz": 32000,
            "channels": 1,
            "verification_status": "clip_level_source_label_only_unverified_at_interval",
            "clips_by_class": clips_by_class,
            "clips_by_split": clips_by_split,
            "overlapping_with_phase4_primary_recordings": overlap_clips,
            "derived_1_5s_traceability_windows": {
                "total": len(rw_trace_rows),
                "by_group": dict(sorted(win_groups.items())),
                "note": "Traceability only; clip-level labels are not converted to independently verified 1.5s labels.",
            },
        }

    def _build_training_contract(
        self,
        phase5_dir: str,
        primary_total: int,
        baseline_rows: List[Dict[str, Any]],
        excluded_rows: List[Dict[str, Any]],
        exclusion_reason_counts: Dict[str, int],
        env_rows: List[Dict[str, str]],
        rw_summary: Dict[str, Any],
        protected_rec_count: int,
        protected_iv_count: int,
        verified_files: int,
    ) -> Dict[str, Any]:
        split_breakdown: Dict[str, Dict[str, Dict[str, int]]] = {}
        for sp in VALID_SPLITS:
            sp_rows = [r for r in baseline_rows if r["split"] == sp]
            per_cls: Dict[str, Dict[str, int]] = {}
            for cls_name in PRIMARY_BIRD_CLASSES:
                cls_rows = [r for r in sp_rows if r["assigned_class"] == cls_name]
                per_cls[cls_name] = {
                    "samples": len(cls_rows),
                    "unique_recordings": len({r["recording_id"] for r in cls_rows}),
                }
            split_breakdown[sp] = per_cls

        by_split = {sp: sum(split_breakdown[sp][c]["samples"] for c in PRIMARY_BIRD_CLASSES) for sp in VALID_SPLITS}
        by_class = {
            c: sum(split_breakdown[sp][c]["samples"] for sp in VALID_SPLITS)
            for c in PRIMARY_BIRD_CLASSES
        }
        train_counts = {c: split_breakdown["train"][c]["samples"] for c in PRIMARY_BIRD_CLASSES}
        max_train = max(train_counts.values()) if train_counts else 1
        imbalance_ratios = {c: round(max_train / max(1, cnt), 2) for c, cnt in train_counts.items()}

        return {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_phase5_run_dir": phase5_dir,
            "audio_contract": {
                "format": "wav",
                "subtype": "PCM_16",
                "sample_rate_hz": self.cfg.expected_sample_rate_hz,
                "channels": self.cfg.expected_channels,
                "samples_per_clip": self.cfg.expected_baseline_samples_per_clip,
                "duration_sec": 1.5,
            },
            "taxonomy": list(PRIMARY_BIRD_CLASSES),
            "label_provenance_contract": {
                "is_human_verified": False,
                "all_primary_labels_machine_generated": True,
                "evaluation_interpretation": (
                    "Evaluation metrics against Phase 6A splits measure agreement with machine-generated "
                    "silver labels, NOT human-verified ground-truth accuracy."
                ),
            },
            "reconciliation": {
                "phase5_primary_total": primary_total,
                "baseline_candidate_total": len(baseline_rows),
                "excluded_primary_total": len(excluded_rows),
                "exclusion_reasons": exclusion_reason_counts,
                "environment_sounds_held_separate": len(env_rows),
                "on_disk_wavs_and_checksums_verified": verified_files,
            },
            "baseline_distributions": {
                "by_split": by_split,
                "by_class": by_class,
                "split_x_class_with_recordings": split_breakdown,
                "train_imbalance_ratio_vs_majority": imbalance_ratios,
            },
            "risks_and_recommendations": {
                "limited_quelea_eval_support": {
                    "val_samples": split_breakdown["val"]["red_billed_quelea"]["samples"],
                    "val_unique_recordings": split_breakdown["val"]["red_billed_quelea"]["unique_recordings"],
                    "test_samples": split_breakdown["test"]["red_billed_quelea"]["samples"],
                    "test_unique_recordings": split_breakdown["test"]["red_billed_quelea"]["unique_recordings"],
                    "note": (
                        "Red-billed Quelea has only 2 unique recordings (40 samples) in validation and "
                        "3 unique recordings (52 samples) in test; per-recording variance is high."
                    ),
                },
                "recommended_imbalance_strategy": (
                    "Apply inverse-frequency class weights (or effective-number weighting) in the training loss "
                    "and/or class-balanced mini-batch sampling on the training split only. Never oversample, "
                    "augment, or alter validation or test splits."
                ),
            },
            "protected_held_out_isolation": {
                "protected_recordings": protected_rec_count,
                "protected_intervals": protected_iv_count,
                "leaked_into_baseline_or_rwandan": 0,
            },
            "rwandan_supplementary_weak_label": rw_summary,
        }

    @staticmethod
    def _render_readiness_report(contract: Dict[str, Any]) -> str:
        rec = contract["reconciliation"]
        dist = contract["baseline_distributions"]
        risks = contract["risks_and_recommendations"]
        rw = contract["rwandan_supplementary_weak_label"]
        lines = [
            "# Phase 6A Training Data Readiness Report",
            "",
            f"- **Generated (UTC):** {contract['generated_at_utc']}",
            f"- **Source Phase 5 Run:** `{contract['source_phase5_run_dir']}`",
            f"- **Verified On-Disk WAVs & SHA-256 Checksums:** {rec['on_disk_wavs_and_checksums_verified']}",
            "",
            "> **Label Provenance Notice:** " + contract["label_provenance_contract"]["evaluation_interpretation"],
            "",
            "## 1. Primary Sample Reconciliation",
            f"- **Phase 5 Primary Input:** {rec['phase5_primary_total']}",
            f"- **Strict Baseline Candidate:** {rec['baseline_candidate_total']} (`train`: {dist['by_split']['train']}, `val`: {dist['by_split']['val']}, `test`: {dist['by_split']['test']})",
            f"- **Excluded Primary Samples:** {rec['excluded_primary_total']}",
            "",
            "| Exclusion Reason | Count |",
            "|---|---:|",
        ]
        for reason, cnt in rec["exclusion_reasons"].items():
            lines.append(f"| `{reason}` | {cnt} |")

        lines.extend([
            "",
            "## 2. Baseline Class & Split Distribution (Samples / Unique Recordings)",
            "",
            "| Class | `train` (samples / recs) | `val` (samples / recs) | `test` (samples / recs) | Total Samples | Train Imbalance Ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        sxc = dist["split_x_class_with_recordings"]
        for cls_name in PRIMARY_BIRD_CLASSES:
            tr = sxc["train"][cls_name]
            va = sxc["val"][cls_name]
            te = sxc["test"][cls_name]
            lines.append(
                f"| `{cls_name}` | {tr['samples']} / {tr['unique_recordings']} | "
                f"{va['samples']} / {va['unique_recordings']} | "
                f"{te['samples']} / {te['unique_recordings']} | "
                f"{dist['by_class'][cls_name]} | {dist['train_imbalance_ratio_vs_majority'][cls_name]}x |"
            )

        q_risk = risks["limited_quelea_eval_support"]
        lines.extend([
            "",
            "## 3. Quelea Validation/Test Support & Imbalance Strategy",
            f"- **Quelea Validation Support:** {q_risk['val_samples']} samples across **{q_risk['val_unique_recordings']}** unique recordings.",
            f"- **Quelea Test Support:** {q_risk['test_samples']} samples across **{q_risk['test_unique_recordings']}** unique recordings.",
            f"- **Recommended Strategy:** {risks['recommended_imbalance_strategy']}",
            "",
            "## 4. Supplementary & Protected Pools (Kept Separate)",
            f"- **Rwandan 3-Second Weak-Label Clips:** {rw['total_parent_clips']} (`train`: {rw['clips_by_split'].get('train', 0)}, `val`: {rw['clips_by_split'].get('val', 0)}, `test`: {rw['clips_by_split'].get('test', 0)}); verification: `{rw['verification_status']}`; derived 1.5s traceability windows: {rw['derived_1_5s_traceability_windows']['total']} (not merged).",
            f"- **Environment Sounds Held Separate:** {rec['environment_sounds_held_separate']} sample (not included in 4-class training).",
            f"- **Protected Held-Out Isolation:** {contract['protected_held_out_isolation']['protected_recordings']} recordings / {contract['protected_held_out_isolation']['protected_intervals']} intervals (`0` leaked).",
            "",
        ])
        return "\n".join(lines)
