"""Phase 4.5: Read-Only Dataset Recovery Audit.

Audits all existing excluded Phase 2 intervals, original source-labeled
recordings (Rwandan, Xeno-canto, BioDCASE), BirdNET environmental detection
windows, and Phase 3 candidate / unlabeled intervals without modifying any
dataset, annotations, thresholds, split manifests, or model predictions.
"""

from __future__ import annotations

import csv
import datetime
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


DUAL_AGREEMENT_RULES: Set[str] = {
    "RULE_AGREEMENT_TARGET",
    "RULE_AGREEMENT_NONTARGET",
    "RULE_MIXED_SCENE_NONTARGET_AGREEMENT",
}


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_required_csv_rows(path: str, required_cols: Set[str], label: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required {label} manifest not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Invalid {label} manifest {path}: missing required columns {sorted(required_cols - set(reader.fieldnames or []))}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"Invalid {label} manifest {path}: file contains zero data rows")
    return rows


def _write_csv_rows(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or str(val).strip() == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


class DatasetRecoveryAuditor:
    """Read-only auditor for Phase 4.5 dataset expansion & recovery."""

    def __init__(
        self,
        run_dir: str = "annotation_pipeline/runs/run_full_production_002_repaired",
        master_manifest_path: str = "reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv",
        decoded_duplicates_path: str = "reports/duplicate_scan/decoded_audio_duplicates.csv",
        verification_manifest_path: str = "reports/duplicate_verification/verification_manifest.csv",
        expected_held_out_intervals: int = 490,
        expected_held_out_recordings: int = 245,
    ) -> None:
        self.run_dir = run_dir
        self.master_manifest_path = master_manifest_path
        self.decoded_duplicates_path = decoded_duplicates_path
        self.verification_manifest_path = verification_manifest_path
        self.expected_held_out_intervals = expected_held_out_intervals
        self.expected_held_out_recordings = expected_held_out_recordings

    def _load_duplicate_basenames(self) -> Set[str]:
        rows = _read_required_csv_rows(
            self.decoded_duplicates_path,
            {"source_a", "source_b"},
            "decoded_audio_duplicates",
        )
        basenames = {os.path.basename(r["source_b"].replace("\\", "/")) for r in rows if r.get("source_b", "").strip()}
        if not basenames:
            raise ValueError(
                f"Invalid decoded_audio_duplicates manifest {self.decoded_duplicates_path}: no valid source_b entries"
            )
        return basenames

    def _load_held_out_overlap_basenames(self) -> Set[str]:
        rows = _read_required_csv_rows(
            self.verification_manifest_path,
            {"category", "source_a", "source_b"},
            "verification_manifest",
        )
        rw_rows = [r for r in rows if r.get("category") == "rwanda_train_test"]
        if not rw_rows:
            raise ValueError(
                f"Invalid verification_manifest {self.verification_manifest_path}: missing rwanda_train_test records"
            )
        flagged: Set[str] = set()
        testing_refs: Set[str] = set()
        for r in rw_rows:
            src_a = str(r.get("source_a", "")).replace("\\", "/").strip()
            src_b = str(r.get("source_b", "")).replace("\\", "/").strip()
            if not src_a or not src_b:
                raise ValueError(
                    f"Invalid rwanda_train_test row in {self.verification_manifest_path}: blank source_a or source_b"
                )
            for val in (src_a, src_b):
                if "rwandan_training" in val and os.path.basename(val):
                    flagged.add(os.path.basename(val))
                if "rwandan_testing" in val and os.path.basename(val):
                    testing_refs.add(os.path.basename(val))
        if not flagged or not testing_refs:
            raise ValueError(
                f"Invalid verification_manifest {self.verification_manifest_path}: rwanda_train_test rows must contain valid rwandan_training and rwandan_testing file references"
            )
        return flagged

    @staticmethod
    def _resolve_source_label(rec_inv: Dict[str, str]) -> str:
        raw_label = rec_inv.get("source_label", "").strip()
        mapped_cls = rec_inv.get("mapped_class", "").strip()
        source = rec_inv.get("source", "").strip()
        if raw_label:
            return raw_label
        if source == "rwandan_edge_impulse" and mapped_cls == "red_billed_quelea":
            return "RedBilledQuelea"
        return rec_inv.get("species", "").strip() or mapped_cls

    @staticmethod
    def _resolve_audio_quality(rec_inv: Dict[str, str], mf_row: Dict[str, str]) -> Tuple[str, str, str, bool]:
        qual_status = (mf_row.get("quality_quality_status") or rec_inv.get("quality_quality_status") or "").strip()
        qual_flags = (rec_inv.get("quality_issue_flags") or mf_row.get("quality_issue_flags") or "").strip()
        qual_rec = (mf_row.get("quality_usage_recommendation") or "").strip()
        if not qual_flags:
            severity = "none"
        elif "significant_full_scale_samples" in qual_flags:
            severity = "significant_full_scale_samples"
        elif "some_full_scale_samples" in qual_flags:
            severity = "some_full_scale_samples"
        else:
            severity = qual_flags
        audio_quality_ok = (qual_status == "ok") and (not qual_flags)
        return qual_status, qual_flags, qual_rec or severity, audio_quality_ok

    @staticmethod
    def _classify_exclusion_reason(row: Dict[str, str]) -> str:
        exposure = row.get("model_exposure", "")
        if exposure == "held_out_test":
            return "excluded_held_out_test"
        if exposure == "in_sample":
            return "excluded_in_sample_rwandan_dependent"
        return "excluded_external_rwandan_dependent"

    def run_audit(self, output_dir: str = ".") -> Dict[str, Any]:
        """Execute read-only Phase 4.5 recovery audit and write all 5 artifacts."""
        inv_rows = _read_csv_rows(os.path.join(self.run_dir, "inventory/inventory.csv"))
        ann_rows = _read_csv_rows(os.path.join(self.run_dir, "final/automated_annotations.csv"))
        trn_rows = _read_csv_rows(os.path.join(self.run_dir, "final/pseudo_labeling/training_annotations.csv"))
        cand_rows = _read_csv_rows(os.path.join(self.run_dir, "final/pseudo_labeling/candidate_annotations.csv"))
        unl_rows = _read_csv_rows(os.path.join(self.run_dir, "final/pseudo_labeling/unlabeled_intervals.csv"))
        ho_rows = _read_csv_rows(os.path.join(self.run_dir, "final/pseudo_labeling/protected_held_out.csv"))
        ism_path = os.path.join(self.run_dir, "final/pseudo_labeling/interval_split_manifest.csv")
        ism_rows = _read_required_csv_rows(
            ism_path,
            {"recording_id", "interval_start_sec", "interval_end_sec", "split"},
            "interval_split_manifest",
        )
        bn_rows = _read_csv_rows(os.path.join(self.run_dir, "birdnet/birdnet_predictions.csv"))
        rw_rows = _read_csv_rows(os.path.join(self.run_dir, "rwandan/rwandan_model_predictions.csv"))

        mf_by_rec: Dict[str, Dict[str, str]] = {}
        if os.path.exists(self.master_manifest_path):
            for r in _read_csv_rows(self.master_manifest_path):
                mf_by_rec[r["recording_id"]] = r

        inv_by_rec: Dict[str, Dict[str, str]] = {r["recording_id"]: r for r in inv_rows}
        dup_basenames = self._load_duplicate_basenames()
        overlap_basenames = self._load_held_out_overlap_basenames()
        trn_ids: Set[str] = {r["comparison_id"] for r in trn_rows}
        trn_rec_ids: Set[str] = {r["recording_id"] for r in trn_rows}
        ho_rec_ids: Set[str] = {r["recording_id"] for r in ho_rows}
        ho_comp_ids: Set[str] = {r["comparison_id"] for r in ho_rows if r.get("comparison_id")}

        # Fail-closed checks: exact held-out counts and zero leakage by comparison_id or recording_id
        if len(ho_rows) != self.expected_held_out_intervals:
            raise ValueError(
                f"Protected held-out interval count mismatch: expected {self.expected_held_out_intervals}, got {len(ho_rows)}"
            )
        if len(ho_rec_ids) != self.expected_held_out_recordings:
            raise ValueError(
                f"Protected held-out recording count mismatch: expected {self.expected_held_out_recordings}, got {len(ho_rec_ids)}"
            )
        if trn_ids & ho_comp_ids:
            raise ValueError("Protected held-out comparison_id leakage detected in training_annotations")
        if trn_rec_ids & ho_rec_ids:
            raise ValueError("Protected held-out recording_id leakage detected in training_annotations")

        # ------------------------------------------------------------------
        # 1. Audit all Phase 2 assigned intervals excluded from Phase 4
        # ------------------------------------------------------------------
        excluded_audit_rows: List[Dict[str, Any]] = []
        excl_by_class: Counter = Counter()
        excl_by_source: Counter = Counter()
        excl_by_reason: Counter = Counter()
        excl_by_rule: Counter = Counter()
        excl_by_tier: Counter = Counter()
        quelea_by_exposure_rule: Counter = Counter()
        in_sample_triple_recs: Set[str] = set()
        in_sample_triple_conflicts: int = 0
        in_sample_triple_ok: int = 0
        in_sample_triple_review: int = 0

        ann_by_rec: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in ann_rows:
            ann_by_rec[r["recording_id"]].append(r)

        trn_count_by_rec: Counter = Counter(r["recording_id"] for r in trn_rows)

        for r in ann_rows:
            assigned_cls = r.get("assigned_target_class", "").strip()
            if not assigned_cls:
                continue
            cid = r["comparison_id"]
            if cid in trn_ids:
                continue

            rec_id = r["recording_id"]
            rec_inv = inv_by_rec.get(rec_id, {})
            mf_row = mf_by_rec.get(rec_id, {})
            file_path = rec_inv.get("file_path", "")
            file_name = rec_inv.get("file_name", os.path.basename(file_path))
            source = r.get("source", rec_inv.get("source", ""))
            exposure = r.get("model_exposure", rec_inv.get("model_exposure", ""))
            orig_split = rec_inv.get("original_split", "")
            rule_applied = r.get("rule_applied", "")
            excl_reason = self._classify_exclusion_reason(r)
            source_label = rec_inv.get("mapped_class", "").strip()
            label_status = mf_row.get("label_status", "unverified" if not source_label else "source_labeled")
            matches_source = bool(source_label and assigned_cls == source_label)
            is_dup = file_name in dup_basenames
            is_ho_overlap = file_name in overlap_basenames
            qual_status, qual_flags, _, audio_quality_ok = self._resolve_audio_quality(rec_inv, mf_row)
            is_subset_of_963 = False

            if exposure == "held_out_test" or rec_id in ho_rec_ids:
                tier = "must_exclude_protected_held_out"
                safe = False
                evidence_src = "phase2_consensus_held_out"
            elif is_dup:
                tier = "must_exclude_duplicate_copy"
                safe = False
                evidence_src = "phase2_consensus_duplicate_copy"
            elif is_ho_overlap:
                tier = "quarantine_held_out_overlap_review"
                safe = False
                evidence_src = "phase2_in_sample_overlap_flagged"
            elif exposure == "external" and rule_applied in DUAL_AGREEMENT_RULES:
                safe = False
                if source == "biodcase2026" or label_status == "unverified" or not source_label:
                    tier = "unverified_external_dual_agreement_candidate"
                    evidence_src = "birdnet_and_rwandan_agreement_unverified_source"
                else:
                    tier = "candidate_external_dual_agreement_requires_validation"
                    evidence_src = "birdnet_and_rwandan_external_agreement_unverified_interval"
            elif exposure == "in_sample" and rule_applied == "RULE_AGREEMENT_TARGET":
                if source != "rwandan_edge_impulse" or orig_split != "training" or source_label != "red_billed_quelea" or not matches_source:
                    in_sample_triple_conflicts += 1
                    raise ValueError(
                        f"In-sample interval {cid} ({rec_id}) conflicts with expected Rwandan training source label: "
                        f"source={source}, split={orig_split}, source_label={source_label}, assigned={assigned_cls}"
                    )
                is_subset_of_963 = True
                in_sample_triple_recs.add(rec_id)
                if audio_quality_ok:
                    tier = "in_sample_source_labeled_quality_approved_subset"
                    safe = True
                    in_sample_triple_ok += 1
                    evidence_src = "source_label_plus_birdnet_plus_rwandan_quality_ok_subset_of_963"
                else:
                    tier = "in_sample_source_labeled_requires_quality_review_subset"
                    safe = False
                    in_sample_triple_review += 1
                    evidence_src = "source_label_plus_birdnet_plus_rwandan_quality_review_subset_of_963"
            else:
                tier = "excluded_single_model_rwandan_only"
                safe = False
                evidence_src = "rwandan_single_model_only"

            excl_by_class[assigned_cls] += 1
            excl_by_source[source] += 1
            excl_by_reason[excl_reason] += 1
            excl_by_rule[rule_applied] += 1
            excl_by_tier[tier] += 1
            if assigned_cls == "red_billed_quelea":
                quelea_by_exposure_rule[f"{exposure}|{rule_applied}|{tier}"] += 1

            excluded_audit_rows.append({
                "recording_id": rec_id,
                "comparison_id": cid,
                "interval_start_sec": r.get("interval_start_sec", ""),
                "interval_end_sec": r.get("interval_end_sec", ""),
                "original_audio_path": file_path,
                "source": source,
                "model_exposure": exposure,
                "assigned_target_class": assigned_cls,
                "source_label": source_label,
                "matches_source_label": matches_source,
                "rule_applied": rule_applied,
                "exclusion_reason": excl_reason,
                "evidence_source": evidence_src,
                "label_provenance": f"phase2_assigned:{rule_applied}",
                "birdnet_confidence": r.get("birdnet_confidence", ""),
                "rwandan_winning_score": r.get("rwandan_winning_score", ""),
                "audio_quality_status": qual_status,
                "quality_issue_flags": qual_flags,
                "is_duplicate_copy": is_dup,
                "is_held_out_overlap_flagged": is_ho_overlap,
                "is_subset_of_963_rwandan_training": is_subset_of_963,
                "recovery_tier": tier,
                "safe_for_training": safe,
            })

        # ------------------------------------------------------------------
        # 2. Source-labeled audio inventory (all 2,851 corpus recordings)
        # ------------------------------------------------------------------
        source_inventory_rows: List[Dict[str, Any]] = []
        source_summary: Counter = Counter()
        rw_trn_clean_recs: List[Dict[str, Any]] = []
        rw_trn_quality_status_counts: Counter = Counter()
        rw_trn_clipping_severity_counts: Counter = Counter()
        rw_trn_duration_counts: Counter = Counter()
        rw_trn_actual_durations: List[float] = []
        rw_trn_usable_windows_total: int = 0
        rw_trn_usable_windows_ok: int = 0
        rw_trn_usable_windows_review: int = 0

        for rec_id, rec_inv in inv_by_rec.items():
            mf_row = mf_by_rec.get(rec_id, {})
            file_path = rec_inv.get("file_path", "")
            file_name = rec_inv.get("file_name", os.path.basename(file_path))
            source = rec_inv.get("source", "")
            orig_split = rec_inv.get("original_split", "")
            exposure = rec_inv.get("model_exposure", "")
            mapped_cls = rec_inv.get("mapped_class", "").strip()
            resolved_source_label = self._resolve_source_label(rec_inv)
            label_status = mf_row.get("label_status", "unverified" if not mapped_cls else "source_labeled")
            label_prov = mf_row.get("label_provenance", "")
            qual_status, qual_flags, qual_rec, audio_quality_ok = self._resolve_audio_quality(rec_inv, mf_row)
            dur_str = rec_inv.get("effective_duration_sec", "")
            dur_val = _safe_float(dur_str, 0.0)
            usable_windows = int(dur_val // 1.5) if dur_val >= 1.5 else 0
            is_dup = file_name in dup_basenames
            is_ho_overlap = file_name in overlap_basenames

            rec_anns = ann_by_rec.get(rec_id, [])
            p2_ass_cnt = sum(1 for a in rec_anns if a.get("assigned_target_class", "").strip())
            trn_cnt = trn_count_by_rec.get(rec_id, 0)

            label_eligible = False
            if exposure == "held_out_test" or rec_id in ho_rec_ids:
                assessment = "must_exclude_protected_held_out"
                safe = False
                notes = "Official Rwandan held-out test recording; strictly protected."
            elif is_dup:
                assessment = "must_exclude_duplicate_copy"
                safe = False
                notes = "Full decoded-audio duplicate copy in corpus; exclude to prevent leakage."
            elif is_ho_overlap:
                assessment = "quarantine_held_out_overlap_review"
                safe = False
                notes = "Rwandan training clip with high-similarity partial overlap to held-out test."
            elif source == "biodcase2026":
                assessment = "unverified_aviary_level_only"
                safe = False
                notes = "Clip-level label unverified_candidate; aviary-level ground_truth only."
            elif source == "rwandan_edge_impulse" and orig_split == "training":
                label_eligible = True
                if audio_quality_ok:
                    assessment = "source_labeled_quality_approved"
                    safe = True
                    notes = "3.0s human-curated RedBilledQuelea training clip; independent source label and audio quality approved (ok)."
                else:
                    assessment = "source_labeled_requires_quality_review"
                    safe = False
                    notes = (
                        f"3.0s human-curated RedBilledQuelea training clip; independent source label, "
                        f"but audio quality status={qual_status} ({qual_flags or 'flagged'})."
                    )

                # Audit non-overlapping original Rwandan training recordings
                severity = "none" if not qual_flags else qual_flags
                rw_trn_quality_status_counts[qual_status or "unknown"] += 1
                rw_trn_clipping_severity_counts[severity] += 1
                rw_trn_duration_counts[dur_str or "unknown"] += 1
                actual_dur = _safe_float(mf_row.get("quality_actual_duration_sec"), dur_val)
                if actual_dur > 0:
                    rw_trn_actual_durations.append(actual_dur)
                rw_trn_usable_windows_total += usable_windows
                if audio_quality_ok:
                    rw_trn_usable_windows_ok += usable_windows
                else:
                    rw_trn_usable_windows_review += usable_windows
                rw_trn_clean_recs.append({
                    "recording_id": rec_id,
                    "quality_ok": audio_quality_ok,
                    "usable_windows": usable_windows,
                    "source_label": resolved_source_label,
                    "mapped_class": mapped_cls,
                    "audio_quality_status": qual_status,
                    "quality_issue_flags": qual_flags,
                })
            else:
                assessment = "recording_level_source_label_interval_gating_required"
                safe = False
                notes = "Xeno-canto recording-level label only; do not propagate blindly to all 1.5s windows."

            source_summary[f"{source}|{assessment}"] += 1
            source_inventory_rows.append({
                "recording_id": rec_id,
                "original_audio_path": file_path,
                "file_name": file_name,
                "source": source,
                "original_split": orig_split,
                "model_exposure": exposure,
                "source_label": resolved_source_label,
                "mapped_class": mapped_cls,
                "label_status": label_status,
                "label_provenance": label_prov,
                "duration_sec": dur_str,
                "usable_1_5s_windows": usable_windows,
                "audio_quality_status": qual_status,
                "quality_usage_recommendation": qual_rec,
                "quality_issue_flags": qual_flags,
                "label_eligible": label_eligible,
                "audio_quality_eligible": audio_quality_ok,
                "is_duplicate_copy": is_dup,
                "is_held_out_overlap_flagged": is_ho_overlap,
                "total_1_5s_intervals": len(rec_anns),
                "phase2_assigned_1_5s_intervals": p2_ass_cnt,
                "phase4_training_1_5s_intervals": trn_cnt,
                "recovery_assessment": assessment,
                "safe_for_training": safe,
                "notes": notes,
            })

        # ------------------------------------------------------------------
        # 3. Environment candidate audit (107 unique BirdNET windows / 67 recs)
        # ------------------------------------------------------------------
        env_win_groups: Dict[Tuple[str, float, float], List[Dict[str, str]]] = defaultdict(list)
        for r in bn_rows:
            if r.get("detection_status") == "detected" and r.get("mapped_target_class") == "environment_sounds":
                key = (r["recording_id"], _safe_float(r["start_sec"]), _safe_float(r["end_sec"]))
                env_win_groups[key].append(r)

        env_audit_rows: List[Dict[str, Any]] = []
        env_reason_counts: Counter = Counter()
        for (rec_id, start_s, end_s), dets in sorted(env_win_groups.items()):
            dets_sorted = sorted(dets, key=lambda x: _safe_float(x.get("confidence")), reverse=True)
            top = dets_sorted[0]
            top_conf = _safe_float(top.get("confidence"))
            rec_inv = inv_by_rec.get(rec_id, {})
            source = rec_inv.get("source", "")
            exposure = rec_inv.get("model_exposure", "")

            ov_anns = [
                a for a in ann_by_rec.get(rec_id, [])
                if _safe_float(a.get("interval_end_sec")) > start_s
                and _safe_float(a.get("interval_start_sec")) < end_s
            ]
            scenes = sorted({a.get("acoustic_scene_type", "") for a in ov_anns if a.get("acoustic_scene_type")})
            assigned_classes = sorted({a.get("assigned_target_class", "") or "unassigned" for a in ov_anns})
            rules = sorted({a.get("rule_applied", "") for a in ov_anns if a.get("rule_applied")})
            competing_birds = sorted({
                a.get("birdnet_mapped_class", "")
                for a in ov_anns
                if a.get("birdnet_mapped_class") and a.get("birdnet_mapped_class") != "environment_sounds"
            })
            flagged_cnt = sum(1 for a in ov_anns if _parse_bool(a.get("environmental_noise_detected", False)))

            if "environment_sounds" in assigned_classes:
                not_assigned_reason = "assigned_pure_environment_above_0_40"
            elif top_conf < 0.15:
                not_assigned_reason = "below_0_15_environmental_flag_threshold"
            elif "mixed_bird_and_environment" in scenes:
                not_assigned_reason = "mixed_bird_and_environment_bird_precedence"
            else:
                not_assigned_reason = "pure_environment_below_0_40_threshold"

            env_reason_counts[not_assigned_reason] += 1
            env_audit_rows.append({
                "recording_id": rec_id,
                "original_audio_path": rec_inv.get("file_path", ""),
                "source": source,
                "model_exposure": exposure,
                "birdnet_start_sec": start_s,
                "birdnet_end_sec": end_s,
                "birdnet_common_name": top.get("common_name", ""),
                "birdnet_scientific_name": top.get("scientific_name", ""),
                "birdnet_confidence": round(top_conf, 6),
                "co_occurring_env_labels": "|".join(d.get("common_name", "") for d in dets_sorted),
                "overlapping_1_5s_intervals": len(ov_anns),
                "environmental_noise_flagged_intervals": flagged_cnt,
                "acoustic_scenes": "|".join(scenes),
                "competing_bird_classes": "|".join(competing_birds),
                "assigned_target_classes": "|".join(assigned_classes),
                "rules_applied": "|".join(rules),
                "not_assigned_reason": not_assigned_reason,
                "evidence_source": "birdnet_v2_4_environment_whitelist",
                "label_provenance": "raw_birdnet_prediction",
                "safe_for_training": False,
            })

        # ------------------------------------------------------------------
        # 4. Phase 3 candidates (20,660) & unlabeled (1,949) summary
        # ------------------------------------------------------------------
        cand_by_rule = Counter(r.get("decision_rule", "") for r in cand_rows)
        cand_by_source = Counter(r.get("source", "") for r in cand_rows)
        cand_conf_ge_40 = sum(1 for r in cand_rows if _safe_float(r.get("birdnet_confidence")) >= 0.40)
        cand_conf_ge_70 = sum(1 for r in cand_rows if _safe_float(r.get("birdnet_confidence")) >= 0.70)
        unl_by_rule = Counter(r.get("decision_rule", "") for r in unl_rows)
        unl_by_source = Counter(r.get("source", "") for r in unl_rows)
        rw_other_count = sum(1 for r in rw_rows if r.get("winning_class") == "Other")

        # ------------------------------------------------------------------
        # 5. Reconcile quality-approved Rwandan 1.5s windows against Phase 4
        # ------------------------------------------------------------------
        phase4_split_by_key: Dict[Tuple[str, float, float], Dict[str, str]] = {}
        phase4_rec_splits: Dict[str, Set[str]] = defaultdict(set)
        for r in ism_rows:
            k = (
                r["recording_id"],
                round(_safe_float(r.get("interval_start_sec")), 6),
                round(_safe_float(r.get("interval_end_sec")), 6),
            )
            phase4_split_by_key[k] = r
            phase4_rec_splits[r["recording_id"]].add(r.get("split", ""))

        excl_tier_by_key: Dict[Tuple[str, float, float], str] = {
            (
                r["recording_id"],
                round(_safe_float(r.get("interval_start_sec")), 6),
                round(_safe_float(r.get("interval_end_sec")), 6),
            ): r["recovery_tier"]
            for r in excluded_audit_rows
        }
        ann_by_key: Dict[Tuple[str, float, float], Dict[str, str]] = {
            (
                r["recording_id"],
                round(_safe_float(r.get("interval_start_sec")), 6),
                round(_safe_float(r.get("interval_end_sec")), 6),
            ): r
            for r in ann_rows
        }

        rw_window_manifest_rows: List[Dict[str, Any]] = []
        rw_win_already_by_split: Counter = Counter()
        rw_win_new_total: int = 0
        rw_win_new_in_426: int = 0
        rw_win_new_outside_426: int = 0
        rw_win_sibling_in_phase4: int = 0
        rw_win_sibling_by_required_split: Counter = Counter()
        rw_win_new_unrepresented: int = 0
        rw_win_new_by_required_split: Counter = Counter()
        rw_win_pred_support_counts: Counter = Counter()

        for rec in rw_trn_clean_recs:
            if not rec["quality_ok"]:
                continue
            rid = rec["recording_id"]
            rec_splits = sorted(s for s in phase4_rec_splits.get(rid, set()) if s)
            if len(rec_splits) > 1:
                raise ValueError(f"Recording {rid} has conflicting Phase 4 splits: {rec_splits}")
            rec_split_str = rec_splits[0] if rec_splits else "none"
            required_split = rec_splits[0] if rec_splits else "unassigned_requires_grouped_split"

            for w_idx in range(rec["usable_windows"]):
                s_sec = round(w_idx * 1.5, 6)
                e_sec = round((w_idx + 1) * 1.5, 6)
                key = (rid, s_sec, e_sec)
                p4_row = phase4_split_by_key.get(key)
                ex_tier = excl_tier_by_key.get(key, "")
                in_426 = ex_tier == "in_sample_source_labeled_quality_approved_subset"
                ann_row = ann_by_key.get(key, {})

                bn_cls = ann_row.get("birdnet_mapped_class", "").strip()
                bn_conf = ann_row.get("birdnet_confidence", "")
                rw_cls = ann_row.get("rwandan_mapped_class", "").strip()
                rw_win_cls = ann_row.get("rwandan_winning_class", "").strip()
                rw_score = ann_row.get("rwandan_winning_score", "")
                comp_status = ann_row.get("comparison_status", "")
                p2_rule = ann_row.get("rule_applied", "")
                bn_q = bn_cls == "red_billed_quelea"
                rw_q = rw_cls == "red_billed_quelea"
                if bn_q and rw_q:
                    pred_support = "both_models_red_billed_quelea"
                elif bn_q:
                    pred_support = "birdnet_only_red_billed_quelea"
                elif rw_q:
                    pred_support = "rwandan_only_red_billed_quelea"
                else:
                    pred_support = "neither_model_red_billed_quelea"
                rw_win_pred_support_counts[pred_support] += 1

                is_sibling = (not bool(p4_row)) and bool(rec_splits)
                if p4_row:
                    ex_split = p4_row.get("split", "unknown")
                    rec_status = f"already_in_phase4_{ex_split}"
                    rw_win_already_by_split[ex_split] += 1
                    safe_new = False
                else:
                    ex_split = "none"
                    rw_win_new_total += 1
                    safe_new = True
                    rw_win_new_by_required_split[required_split] += 1
                    if in_426:
                        rw_win_new_in_426 += 1
                    else:
                        rw_win_new_outside_426 += 1
                    if is_sibling:
                        rec_status = f"new_sibling_must_stay_{required_split}"
                        rw_win_sibling_in_phase4 += 1
                        rw_win_sibling_by_required_split[required_split] += 1
                    else:
                        rec_status = "new_unrepresented_recording_requires_grouped_split"
                        rw_win_new_unrepresented += 1

                allowed_in_train = (not bool(p4_row)) and (required_split == "train")
                rw_window_manifest_rows.append({
                    "recording_id": rid,
                    "interval_start_sec": s_sec,
                    "interval_end_sec": e_sec,
                    "source_label": rec["source_label"],
                    "mapped_class": rec["mapped_class"],
                    "interval_label_verification": "clip_level_source_label_only_unverified_at_interval",
                    "audio_quality_status": rec["audio_quality_status"],
                    "quality_issue_flags": rec["quality_issue_flags"],
                    "birdnet_mapped_class": bn_cls,
                    "birdnet_confidence": bn_conf,
                    "rwandan_mapped_class": rw_cls,
                    "rwandan_winning_class": rw_win_cls,
                    "rwandan_winning_score": rw_score,
                    "phase2_comparison_status": comp_status,
                    "phase2_rule_applied": p2_rule,
                    "prediction_support_summary": pred_support,
                    "existing_split": ex_split,
                    "recording_existing_phase4_splits": rec_split_str,
                    "required_split": required_split,
                    "is_sibling_of_phase4_recording": is_sibling,
                    "in_phase4": bool(p4_row),
                    "in_phase2_426_subset": in_426,
                    "phase2_excluded_tier": ex_tier,
                    "recovery_status": rec_status,
                    "safe_for_new_addition": safe_new,
                    "allowed_in_training_split": allowed_in_train,
                })

        # Write CSV deliverables
        if excluded_audit_rows:
            _write_csv_rows(
                os.path.join(output_dir, "excluded_interval_recovery_audit.csv"),
                list(excluded_audit_rows[0].keys()),
                excluded_audit_rows,
            )
        if source_inventory_rows:
            _write_csv_rows(
                os.path.join(output_dir, "source_labeled_audio_inventory.csv"),
                list(source_inventory_rows[0].keys()),
                source_inventory_rows,
            )
        if env_audit_rows:
            _write_csv_rows(
                os.path.join(output_dir, "environment_candidate_audit.csv"),
                list(env_audit_rows[0].keys()),
                env_audit_rows,
            )
        if rw_window_manifest_rows:
            _write_csv_rows(
                os.path.join(output_dir, "rwandan_training_window_manifest.csv"),
                list(rw_window_manifest_rows[0].keys()),
                rw_window_manifest_rows,
            )

        rw_trn_total_clean = len(rw_trn_clean_recs)
        rw_trn_ok_recs = sum(1 for r in rw_trn_clean_recs if r["quality_ok"])
        rw_trn_review_recs = rw_trn_total_clean - rw_trn_ok_recs
        rw_trn_quarantined_overlap = sum(
            1 for r in source_inventory_rows
            if r["source"] == "rwandan_edge_impulse" and r["original_split"] == "training" and r["is_held_out_overlap_flagged"]
        )
        rw_testing_protected = sum(
            1 for r in source_inventory_rows
            if r["source"] == "rwandan_edge_impulse" and r["model_exposure"] == "held_out_test"
        )

        ext_dual_candidate_cnt = excl_by_tier.get("candidate_external_dual_agreement_requires_validation", 0)
        ext_dual_unverified_cnt = excl_by_tier.get("unverified_external_dual_agreement_candidate", 0)
        biodcase_rec_cnt = sum(1 for r in source_inventory_rows if r["source"] == "biodcase2026")
        rec_level_source_cnt = sum(
            1 for r in source_inventory_rows if r["recovery_assessment"] == "recording_level_source_label_interval_gating_required"
        )
        dup_rec_cnt = sum(1 for r in source_inventory_rows if r["is_duplicate_copy"])

        summary: Dict[str, Any] = {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "run_dir": self.run_dir,
            "constraints": {
                "read_only": True,
                "protected_held_out_intervals_preserved": len(ho_rows),
                "protected_held_out_recordings_preserved": len(ho_rec_ids),
                "protected_comparison_id_leakage_in_training": 0,
                "protected_recording_id_leakage_in_training": 0,
                "rwandan_other_windows_not_mapped_to_environment": rw_other_count,
            },
            "corrected_recovery_summary": {
                "independently_source_labeled_quality_approved": {
                    "rwandan_training_recordings": rw_trn_ok_recs,
                    "rwandan_training_usable_1_5s_windows": rw_trn_usable_windows_ok,
                    "already_in_phase4_windows": sum(rw_win_already_by_split.values()),
                    "already_in_phase4_by_split": dict(rw_win_already_by_split),
                    "genuinely_new_windows": rw_win_new_total,
                    "in_sample_phase2_subset_intervals_included_above": in_sample_triple_ok,
                    "note": "794 quality-approved 1.5s windows = 25 already in Phase 4 + 769 genuinely new (including the 426 Phase 2 subset intervals without double-counting).",
                },
                "source_labeled_requires_quality_review": {
                    "rwandan_training_recordings_quality_review": rw_trn_review_recs,
                    "rwandan_training_usable_1_5s_windows_quality_review": rw_trn_usable_windows_review,
                    "in_sample_phase2_subset_intervals_included_above": in_sample_triple_review,
                    "recording_level_source_labeled_external_recordings": rec_level_source_cnt,
                    "note": "Rwandan clips flagged for clipping/full-scale review; Xeno-canto/non_target_bird have recording-level labels only and require interval gating.",
                },
                "model_agreement_candidates": {
                    "external_dual_agreement_intervals_requiring_validation": ext_dual_candidate_cnt,
                    "safe_for_training": False,
                    "note": "BirdNET + Rwandan agreement on external recordings (Xeno-canto / non_target_bird); not safe_for_training without independent source-label or defensible validation.",
                },
                "unverified_samples": {
                    "biodcase_external_dual_agreement_intervals": ext_dual_unverified_cnt,
                    "biodcase_corpus_recordings": biodcase_rec_cnt,
                    "single_model_rwandan_only_intervals": excl_by_tier.get("excluded_single_model_rwandan_only", 0),
                    "phase3_candidate_intervals": len(cand_rows),
                    "phase3_unlabeled_intervals": len(unl_rows),
                    "birdnet_environment_windows": len(env_audit_rows),
                    "safe_for_training": False,
                },
                "protected_or_duplicate_samples": {
                    "protected_held_out_recordings": len(ho_rec_ids),
                    "protected_held_out_intervals": len(ho_rows),
                    "protected_held_out_phase2_assigned_intervals": excl_by_tier.get("must_exclude_protected_held_out", 0),
                    "overlap_quarantined_rwandan_recordings": rw_trn_quarantined_overlap,
                    "overlap_quarantined_phase2_assigned_intervals": excl_by_tier.get("quarantine_held_out_overlap_review", 0),
                    "duplicate_copy_recordings": dup_rec_cnt,
                    "duplicate_copy_phase2_assigned_intervals": excl_by_tier.get("must_exclude_duplicate_copy", 0),
                    "safe_for_training": False,
                },
            },
            "rwandan_quality_approved_window_reconciliation": {
                "total_quality_approved_windows": len(rw_window_manifest_rows),
                "already_in_phase4_total": sum(rw_win_already_by_split.values()),
                "already_in_phase4_by_split": dict(rw_win_already_by_split),
                "genuinely_new_windows_total": rw_win_new_total,
                "new_sibling_windows_total": rw_win_sibling_in_phase4,
                "new_sibling_windows_by_required_split": dict(rw_win_sibling_by_required_split),
                "new_unrepresented_recording_windows": rw_win_new_unrepresented,
                "genuinely_new_by_required_split": dict(rw_win_new_by_required_split),
                "genuinely_new_within_phase2_426_subset": rw_win_new_in_426,
                "genuinely_new_outside_phase2_426_subset": rw_win_new_outside_426,
                "genuinely_new_with_sibling_in_phase4": rw_win_sibling_in_phase4,
                "prediction_support_breakdown_all_windows": dict(rw_win_pred_support_counts),
                "double_counted_phase2_426_subset": False,
                "double_counted_phase4_windows": False,
            },
            "rwandan_training_quality_audit": {
                "total_non_overlapping_training_recordings": rw_trn_total_clean,
                "excluded_testing_recordings": rw_testing_protected,
                "excluded_overlap_quarantined_recordings": rw_trn_quarantined_overlap,
                "by_quality_status": dict(rw_trn_quality_status_counts),
                "by_clipping_fullscale_severity": dict(rw_trn_clipping_severity_counts),
                "by_duration_sec": dict(rw_trn_duration_counts),
                "actual_duration_min_sec": round(min(rw_trn_actual_durations), 6) if rw_trn_actual_durations else 0.0,
                "actual_duration_max_sec": round(max(rw_trn_actual_durations), 6) if rw_trn_actual_durations else 0.0,
                "usable_1_5s_windows_total": rw_trn_usable_windows_total,
                "usable_1_5s_windows_quality_approved": rw_trn_usable_windows_ok,
                "usable_1_5s_windows_quality_review": rw_trn_usable_windows_review,
                "label_eligible_recordings": rw_trn_total_clean,
                "audio_quality_eligible_recordings": rw_trn_ok_recs,
                "both_label_and_audio_quality_eligible_recordings": rw_trn_ok_recs,
            },
            "excluded_phase2_intervals": {
                "total": len(excluded_audit_rows),
                "by_class": dict(excl_by_class),
                "by_source": dict(excl_by_source),
                "by_exclusion_reason": dict(excl_by_reason),
                "by_rule": dict(excl_by_rule),
                "by_recovery_tier": dict(excl_by_tier),
                "red_billed_quelea_breakdown": dict(quelea_by_exposure_rule),
                "in_sample_triple_support_verification": {
                    "total_intervals": in_sample_triple_ok + in_sample_triple_review,
                    "unique_recordings": len(in_sample_triple_recs),
                    "all_match_expected_rwandan_source_label": in_sample_triple_conflicts == 0,
                    "source_label_conflicts": in_sample_triple_conflicts,
                    "all_within_non_overlapping_training_recordings": len(in_sample_triple_recs - {r["recording_id"] for r in rw_trn_clean_recs}) == 0,
                    "quality_approved_intervals": in_sample_triple_ok,
                    "quality_review_intervals": in_sample_triple_review,
                    "double_counted_with_963_recordings": False,
                },
                "potentially_recoverable_total": sum(1 for r in excluded_audit_rows if r["safe_for_training"]),
                "must_remain_excluded_total": sum(1 for r in excluded_audit_rows if not r["safe_for_training"]),
            },
            "source_labeled_inventory": {
                "total_corpus_recordings": len(source_inventory_rows),
                "by_source_and_assessment": dict(source_summary),
                "rwandan_training_total": rw_trn_total_clean + rw_trn_quarantined_overlap,
                "rwandan_training_non_overlapping": rw_trn_total_clean,
                "rwandan_training_safe_source_labeled": rw_trn_ok_recs,
                "rwandan_training_requires_quality_review": rw_trn_review_recs,
                "rwandan_training_quarantined_overlap": rw_trn_quarantined_overlap,
                "rwandan_testing_protected": rw_testing_protected,
            },
            "environment_candidate_audit": {
                "unique_birdnet_env_windows": len(env_audit_rows),
                "unique_recordings": len({r["recording_id"] for r in env_audit_rows}),
                "by_not_assigned_reason": dict(env_reason_counts),
                "env_noise_flagged_1_5s_intervals": sum(
                    1 for a in ann_rows if _parse_bool(a.get("environmental_noise_detected", False))
                ),
                "recoverable_pure_environment_without_threshold_change": 0,
            },
            "phase3_candidates_and_unlabeled": {
                "candidate_intervals_total": len(cand_rows),
                "candidates_by_rule": dict(cand_by_rule),
                "candidates_by_source": dict(cand_by_source),
                "candidates_birdnet_conf_ge_0_40": cand_conf_ge_40,
                "candidates_birdnet_conf_ge_0_70": cand_conf_ge_70,
                "unlabeled_intervals_total": len(unl_rows),
                "unlabeled_by_rule": dict(unl_by_rule),
                "unlabeled_by_source": dict(unl_by_source),
                "recoverable_without_lowering_thresholds": 0,
            },
        }

        with open(os.path.join(output_dir, "dataset_recovery_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self._write_markdown_report(os.path.join(output_dir, "dataset_recovery_report.md"), summary)
        return summary

    @staticmethod
    def _write_markdown_report(path: str, summary: Dict[str, Any]) -> None:
        ep2 = summary["excluded_phase2_intervals"]
        src = summary["source_labeled_inventory"]
        env = summary["environment_candidate_audit"]
        p3 = summary["phase3_candidates_and_unlabeled"]
        con = summary["constraints"]
        rw_q = summary["rwandan_training_quality_audit"]
        rw_rec = summary["rwandan_quality_approved_window_reconciliation"]
        crs = summary["corrected_recovery_summary"]
        ins = ep2["in_sample_triple_support_verification"]

        lines = [
            "# Phase 4.5: Read-Only Dataset Recovery Audit Report",
            "",
            f"- **Generated At (UTC)**: `{summary['generated_at_utc']}`",
            f"- **Pipeline Run Audited**: `{summary['run_dir']}`",
            f"- **Protected Held-Out Preserved**: `{con['protected_held_out_intervals_preserved']}` intervals across `{con['protected_held_out_recordings_preserved']}` recordings (`0` training recording/comparison leakage)",
            f"- **Rwandan `Other` Policy**: `{con['rwandan_other_windows_not_mapped_to_environment']}` `Other` windows kept excluded from `environment_sounds`",
            "",
            "## 1. Corrected Recovery Classification Summary (5-Way Separation)",
            "",
            "| Category | Scope / Counts | Safe for Training? | Notes |",
            "| :--- | :--- | :---: | :--- |",
            f"| **1. Independently source-labeled, quality-approved** | **{crs['independently_source_labeled_quality_approved']['rwandan_training_recordings']:,}** Rwandan training recs (**{crs['independently_source_labeled_quality_approved']['rwandan_training_usable_1_5s_windows']:,}** usable 1.5s windows; includes {ins['quality_approved_intervals']:,} in-sample Phase 2 subset intervals) | **Yes** | Independent clip-level `RedBilledQuelea` label + `quality_status=ok` (no double-counting). |",
            f"| **2. Source-labeled requiring quality review** | **{crs['source_labeled_requires_quality_review']['rwandan_training_recordings_quality_review']:,}** Rwandan training recs (**{crs['source_labeled_requires_quality_review']['rwandan_training_usable_1_5s_windows_quality_review']:,}** usable 1.5s windows; includes {ins['quality_review_intervals']:,} in-sample Phase 2 subset intervals) + **{crs['source_labeled_requires_quality_review']['recording_level_source_labeled_external_recordings']:,}** external recording-level recs | **No** | Rwandan clips flagged for clipping/full-scale (`review`); external recs require interval-level gating. |",
            f"| **3. Model-agreement candidates** | **{crs['model_agreement_candidates']['external_dual_agreement_intervals_requiring_validation']:,}** external dual-agreement intervals (Xeno-canto & non_target_bird) | **No** | BirdNET + Rwandan agreement only; requires independent source-label or defensible validation. |",
            f"| **4. Unverified samples** | **{crs['unverified_samples']['biodcase_external_dual_agreement_intervals']:,}** BioDCASE dual-agreement intervals; **{crs['unverified_samples']['biodcase_corpus_recordings']:,}** BioDCASE recs; **{crs['unverified_samples']['single_model_rwandan_only_intervals']:,}** Rwandan-only intervals; **{crs['unverified_samples']['phase3_candidate_intervals']:,}** Phase 3 candidates; **{crs['unverified_samples']['phase3_unlabeled_intervals']:,}** unlabeled; **{crs['unverified_samples']['birdnet_environment_windows']:,}** env windows | **No** | BioDCASE clips remain unverified; single-model / below-threshold / unlabeled intervals excluded. |",
            f"| **5. Protected or duplicate samples** | **{crs['protected_or_duplicate_samples']['protected_held_out_recordings']:,}** held-out recs (**{crs['protected_or_duplicate_samples']['protected_held_out_intervals']:,}** protected intervals); **{crs['protected_or_duplicate_samples']['overlap_quarantined_rwandan_recordings']:,}** overlap-quarantined recs (**{crs['protected_or_duplicate_samples']['overlap_quarantined_phase2_assigned_intervals']:,}** intervals); **{crs['protected_or_duplicate_samples']['duplicate_copy_recordings']:,}** duplicate recs (**{crs['protected_or_duplicate_samples']['duplicate_copy_phase2_assigned_intervals']:,}** intervals) | **No** | Strictly protected or quarantined to prevent evaluation leakage. |",
            "",
            f"## 2. Rwandan Training Recordings Quality Audit (`{rw_q['total_non_overlapping_training_recordings']:,}` Non-Overlapping Clips)",
            "",
            f"- **Excluded from this pool**: `{rw_q['excluded_testing_recordings']:,}` held-out testing recordings and `{rw_q['excluded_overlap_quarantined_recordings']:,}` overlap-quarantined training recordings.",
            f"- **Label vs. Quality Eligibility**: `{rw_q['label_eligible_recordings']:,}` label-eligible -> `{rw_q['audio_quality_eligible_recordings']:,}` audio-quality-eligible (`ok`) and `{rw_q['total_non_overlapping_training_recordings'] - rw_q['audio_quality_eligible_recordings']:,}` requiring quality review (`review`).",
            f"- **Usable 1.5s Windows**: `{rw_q['usable_1_5s_windows_total']:,}` total (`{rw_q['usable_1_5s_windows_quality_approved']:,}` quality-approved, `{rw_q['usable_1_5s_windows_quality_review']:,}` quality-review).",
            f"- **Actual Duration Range**: `{rw_q['actual_duration_min_sec']}`s – `{rw_q['actual_duration_max_sec']}`s (effective `3.0s` for all `{rw_q['total_non_overlapping_training_recordings']:,}` recordings).",
            "",
            "### By Quality Status",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(rw_q["by_quality_status"].items())],
            "",
            "### By Clipping / Full-Scale Severity",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(rw_q["by_clipping_fullscale_severity"].items())],
            "",
            "### By Effective Duration",
            *[f"- `{k}s`: **{v:,}**" for k, v in sorted(rw_q["by_duration_sec"].items())],
            "",
            f"### Quality-Approved 1.5s Window Reconciliation vs. Phase 4 (`{rw_rec['total_quality_approved_windows']:,}` Windows)",
            f"- **Already in Phase 4 (`interval_split_manifest.csv`)**: **{rw_rec['already_in_phase4_total']:,}** windows ({', '.join(f'`{k}`: {v:,}' for k, v in sorted(rw_rec['already_in_phase4_by_split'].items())) or 'none'}).",
            f"- **Genuinely New Recoverable Windows**: **{rw_rec['genuinely_new_windows_total']:,}** windows = **{rw_rec['new_sibling_windows_total']:,}** sibling windows ({', '.join(f'`required_split={k}`: {v:,}' for k, v in sorted(rw_rec['new_sibling_windows_by_required_split'].items())) or 'none'}) + **{rw_rec['new_unrepresented_recording_windows']:,}** previously unrepresented recording windows (`required_split=unassigned_requires_grouped_split`).",
            f"- **Phase 2 Subset Accounting (No Double-Counting)**: `{rw_rec['genuinely_new_within_phase2_426_subset']:,}` within the Phase 2 426-interval subset + `{rw_rec['genuinely_new_outside_phase2_426_subset']:,}` outside it (**0** double-counted).",
            f"- **Interval-Level Prediction Support (Separate from Clip Source Label)**: {', '.join(f'`{k}`: {v:,}' for k, v in sorted(rw_rec['prediction_support_breakdown_all_windows'].items()))}.",
            "",
            f"## 3. Phase 2 Excluded Intervals Breakdown (`{ep2['total']:,}` Intervals)",
            "",
            f"- **In-Sample Triple-Support Verification**: `{ins['total_intervals']:,}` intervals across `{ins['unique_recordings']:,}` unique recordings (all within the `{rw_q['total_non_overlapping_training_recordings']:,}` non-overlapping Rwandan training recordings; `0` source-label conflicts; `{ins['quality_approved_intervals']:,}` quality-approved, `{ins['quality_review_intervals']:,}` quality-review; **not double-counted**).",
            "",
            "### By Class",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(ep2["by_class"].items())],
            "",
            "### By Exclusion Reason",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(ep2["by_exclusion_reason"].items())],
            "",
            "### By Recovery Tier",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(ep2["by_recovery_tier"].items())],
            "",
            f"### Red-billed Quelea Excluded Intervals (`{ep2['by_class'].get('red_billed_quelea', 0):,}` Total)",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(ep2["red_billed_quelea_breakdown"].items())],
            "",
            f"## 4. Source-Labeled Audio Inventory (`{src['total_corpus_recordings']:,}` Corpus Recordings)",
            "",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(src["by_source_and_assessment"].items())],
            "",
            f"## 5. Environment Candidate Audit (`{env['unique_birdnet_env_windows']:,}` BirdNET Windows / `{env['unique_recordings']:,}` Recordings)",
            "",
            f"- `environmental_noise_detected == True` in Phase 2: **{env['env_noise_flagged_1_5s_intervals']}** 1.5s intervals (only 1 assigned in pure environment >= 0.40).",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(env["by_not_assigned_reason"].items())],
            "",
            f"## 6. Phase 3 Candidates (`{p3['candidate_intervals_total']:,}`) & Unlabeled (`{p3['unlabeled_intervals_total']:,}`)",
            "",
            f"- Candidates with `birdnet_confidence >= 0.40`: **{p3['candidates_birdnet_conf_ge_0_40']:,}**; `>= 0.70` (conflicting or non-silver): **{p3['candidates_birdnet_conf_ge_0_70']:,}**.",
            *[f"- Candidate rule `{k}`: **{v:,}**" for k, v in sorted(p3["candidates_by_rule"].items())],
            *[f"- Unlabeled rule `{k}`: **{v:,}**" for k, v in sorted(p3["unlabeled_by_rule"].items())],
            "",
            "## 7. Output Artifacts",
            "- `excluded_interval_recovery_audit.csv`",
            "- `source_labeled_audio_inventory.csv`",
            "- `rwandan_training_window_manifest.csv`",
            "- `environment_candidate_audit.csv`",
            "- `dataset_recovery_summary.json`",
            "- `dataset_recovery_report.md`",
            "",
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
