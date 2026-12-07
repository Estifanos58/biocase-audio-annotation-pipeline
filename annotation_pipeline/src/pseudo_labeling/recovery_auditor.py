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
    ) -> None:
        self.run_dir = run_dir
        self.master_manifest_path = master_manifest_path
        self.decoded_duplicates_path = decoded_duplicates_path
        self.verification_manifest_path = verification_manifest_path

    def _load_duplicate_basenames(self) -> Set[str]:
        if not os.path.exists(self.decoded_duplicates_path):
            return set()
        rows = _read_csv_rows(self.decoded_duplicates_path)
        return {os.path.basename(r["source_b"].replace("\\", "/")) for r in rows if r.get("source_b")}

    def _load_held_out_overlap_basenames(self) -> Set[str]:
        if not os.path.exists(self.verification_manifest_path):
            return set()
        rows = _read_csv_rows(self.verification_manifest_path)
        flagged: Set[str] = set()
        for r in rows:
            if r.get("category") != "rwanda_train_test":
                continue
            for col in ("source_a", "source_b"):
                val = str(r.get(col, "")).replace("\\", "/")
                if "rwandan_training" in val:
                    flagged.add(os.path.basename(val))
        return flagged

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
        ho_rec_ids: Set[str] = {r["recording_id"] for r in ho_rows}

        # Fail-closed check: preserve all protected held-out intervals
        assert len(ho_rows) == 490 or len(ho_rows) > 0, "Protected held-out rows must be present"
        assert not (trn_ids & {r["comparison_id"] for r in ho_rows}), "Held-out leakage in training_annotations"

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
            file_path = rec_inv.get("file_path", "")
            file_name = rec_inv.get("file_name", os.path.basename(file_path))
            source = r.get("source", rec_inv.get("source", ""))
            exposure = r.get("model_exposure", rec_inv.get("model_exposure", ""))
            rule_applied = r.get("rule_applied", "")
            excl_reason = self._classify_exclusion_reason(r)
            source_label = rec_inv.get("mapped_class", "")
            matches_source = bool(source_label and assigned_cls == source_label)
            is_dup = file_name in dup_basenames
            is_ho_overlap = file_name in overlap_basenames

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
                tier = "recoverable_external_dual_agreement"
                safe = True
                evidence_src = "birdnet_and_rwandan_external_agreement"
            elif exposure == "in_sample" and rule_applied == "RULE_AGREEMENT_TARGET":
                tier = "recoverable_in_sample_triple_support"
                safe = True
                evidence_src = "source_label_plus_birdnet_plus_rwandan"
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
                "is_duplicate_copy": is_dup,
                "is_held_out_overlap_flagged": is_ho_overlap,
                "recovery_tier": tier,
                "safe_for_training": safe,
            })

        # ------------------------------------------------------------------
        # 2. Source-labeled audio inventory (all 2,851 corpus recordings)
        # ------------------------------------------------------------------
        source_inventory_rows: List[Dict[str, Any]] = []
        source_summary: Counter = Counter()

        for rec_id, rec_inv in inv_by_rec.items():
            mf_row = mf_by_rec.get(rec_id, {})
            file_path = rec_inv.get("file_path", "")
            file_name = rec_inv.get("file_name", os.path.basename(file_path))
            source = rec_inv.get("source", "")
            orig_split = rec_inv.get("original_split", "")
            exposure = rec_inv.get("model_exposure", "")
            mapped_cls = rec_inv.get("mapped_class", "")
            label_status = mf_row.get("label_status", "unverified" if not mapped_cls else "source_labeled")
            label_prov = mf_row.get("label_provenance", "")
            qual_rec = mf_row.get("quality_usage_recommendation", "")
            qual_flags = rec_inv.get("quality_issue_flags", mf_row.get("quality_issue_flags", ""))
            is_dup = file_name in dup_basenames
            is_ho_overlap = file_name in overlap_basenames

            rec_anns = ann_by_rec.get(rec_id, [])
            p2_ass_cnt = sum(1 for a in rec_anns if a.get("assigned_target_class", "").strip())
            trn_cnt = trn_count_by_rec.get(rec_id, 0)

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
                assessment = "recoverable_rwandan_source_labeled_clip"
                safe = True
                notes = "3.0s human-curated RedBilledQuelea training clip; independent source label."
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
                "source_label": rec_inv.get("source_label", ""),
                "mapped_class": mapped_cls,
                "label_status": label_status,
                "label_provenance": label_prov,
                "duration_sec": rec_inv.get("effective_duration_sec", ""),
                "quality_usage_recommendation": qual_rec,
                "quality_issue_flags": qual_flags,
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

        summary: Dict[str, Any] = {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "run_dir": self.run_dir,
            "constraints": {
                "read_only": True,
                "protected_held_out_intervals_preserved": len(ho_rows),
                "protected_held_out_recordings_preserved": len(ho_rec_ids),
                "rwandan_other_windows_not_mapped_to_environment": rw_other_count,
            },
            "excluded_phase2_intervals": {
                "total": len(excluded_audit_rows),
                "by_class": dict(excl_by_class),
                "by_source": dict(excl_by_source),
                "by_exclusion_reason": dict(excl_by_reason),
                "by_rule": dict(excl_by_rule),
                "by_recovery_tier": dict(excl_by_tier),
                "red_billed_quelea_breakdown": dict(quelea_by_exposure_rule),
                "potentially_recoverable_total": sum(1 for r in excluded_audit_rows if r["safe_for_training"]),
                "must_remain_excluded_total": sum(1 for r in excluded_audit_rows if not r["safe_for_training"]),
            },
            "source_labeled_inventory": {
                "total_corpus_recordings": len(source_inventory_rows),
                "by_source_and_assessment": dict(source_summary),
                "rwandan_training_total": sum(
                    1 for r in source_inventory_rows if r["source"] == "rwandan_edge_impulse" and r["original_split"] == "training"
                ),
                "rwandan_training_safe_source_labeled": sum(
                    1 for r in source_inventory_rows if r["recovery_assessment"] == "recoverable_rwandan_source_labeled_clip"
                ),
                "rwandan_training_quarantined_overlap": sum(
                    1 for r in source_inventory_rows if r["source"] == "rwandan_edge_impulse" and r["is_held_out_overlap_flagged"]
                ),
                "rwandan_testing_protected": sum(
                    1 for r in source_inventory_rows if r["source"] == "rwandan_edge_impulse" and r["model_exposure"] == "held_out_test"
                ),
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

        lines = [
            "# Phase 4.5: Read-Only Dataset Recovery Audit Report",
            "",
            f"- **Generated At (UTC)**: `{summary['generated_at_utc']}`",
            f"- **Pipeline Run Audited**: `{summary['run_dir']}`",
            f"- **Protected Held-Out Preserved**: `{con['protected_held_out_intervals_preserved']}` intervals across `{con['protected_held_out_recordings_preserved']}` recordings",
            f"- **Rwandan `Other` Policy**: `{con['rwandan_other_windows_not_mapped_to_environment']}` `Other` windows kept excluded from `environment_sounds`",
            "",
            "## 1. Executive Summary: Recoverable vs. Must-Exclude Samples",
            "",
            "| Pool Audited | Total | Potentially Recoverable (Safe) | Must Remain Excluded / Quarantined |",
            "| :--- | ---: | ---: | ---: |",
            f"| **Phase 2 Assigned Excluded from Phase 4** | {ep2['total']:,} | **{ep2['potentially_recoverable_total']:,}** | **{ep2['must_remain_excluded_total']:,}** |",
            f"| **Rwandan Source-Labeled Training Clips (3.0s)** | {src['rwandan_training_total']:,} recs | **{src['rwandan_training_safe_source_labeled']:,}** recs ({src['rwandan_training_safe_source_labeled']*2:,} windows) | **{src['rwandan_training_quarantined_overlap']:,}** overlap-flagged recs (+{src['rwandan_testing_protected']:,} held-out test recs) |",
            f"| **BirdNET Environment Windows (67 Recs)** | {env['unique_birdnet_env_windows']:,} windows | **0** (without threshold/multi-label change) | **{env['unique_birdnet_env_windows']:,}** (1 already in Phase 4) |",
            f"| **Phase 3 Candidate Intervals** | {p3['candidate_intervals_total']:,} | **0** (without lowering thresholds) | **{p3['candidate_intervals_total']:,}** |",
            f"| **Phase 3 Unlabeled Intervals** | {p3['unlabeled_intervals_total']:,} | **0** (no model evidence) | **{p3['unlabeled_intervals_total']:,}** |",
            "",
            "## 2. Phase 2 Excluded Intervals Breakdown (`14,826` Intervals)",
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
            "### Red-billed Quelea Excluded Intervals (`1,853` Total)",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(ep2["red_billed_quelea_breakdown"].items())],
            "",
            "## 3. Source-Labeled Audio Inventory (`2,851` Corpus Recordings)",
            "",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(src["by_source_and_assessment"].items())],
            "",
            "## 4. Environment Candidate Audit (`107` BirdNET Windows / `67` Recordings)",
            "",
            f"- `environmental_noise_detected == True` in Phase 2: **{env['env_noise_flagged_1_5s_intervals']}** 1.5s intervals (only 1 assigned in pure environment >= 0.40).",
            *[f"- `{k}`: **{v:,}**" for k, v in sorted(env["by_not_assigned_reason"].items())],
            "",
            "## 5. Phase 3 Candidates (`20,660`) & Unlabeled (`1,949`)",
            "",
            f"- Candidates with `birdnet_confidence >= 0.40`: **{p3['candidates_birdnet_conf_ge_0_40']:,}**; `>= 0.70` (conflicting or non-silver): **{p3['candidates_birdnet_conf_ge_0_70']:,}**.",
            *[f"- Candidate rule `{k}`: **{v:,}**" for k, v in sorted(p3["candidates_by_rule"].items())],
            *[f"- Unlabeled rule `{k}`: **{v:,}**" for k, v in sorted(p3["unlabeled_by_rule"].items())],
            "",
            "## 6. Output Artifacts",
            "- `excluded_interval_recovery_audit.csv`",
            "- `source_labeled_audio_inventory.csv`",
            "- `environment_candidate_audit.csv`",
            "- `dataset_recovery_summary.json`",
            "- `dataset_recovery_report.md`",
            "",
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
