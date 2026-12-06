"""Source-Aware Automatic Pseudo-Labeling Engine (Phase 3).

Analyzes valid previously unassigned intervals from an existing annotation run
using saved BirdNET and Rwandan model predictions without rerunning inference.
Also enforces complete held-out protection across all Phase 2 + Phase 3 intervals
and builds a provenance-verified training manifest (`training_annotations.csv`).
"""

from __future__ import annotations

import csv
import datetime
import json
import logging
import os
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

TARGET_SPECIES: Set[str] = {"red_billed_quelea", "village_weaver", "common_bulbul"}
VALID_TIERS: Set[str] = {"silver", "candidate", "unlabeled", "phase2_assigned_protected"}
EXCLUDED_STATUSES: Set[str] = {
    "insufficient_audio",
    "insufficient",
    "inference_failed",
    "failed",
}

# Phase 2 rules that establish independent BirdNET evidence on in-sample recordings
# without depending on Rwandan model predictions.
PHASE2_IN_SAMPLE_INDEPENDENT_BIRDNET_RULES: Set[str] = {
    "RULE_SINGLE_MODEL_BIRDNET_STRONG",
    "RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG",
    "RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG",
}

# Established Phase 2 source-aware rules on external recordings that do NOT depend on
# Rwandan OOD predictions (only BirdNET-supported or positive environmental sound rules).
PHASE2_EXTERNAL_VALID_RULES: Set[str] = {
    "RULE_BIRDNET_SUPPORT_OVER_MIXED_OTHER",
    "RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER",
    "RULE_SINGLE_MODEL_BIRDNET_STRONG",
    "RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG",
    "RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG",
    "RULE_POSITIVE_ENVIRONMENT_ASSIGNED",
}


@dataclass
class PseudoLabelDecision:
    recording_id: str
    comparison_id: str
    interval_start_sec: float
    interval_end_sec: float
    source: str
    source_label: str
    model_exposure: str
    birdnet_scientific_name: str
    birdnet_common_name: str
    birdnet_confidence: float
    birdnet_mapped_class: str
    birdnet_candidates_json: str
    rwandan_winning_class: str
    rwandan_winning_score: float
    rwandan_mapped_class: str
    rwandan_score_bulbul: float
    rwandan_score_chubbs_cis: float
    rwandan_score_comwaxbill: float
    rwandan_score_other: float
    rwandan_score_red_billed_quelea: float
    rwandan_score_village_weaver: float
    rwandan_score_wbrchat: float
    rwandan_score_yellow_fronted_canary: float
    rwandan_all_scores_json: str
    acoustic_scene_type: str
    comparison_status: str
    original_unassigned_reason: str
    assigned_pseudo_class: str
    label_tier: str
    decision_rule: str
    decision_rationale: str
    training_eligible: bool
    candidate_classes_json: str = "[]"
    is_pseudo_label: bool = True
    label_provenance: str = "machine_pseudo_label"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingAnnotationRecord:
    recording_id: str
    comparison_id: str
    interval_start_sec: float
    interval_end_sec: float
    assigned_class: str
    source: str
    source_label: str
    model_exposure: str
    label_provenance: str
    annotation_origin: str
    original_decision_rule: str
    training_eligibility: bool
    is_pseudo_label: bool
    is_machine_generated: bool
    is_human_verified: bool
    birdnet_scientific_name: str
    birdnet_common_name: str
    birdnet_confidence: float
    birdnet_mapped_class: str
    rwandan_winning_class: str
    rwandan_winning_score: float
    rwandan_mapped_class: str
    acoustic_scene_type: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PseudoLabelingResult:
    decisions: List[PseudoLabelDecision]
    silver: List[PseudoLabelDecision]
    candidates: List[PseudoLabelDecision]
    unlabeled: List[PseudoLabelDecision]
    protected_held_out: List[PseudoLabelDecision]
    training_annotations: List[TrainingAnnotationRecord]
    excluded_rows: List[Dict[str, Any]]
    already_assigned_count: int
    summary: Dict[str, Any]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def _parse_json_dict(raw: Any) -> Dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _parse_json_list(raw: Any) -> List[Dict[str, Any]]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _get_git_commit(repo_root: Optional[str] = None) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root or os.getcwd(),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


class PseudoLabeler:
    """Applies source-aware automatic pseudo-labeling to unassigned intervals."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
        taxonomy_path: Optional[str] = None,
    ):
        if config is not None:
            raw_cfg = config
        elif config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
        else:
            raw_cfg = {}

        if taxonomy is not None:
            raw_tax = taxonomy
        elif taxonomy_path and os.path.exists(taxonomy_path):
            with open(taxonomy_path, "r", encoding="utf-8") as f:
                raw_tax = json.load(f)
        else:
            raw_tax = {}

        rules_cfg = raw_cfg.get("annotation_rules", raw_cfg)
        self.single_target_thresh = float(rules_cfg.get("single_model_target_threshold", 0.70))
        self.single_nontarget_thresh = float(rules_cfg.get("single_model_nontarget_threshold", 0.60))
        self.env_thresh = float(rules_cfg.get("environment_sound_threshold", 0.40))

        self.target_taxonomy: Set[str] = set(
            raw_tax.get(
                "target_taxonomy",
                [
                    "red_billed_quelea",
                    "village_weaver",
                    "common_bulbul",
                    "non_target_bird",
                    "environment_sounds",
                ],
            )
        )
        self.rwandan_mapping: Dict[str, Dict[str, Any]] = raw_tax.get("rwandan_model_mapping", {})
        self.config_snapshot = {
            "single_model_target_threshold": self.single_target_thresh,
            "single_model_nontarget_threshold": self.single_nontarget_thresh,
            "environment_sound_threshold": self.env_thresh,
            "target_taxonomy": sorted(self.target_taxonomy),
        }

    def _extract_rwandan_scores(self, row: Dict[str, Any]) -> Dict[str, float]:
        parsed = _parse_json_dict(row.get("rwandan_all_scores_json", ""))
        return {
            "Bulbul": _safe_float(row.get("rwandan_score_bulbul", parsed.get("Bulbul", 0.0))),
            "Chubbs_cis": _safe_float(row.get("rwandan_score_chubbs_cis", parsed.get("Chubbs_cis", 0.0))),
            "ComWaxbill": _safe_float(row.get("rwandan_score_comwaxbill", parsed.get("ComWaxbill", 0.0))),
            "Other": _safe_float(row.get("rwandan_score_other", parsed.get("Other", 0.0))),
            "RedBilledQuelea": _safe_float(
                row.get("rwandan_score_red_billed_quelea", parsed.get("RedBilledQuelea", 0.0))
            ),
            "VillageWeaver": _safe_float(
                row.get("rwandan_score_village_weaver", parsed.get("VillageWeaver", 0.0))
            ),
            "WBRchat": _safe_float(row.get("rwandan_score_wbrchat", parsed.get("WBRchat", 0.0))),
            "Yellow-fronted Canary": _safe_float(
                row.get("rwandan_score_yellow_fronted_canary", parsed.get("Yellow-fronted Canary", 0.0))
            ),
        }

    def _build_candidate_classes(
        self,
        exposure: str,
        bn_class: str,
        bn_conf: float,
        bn_cands: List[Dict[str, Any]],
        rw_class: str,
        rw_score: float,
    ) -> List[Dict[str, Any]]:
        """Builds normalized candidate class proposals without combining model confidence scales."""
        proposals: Dict[Tuple[str, str], Dict[str, Any]] = {}

        def _add(cls_name: str, model: str, conf: float, domain_app: str) -> None:
            if not cls_name or cls_name not in self.target_taxonomy:
                return
            key = (cls_name, model)
            if key not in proposals or conf > proposals[key]["confidence"]:
                proposals[key] = {
                    "candidate_class": cls_name,
                    "originating_model": model,
                    "confidence": round(conf, 6),
                    "domain_applicability": domain_app,
                }

        _add(bn_class, "birdnet", bn_conf, "primary_global_avian")
        for cand in bn_cands:
            c_cls = str(cand.get("mapped_class") or cand.get("mapped_target_class") or "").strip()
            c_conf = _safe_float(cand.get("confidence", 0.0))
            _add(c_cls, "birdnet", c_conf, "primary_global_avian")

        if rw_class in self.target_taxonomy:
            if exposure == "external":
                rw_domain = "ood_diagnostic_only"
            elif exposure == "in_sample":
                rw_domain = "in_sample_non_independent"
            elif exposure == "held_out_test":
                rw_domain = "held_out_protected"
            else:
                rw_domain = "unknown"
            _add(rw_class, "rwandan", rw_score, rw_domain)

        return sorted(proposals.values(), key=lambda x: (x["originating_model"], -x["confidence"], x["candidate_class"]))

    def _detect_birdnet_candidate_conflict(
        self,
        primary_class: str,
        candidates: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Returns conflict description if overlapping BirdNET candidates disagree on class above threshold."""
        if not candidates or not primary_class:
            return None
        conflicting_classes: Set[str] = set()
        for cand in candidates:
            c_class = str(cand.get("mapped_class") or cand.get("mapped_target_class") or "").strip()
            c_conf = _safe_float(cand.get("confidence", 0.0))
            if not c_class or c_class == primary_class or c_class not in self.target_taxonomy:
                continue
            if c_class in TARGET_SPECIES and c_conf >= self.single_target_thresh:
                conflicting_classes.add(c_class)
            elif c_class == "non_target_bird" and c_conf >= self.single_nontarget_thresh:
                conflicting_classes.add(c_class)
        if conflicting_classes:
            return f"BirdNET overlapping candidates conflict: {primary_class} vs {sorted(conflicting_classes)}"
        return None

    def _build_protected_phase2_record(self, row: Dict[str, Any]) -> PseudoLabelDecision:
        """Builds a protected held-out record for an already-assigned Phase 2 interval."""
        rw_scores = self._extract_rwandan_scores(row)
        rw_scores_json = str(row.get("rwandan_all_scores_json", "") or json.dumps(rw_scores))
        assigned = str(row.get("assigned_target_class", "") or "").strip()
        rule_applied = str(row.get("rule_applied", "") or "").strip()
        evidence = str(row.get("evidence", "") or "").strip()

        return PseudoLabelDecision(
            recording_id=str(row.get("recording_id", "")),
            comparison_id=str(row.get("comparison_id", "")),
            interval_start_sec=_safe_float(row.get("interval_start_sec", row.get("overlap_start_sec", 0.0))),
            interval_end_sec=_safe_float(row.get("interval_end_sec", row.get("overlap_end_sec", 0.0))),
            source=str(row.get("source", "")),
            source_label=str(row.get("source_label", "")),
            model_exposure=str(row.get("model_exposure", "")),
            birdnet_scientific_name=str(row.get("birdnet_scientific_name", "")),
            birdnet_common_name=str(row.get("birdnet_common_name", "")),
            birdnet_confidence=_safe_float(row.get("birdnet_confidence", 0.0)),
            birdnet_mapped_class=str(row.get("birdnet_mapped_class", "")).strip(),
            birdnet_candidates_json=str(row.get("birdnet_candidates_json", "[]") or "[]"),
            rwandan_winning_class=str(row.get("rwandan_winning_class", "")).strip(),
            rwandan_winning_score=_safe_float(row.get("rwandan_winning_score", 0.0)),
            rwandan_mapped_class=str(row.get("rwandan_mapped_class", "")).strip(),
            rwandan_score_bulbul=rw_scores["Bulbul"],
            rwandan_score_chubbs_cis=rw_scores["Chubbs_cis"],
            rwandan_score_comwaxbill=rw_scores["ComWaxbill"],
            rwandan_score_other=rw_scores["Other"],
            rwandan_score_red_billed_quelea=rw_scores["RedBilledQuelea"],
            rwandan_score_village_weaver=rw_scores["VillageWeaver"],
            rwandan_score_wbrchat=rw_scores["WBRchat"],
            rwandan_score_yellow_fronted_canary=rw_scores["Yellow-fronted Canary"],
            rwandan_all_scores_json=rw_scores_json,
            acoustic_scene_type=str(row.get("acoustic_scene_type", "quiet_background")).strip(),
            comparison_status=str(row.get("comparison_status", "")).strip(),
            original_unassigned_reason=str(row.get("unassigned_reason", "") or "").strip(),
            assigned_pseudo_class=assigned,
            label_tier="phase2_assigned_protected",
            decision_rule=rule_applied,
            decision_rationale=f"Protected held_out_test interval (Phase 2 assigned): {evidence}",
            training_eligible=False,
            candidate_classes_json="[]",
            is_pseudo_label=False,
            label_provenance="phase2_protected_held_out",
        )

    def decide_interval(self, row: Dict[str, Any]) -> PseudoLabelDecision:
        """Evaluates a single valid unassigned interval and returns its PseudoLabelDecision."""
        rec_id = str(row.get("recording_id", ""))
        comp_id = str(row.get("comparison_id", ""))
        start_sec = _safe_float(row.get("interval_start_sec", row.get("overlap_start_sec", 0.0)))
        end_sec = _safe_float(row.get("interval_end_sec", row.get("overlap_end_sec", 0.0)))
        source = str(row.get("source", ""))
        source_label = str(row.get("source_label", ""))
        exposure = str(row.get("model_exposure", ""))

        bn_sci = str(row.get("birdnet_scientific_name", ""))
        bn_com = str(row.get("birdnet_common_name", ""))
        bn_conf = _safe_float(row.get("birdnet_confidence", 0.0))
        bn_class = str(row.get("birdnet_mapped_class", "")).strip()
        bn_cands_raw = str(row.get("birdnet_candidates_json", "[]") or "[]")
        bn_cands = _parse_json_list(bn_cands_raw)

        rw_win = str(row.get("rwandan_winning_class", "")).strip()
        rw_score = _safe_float(row.get("rwandan_winning_score", 0.0))
        rw_class = str(row.get("rwandan_mapped_class", "")).strip()
        rw_scores = self._extract_rwandan_scores(row)
        rw_scores_json = str(row.get("rwandan_all_scores_json", "") or json.dumps(rw_scores))

        scene = str(row.get("acoustic_scene_type", "quiet_background")).strip()
        comp_status = str(row.get("comparison_status", "")).strip()
        orig_reason = str(row.get("unassigned_reason", "")).strip()
        has_bird = _safe_bool(row.get("has_bird_evidence", False))
        has_env = _safe_bool(row.get("has_environmental_evidence", False))

        is_held_out = exposure == "held_out_test"
        is_external = exposure == "external"
        is_in_sample = exposure == "in_sample"

        assigned_class = ""
        tier = "unlabeled"
        rule = "unlabeled_no_defensible_evidence"
        rationale = "No defensible BirdNET or validated evidence meeting pseudo-labeling criteria."

        bn_conflict = self._detect_birdnet_candidate_conflict(bn_class, bn_cands)

        if is_external:
            if bn_conflict:
                tier = "candidate"
                rule = "external_birdnet_candidate_conflict"
                rationale = f"{bn_conflict}; Rwandan scores preserved for diagnostics only."
            elif bn_class in TARGET_SPECIES and bn_conf >= self.single_target_thresh:
                assigned_class = bn_class
                tier = "silver"
                rule = "external_birdnet_target_silver"
                rationale = (
                    f"External recording: BirdNET target '{bn_class}' ({bn_sci}) conf={bn_conf:.4f} "
                    f">= {self.single_target_thresh:.2f}; Rwandan OOD output ignored for decision."
                )
            elif bn_class == "non_target_bird" and bn_conf >= self.single_nontarget_thresh:
                assigned_class = "non_target_bird"
                tier = "silver"
                rule = "external_birdnet_nontarget_silver"
                rationale = (
                    f"External recording: BirdNET non_target_bird ({bn_sci}) conf={bn_conf:.4f} "
                    f">= {self.single_nontarget_thresh:.2f}; Rwandan OOD output ignored for decision."
                )
            elif (
                bn_class == "environment_sounds"
                and bn_conf >= self.env_thresh
                and scene == "pure_environment"
            ):
                assigned_class = "environment_sounds"
                tier = "silver"
                rule = "external_birdnet_environment_silver"
                rationale = (
                    f"External recording: BirdNET environment_sounds ({bn_com}) conf={bn_conf:.4f} "
                    f">= {self.env_thresh:.2f} in pure_environment scene."
                )
            elif bn_class in self.target_taxonomy or has_bird or has_env:
                tier = "candidate"
                rule = "external_birdnet_below_threshold_candidate"
                rationale = (
                    f"External recording: BirdNET evidence '{bn_class or 'unmapped'}' (conf={bn_conf:.4f}) "
                    f"below threshold or non-pure scene ({scene}); preserved as candidate."
                )
            else:
                tier = "unlabeled"
                rule = "external_no_birdnet_evidence"
                rationale = "External recording: no BirdNET class or positive acoustic evidence."

        elif is_in_sample or is_held_out:
            rw_is_other = rw_win == "Other"
            rw_has_bird_class = rw_class in TARGET_SPECIES or rw_class == "non_target_bird"
            conflict_with_rwandan = (
                bool(bn_class)
                and rw_has_bird_class
                and bn_class != rw_class
                and (bn_class in TARGET_SPECIES or rw_class in TARGET_SPECIES)
            )
            birdnet_vs_rw_other = bool(bn_class) and rw_is_other

            if bn_conflict:
                tier = "candidate"
                rule = "rwandan_source_birdnet_candidate_conflict"
                rationale = bn_conflict
            elif conflict_with_rwandan:
                tier = "candidate"
                rule = "rwandan_source_model_disagreement_candidate"
                rationale = (
                    f"Conflict between BirdNET ('{bn_class}', conf={bn_conf:.4f}) and "
                    f"Rwandan model ('{rw_win}' -> '{rw_class}'); preserved as candidate."
                )
            elif birdnet_vs_rw_other:
                tier = "candidate"
                rule = "rwandan_other_ambiguity_candidate"
                rationale = (
                    f"BirdNET ('{bn_class}', conf={bn_conf:.4f}) vs Rwandan 'Other' ambiguity; "
                    "never auto-mapped, preserved as candidate."
                )
            elif bn_class in TARGET_SPECIES and bn_conf >= self.single_target_thresh:
                assigned_class = bn_class
                tier = "silver"
                rule = "in_sample_birdnet_independent_target_silver"
                rationale = (
                    f"Independent BirdNET target '{bn_class}' ({bn_sci}) conf={bn_conf:.4f} "
                    f">= {self.single_target_thresh:.2f}."
                )
            elif bn_class == "non_target_bird" and bn_conf >= self.single_nontarget_thresh:
                assigned_class = "non_target_bird"
                tier = "silver"
                rule = "in_sample_birdnet_independent_nontarget_silver"
                rationale = (
                    f"Independent BirdNET non_target_bird ({bn_sci}) conf={bn_conf:.4f} "
                    f">= {self.single_nontarget_thresh:.2f}."
                )
            elif (
                bn_class == "environment_sounds"
                and bn_conf >= self.env_thresh
                and scene == "pure_environment"
            ):
                assigned_class = "environment_sounds"
                tier = "silver"
                rule = "in_sample_birdnet_independent_environment_silver"
                rationale = (
                    f"Independent BirdNET environment_sounds ({bn_com}) conf={bn_conf:.4f} "
                    f">= {self.env_thresh:.2f} in pure_environment scene."
                )
            elif bn_class in self.target_taxonomy or rw_has_bird_class or rw_is_other or has_bird or has_env:
                tier = "candidate"
                rule = "in_sample_unconfirmed_candidate"
                rationale = (
                    f"Unconfirmed evidence (BirdNET='{bn_class}' conf={bn_conf:.4f}, "
                    f"Rwandan='{rw_win}'); Rwandan in-sample output not treated as independent confirmation."
                )
            else:
                tier = "unlabeled"
                rule = "in_sample_no_evidence"
                rationale = "No defensible BirdNET or Rwandan evidence."
        else:
            tier = "unlabeled"
            rule = "unknown_exposure_unlabeled"
            rationale = f"Unrecognized model_exposure '{exposure}'; left unlabeled."

        training_eligible = (tier == "silver") and (not is_held_out)

        candidate_classes = (
            self._build_candidate_classes(exposure, bn_class, bn_conf, bn_cands, rw_class, rw_score)
            if tier == "candidate"
            else []
        )

        return PseudoLabelDecision(
            recording_id=rec_id,
            comparison_id=comp_id,
            interval_start_sec=start_sec,
            interval_end_sec=end_sec,
            source=source,
            source_label=source_label,
            model_exposure=exposure,
            birdnet_scientific_name=bn_sci,
            birdnet_common_name=bn_com,
            birdnet_confidence=bn_conf,
            birdnet_mapped_class=bn_class,
            birdnet_candidates_json=bn_cands_raw,
            rwandan_winning_class=rw_win,
            rwandan_winning_score=rw_score,
            rwandan_mapped_class=rw_class,
            rwandan_score_bulbul=rw_scores["Bulbul"],
            rwandan_score_chubbs_cis=rw_scores["Chubbs_cis"],
            rwandan_score_comwaxbill=rw_scores["ComWaxbill"],
            rwandan_score_other=rw_scores["Other"],
            rwandan_score_red_billed_quelea=rw_scores["RedBilledQuelea"],
            rwandan_score_village_weaver=rw_scores["VillageWeaver"],
            rwandan_score_wbrchat=rw_scores["WBRchat"],
            rwandan_score_yellow_fronted_canary=rw_scores["Yellow-fronted Canary"],
            rwandan_all_scores_json=rw_scores_json,
            acoustic_scene_type=scene,
            comparison_status=comp_status,
            original_unassigned_reason=orig_reason,
            assigned_pseudo_class=assigned_class,
            label_tier=tier,
            decision_rule=rule,
            decision_rationale=rationale,
            training_eligible=training_eligible,
            candidate_classes_json=json.dumps(candidate_classes),
        )

    def _evaluate_phase2_training_eligibility(
        self, row: Dict[str, Any]
    ) -> Tuple[Optional[TrainingAnnotationRecord], str]:
        """Applies provenance rules to an already-assigned Phase 2 interval."""
        exposure = str(row.get("model_exposure", "")).strip()
        assigned_class = str(row.get("assigned_target_class", "") or "").strip()
        rule_applied = str(row.get("rule_applied", "") or "").strip()

        if exposure == "held_out_test":
            return None, "excluded_held_out_test"

        if assigned_class not in self.target_taxonomy:
            return None, "excluded_invalid_class"

        if exposure == "in_sample":
            if rule_applied not in PHASE2_IN_SAMPLE_INDEPENDENT_BIRDNET_RULES:
                return None, "excluded_in_sample_rwandan_dependent"
            provenance = "phase2_in_sample_birdnet_independent"
        elif exposure == "external":
            if rule_applied not in PHASE2_EXTERNAL_VALID_RULES:
                return None, "excluded_external_rwandan_dependent"
            provenance = "phase2_external_birdnet_supported"
        else:
            return None, "excluded_unknown_exposure"

        rec = TrainingAnnotationRecord(
            recording_id=str(row.get("recording_id", "")),
            comparison_id=str(row.get("comparison_id", "")),
            interval_start_sec=_safe_float(row.get("interval_start_sec", row.get("overlap_start_sec", 0.0))),
            interval_end_sec=_safe_float(row.get("interval_end_sec", row.get("overlap_end_sec", 0.0))),
            assigned_class=assigned_class,
            source=str(row.get("source", "")),
            source_label=str(row.get("source_label", "")),
            model_exposure=exposure,
            label_provenance=provenance,
            annotation_origin="phase2_rule_engine",
            original_decision_rule=rule_applied,
            training_eligibility=True,
            is_pseudo_label=False,
            is_machine_generated=True,
            is_human_verified=False,
            birdnet_scientific_name=str(row.get("birdnet_scientific_name", "")),
            birdnet_common_name=str(row.get("birdnet_common_name", "")),
            birdnet_confidence=_safe_float(row.get("birdnet_confidence", 0.0)),
            birdnet_mapped_class=str(row.get("birdnet_mapped_class", "")).strip(),
            rwandan_winning_class=str(row.get("rwandan_winning_class", "")).strip(),
            rwandan_winning_score=_safe_float(row.get("rwandan_winning_score", 0.0)),
            rwandan_mapped_class=str(row.get("rwandan_mapped_class", "")).strip(),
            acoustic_scene_type=str(row.get("acoustic_scene_type", "quiet_background")).strip(),
        )
        return rec, "included"

    def run_on_run_dir(
        self,
        run_dir: str,
        output_subdir: str = os.path.join("final", "pseudo_labeling"),
    ) -> PseudoLabelingResult:
        """Loads saved annotations & comparisons from run_dir, runs pseudo-labeling, and exports outputs."""
        ann_path = os.path.join(run_dir, "final", "automated_annotations.csv")
        comp_path = os.path.join(run_dir, "comparison", "model_comparison.csv")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"Missing automated_annotations.csv at {ann_path}")

        comp_scores_by_id: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(comp_path):
            with open(comp_path, "r", encoding="utf-8") as f:
                for crow in csv.DictReader(f):
                    cid = crow.get("comparison_id", "")
                    if cid:
                        comp_scores_by_id[cid] = crow

        decisions: List[PseudoLabelDecision] = []
        protected_phase2_held_out: List[PseudoLabelDecision] = []
        training_annotations: List[TrainingAnnotationRecord] = []
        phase2_training_exclusion_counts: Counter = Counter()
        phase2_external_excluded_by_rule: Counter = Counter()
        excluded_rows: List[Dict[str, Any]] = []
        already_assigned_count = 0
        seen_unassigned_keys: Set[Tuple[str, str, float, float]] = set()
        held_out_recording_ids: Set[str] = set()

        with open(ann_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid = str(row.get("comparison_id", "") or "")
                if cid and cid in comp_scores_by_id:
                    crow = comp_scores_by_id[cid]
                    for k in (
                        "rwandan_score_bulbul",
                        "rwandan_score_chubbs_cis",
                        "rwandan_score_comwaxbill",
                        "rwandan_score_other",
                        "rwandan_score_red_billed_quelea",
                        "rwandan_score_village_weaver",
                        "rwandan_score_wbrchat",
                        "rwandan_score_yellow_fronted_canary",
                    ):
                        if k not in row and k in crow:
                            row[k] = crow[k]

                exposure = str(row.get("model_exposure", "") or "").strip()
                rec_id = str(row.get("recording_id", "") or "")
                if exposure == "held_out_test":
                    held_out_recording_ids.add(rec_id)

                comp_status = str(row.get("comparison_status", "") or "").strip()
                assigned = str(row.get("assigned_target_class", "") or "").strip()

                if assigned:
                    already_assigned_count += 1
                    if exposure == "held_out_test":
                        protected_phase2_held_out.append(self._build_protected_phase2_record(row))
                        phase2_training_exclusion_counts["excluded_held_out_test"] += 1
                    elif comp_status not in EXCLUDED_STATUSES:
                        t_rec, status = self._evaluate_phase2_training_eligibility(row)
                        if t_rec is not None:
                            training_annotations.append(t_rec)
                        else:
                            phase2_training_exclusion_counts[status] += 1
                            if status == "excluded_external_rwandan_dependent":
                                phase2_external_excluded_by_rule[str(row.get("rule_applied", "") or "")] += 1
                    else:
                        phase2_training_exclusion_counts["excluded_insufficient_or_failed"] += 1
                    continue

                if comp_status in EXCLUDED_STATUSES:
                    excluded_rows.append(row)
                    continue

                key = (
                    rec_id,
                    cid,
                    _safe_float(row.get("interval_start_sec", 0.0)),
                    _safe_float(row.get("interval_end_sec", 0.0)),
                )
                if key in seen_unassigned_keys:
                    raise ValueError(f"Duplicate eligible unassigned interval detected: {key}")
                seen_unassigned_keys.add(key)

                decisions.append(self.decide_interval(row))

        decisions.sort(
            key=lambda d: (d.recording_id, d.interval_start_sec, d.interval_end_sec, d.comparison_id)
        )

        protected_unassigned_held_out = [d for d in decisions if d.model_exposure == "held_out_test"]
        protected_held_out = protected_phase2_held_out + protected_unassigned_held_out
        protected_held_out.sort(
            key=lambda d: (d.recording_id, d.interval_start_sec, d.interval_end_sec, d.comparison_id)
        )

        silver = [d for d in decisions if d.label_tier == "silver" and d.training_eligible]
        candidates = [d for d in decisions if d.label_tier == "candidate" and d.model_exposure != "held_out_test"]
        unlabeled = [d for d in decisions if d.label_tier == "unlabeled" and d.model_exposure != "held_out_test"]

        for s in silver:
            training_annotations.append(
                TrainingAnnotationRecord(
                    recording_id=s.recording_id,
                    comparison_id=s.comparison_id,
                    interval_start_sec=s.interval_start_sec,
                    interval_end_sec=s.interval_end_sec,
                    assigned_class=s.assigned_pseudo_class,
                    source=s.source,
                    source_label=s.source_label,
                    model_exposure=s.model_exposure,
                    label_provenance="phase3_silver_pseudo_label",
                    annotation_origin="phase3_pseudo_labeling",
                    original_decision_rule=s.decision_rule,
                    training_eligibility=True,
                    is_pseudo_label=True,
                    is_machine_generated=True,
                    is_human_verified=False,
                    birdnet_scientific_name=s.birdnet_scientific_name,
                    birdnet_common_name=s.birdnet_common_name,
                    birdnet_confidence=s.birdnet_confidence,
                    birdnet_mapped_class=s.birdnet_mapped_class,
                    rwandan_winning_class=s.rwandan_winning_class,
                    rwandan_winning_score=s.rwandan_winning_score,
                    rwandan_mapped_class=s.rwandan_mapped_class,
                    acoustic_scene_type=s.acoustic_scene_type,
                )
            )

        training_annotations.sort(
            key=lambda t: (t.recording_id, t.interval_start_sec, t.interval_end_sec, t.comparison_id)
        )

        # Invariant checks: no duplicates and zero held-out leakage into training manifest
        seen_training_keys: Set[Tuple[str, str, float, float]] = set()
        for t in training_annotations:
            if t.model_exposure == "held_out_test" or t.recording_id in held_out_recording_ids:
                raise ValueError(
                    f"Held-out leakage detected in training_annotations: recording_id={t.recording_id}"
                )
            t_key = (t.recording_id, t.comparison_id, t.interval_start_sec, t.interval_end_sec)
            if t_key in seen_training_keys:
                raise ValueError(f"Duplicate interval detected in training_annotations: {t_key}")
            seen_training_keys.add(t_key)

        summary = self._build_summary(
            decisions=decisions,
            silver=silver,
            candidates=candidates,
            unlabeled=unlabeled,
            protected_held_out=protected_held_out,
            protected_phase2_count=len(protected_phase2_held_out),
            protected_unassigned_count=len(protected_unassigned_held_out),
            training_annotations=training_annotations,
            phase2_training_exclusion_counts=dict(sorted(phase2_training_exclusion_counts.items())),
            phase2_external_excluded_by_rule=dict(sorted(phase2_external_excluded_by_rule.items())),
            excluded_rows=excluded_rows,
            already_assigned_count=already_assigned_count,
            run_dir=run_dir,
        )

        out_dir = os.path.join(run_dir, output_subdir)
        self._write_outputs(
            out_dir=out_dir,
            decisions=decisions,
            silver=silver,
            candidates=candidates,
            unlabeled=unlabeled,
            protected_held_out=protected_held_out,
            training_annotations=training_annotations,
            summary=summary,
        )

        return PseudoLabelingResult(
            decisions=decisions,
            silver=silver,
            candidates=candidates,
            unlabeled=unlabeled,
            protected_held_out=protected_held_out,
            training_annotations=training_annotations,
            excluded_rows=excluded_rows,
            already_assigned_count=already_assigned_count,
            summary=summary,
        )

    def _build_summary(
        self,
        decisions: List[PseudoLabelDecision],
        silver: List[PseudoLabelDecision],
        candidates: List[PseudoLabelDecision],
        unlabeled: List[PseudoLabelDecision],
        protected_held_out: List[PseudoLabelDecision],
        protected_phase2_count: int,
        protected_unassigned_count: int,
        training_annotations: List[TrainingAnnotationRecord],
        phase2_training_exclusion_counts: Dict[str, int],
        phase2_external_excluded_by_rule: Dict[str, int],
        excluded_rows: List[Dict[str, Any]],
        already_assigned_count: int,
        run_dir: str,
    ) -> Dict[str, Any]:
        tier_counts = Counter(d.label_tier for d in decisions)
        silver_class_counts = Counter(d.assigned_pseudo_class for d in silver)
        source_counts = Counter(d.source for d in decisions)
        exposure_counts = Counter(d.model_exposure for d in decisions)
        rule_counts = Counter(d.decision_rule for d in decisions)
        candidate_rule_counts = Counter(d.decision_rule for d in candidates)
        excluded_status_counts = Counter(str(r.get("comparison_status", "")) for r in excluded_rows)

        silver_by_source = Counter(d.source for d in silver)
        silver_by_exposure = Counter(d.model_exposure for d in silver)

        # Candidate class distributions by source and exposure
        cand_by_source: Dict[str, Counter] = defaultdict(Counter)
        cand_by_exposure: Dict[str, Counter] = defaultdict(Counter)
        for c in candidates:
            proposed = _parse_json_list(c.candidate_classes_json)
            for item in proposed:
                cls_name = item.get("candidate_class", "")
                if cls_name:
                    cand_by_source[c.source][cls_name] += 1
                    cand_by_exposure[c.model_exposure][cls_name] += 1

        # Training manifest distributions
        train_by_provenance = Counter(t.label_provenance for t in training_annotations)
        train_by_origin = Counter(t.annotation_origin for t in training_annotations)
        train_by_rule = Counter(t.original_decision_rule for t in training_annotations)
        train_by_class = Counter(t.assigned_class for t in training_annotations)
        train_by_source = Counter(t.source for t in training_annotations)
        train_by_exposure = Counter(t.model_exposure for t in training_annotations)

        bn_confs_silver = [d.birdnet_confidence for d in silver if d.birdnet_confidence > 0]
        conf_stats = {}
        if bn_confs_silver:
            bn_confs_silver_sorted = sorted(bn_confs_silver)
            n = len(bn_confs_silver_sorted)
            conf_stats = {
                "count": n,
                "min": round(bn_confs_silver_sorted[0], 4),
                "median": round(bn_confs_silver_sorted[n // 2], 4),
                "mean": round(sum(bn_confs_silver_sorted) / n, 4),
                "max": round(bn_confs_silver_sorted[-1], 4),
            }

        return {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "run_dir": os.path.abspath(run_dir),
            "git_commit": _get_git_commit(),
            "config_snapshot": self.config_snapshot,
            "counts": {
                "already_assigned_in_phase2": already_assigned_count,
                "excluded_insufficient_or_failed": len(excluded_rows),
                "excluded_by_status": dict(sorted(excluded_status_counts.items())),
                "eligible_unassigned_analyzed": len(decisions),
                "tier_counts": dict(sorted(tier_counts.items())),
                "silver_training_eligible": len(silver),
                "candidate_non_held_out": len(candidates),
                "unlabeled_non_held_out": len(unlabeled),
                "protected_held_out_total": len(protected_held_out),
                "protected_held_out_phase2_assigned": protected_phase2_count,
                "protected_held_out_phase3_unassigned": protected_unassigned_count,
                "training_annotations_total": len(training_annotations),
            },
            "silver_class_distribution": dict(sorted(silver_class_counts.items())),
            "silver_by_source": dict(sorted(silver_by_source.items())),
            "silver_by_exposure": dict(sorted(silver_by_exposure.items())),
            "eligible_by_source": dict(sorted(source_counts.items())),
            "eligible_by_exposure": dict(sorted(exposure_counts.items())),
            "decision_rule_counts": dict(sorted(rule_counts.items())),
            "candidate_reason_counts": dict(sorted(candidate_rule_counts.items())),
            "candidate_class_distribution_by_source": {
                k: dict(sorted(v.items())) for k, v in sorted(cand_by_source.items())
            },
            "candidate_class_distribution_by_exposure": {
                k: dict(sorted(v.items())) for k, v in sorted(cand_by_exposure.items())
            },
            "training_manifest": {
                "total": len(training_annotations),
                "by_provenance": dict(sorted(train_by_provenance.items())),
                "by_annotation_origin": dict(sorted(train_by_origin.items())),
                "by_original_decision_rule": dict(sorted(train_by_rule.items())),
                "by_class": dict(sorted(train_by_class.items())),
                "by_source": dict(sorted(train_by_source.items())),
                "by_exposure": dict(sorted(train_by_exposure.items())),
                "phase2_excluded_counts": phase2_training_exclusion_counts,
                "phase2_external_excluded_by_rule": phase2_external_excluded_by_rule,
            },
            "silver_birdnet_confidence_stats": conf_stats,
        }

    def _write_csv(self, path: str, rows: List[Any], dataclass_cls: Any) -> None:
        fieldnames = list(dataclass_cls.__dataclass_fields__.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r.to_dict())

    def _write_outputs(
        self,
        out_dir: str,
        decisions: List[PseudoLabelDecision],
        silver: List[PseudoLabelDecision],
        candidates: List[PseudoLabelDecision],
        unlabeled: List[PseudoLabelDecision],
        protected_held_out: List[PseudoLabelDecision],
        training_annotations: List[TrainingAnnotationRecord],
        summary: Dict[str, Any],
    ) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self._write_csv(os.path.join(out_dir, "pseudo_label_decisions.csv"), decisions, PseudoLabelDecision)
        self._write_csv(os.path.join(out_dir, "silver_annotations.csv"), silver, PseudoLabelDecision)
        self._write_csv(os.path.join(out_dir, "candidate_annotations.csv"), candidates, PseudoLabelDecision)
        self._write_csv(os.path.join(out_dir, "unlabeled_intervals.csv"), unlabeled, PseudoLabelDecision)
        self._write_csv(os.path.join(out_dir, "protected_held_out.csv"), protected_held_out, PseudoLabelDecision)
        self._write_csv(
            os.path.join(out_dir, "training_annotations.csv"), training_annotations, TrainingAnnotationRecord
        )

        with open(os.path.join(out_dir, "pseudo_label_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        c = summary["counts"]
        tm = summary["training_manifest"]
        lines = [
            "# Phase 3: Source-Aware Automatic Pseudo-Labeling Report",
            "",
            f"- **Run Directory**: `{summary['run_dir']}`",
            f"- **Git Commit**: `{summary['git_commit']}`",
            f"- **Generated At (UTC)**: `{summary['generated_at_utc']}`",
            "",
            "## Summary Counts",
            "",
            f"- Already assigned in Phase 2: **{c['already_assigned_in_phase2']}**",
            f"- Excluded (insufficient audio / inference failed): **{c['excluded_insufficient_or_failed']}**",
            f"- Eligible unassigned intervals analyzed: **{c['eligible_unassigned_analyzed']}**",
            f"- Silver pseudo-labels (training-eligible): **{c['silver_training_eligible']}**",
            f"- Candidate annotations (non-held-out): **{c['candidate_non_held_out']}**",
            f"- Unlabeled intervals (non-held-out): **{c['unlabeled_non_held_out']}**",
            f"- Protected held-out intervals (total): **{c['protected_held_out_total']}** "
            f"(Phase 2 assigned: {c['protected_held_out_phase2_assigned']}, "
            f"Phase 3 unassigned: {c['protected_held_out_phase3_unassigned']})",
            f"- Training-ready dataset manifest (`training_annotations.csv`): **{c['training_annotations_total']}**",
            "",
            "## Training Manifest Breakdown",
            "",
            "### By Provenance",
        ]
        for k, v in tm["by_provenance"].items():
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "### By Class"])
        for k, v in tm["by_class"].items():
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "### By Source"])
        for k, v in tm["by_source"].items():
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "### By Exposure"])
        for k, v in tm["by_exposure"].items():
            lines.append(f"- `{k}`: {v}")
        lines.extend(["", "### Phase 2 Intervals Excluded from Training"])
        for k, v in tm["phase2_excluded_counts"].items():
            lines.append(f"- `{k}`: {v}")

        lines.extend(["", "## Silver Pseudo-Label Class Distribution", ""])
        for cls_name, cnt in summary["silver_class_distribution"].items():
            lines.append(f"- `{cls_name}`: {cnt}")

        lines.extend(["", "## Candidate Class Distribution by Source", ""])
        for src_name, dist in summary["candidate_class_distribution_by_source"].items():
            lines.append(f"- `{src_name}`: {dist}")

        lines.extend(["", "## Candidate Class Distribution by Exposure", ""])
        for exp_name, dist in summary["candidate_class_distribution_by_exposure"].items():
            lines.append(f"- `{exp_name}`: {dist}")

        lines.extend(["", "## Decision Rule Breakdown", ""])
        for r_name, cnt in summary["decision_rule_counts"].items():
            lines.append(f"- `{r_name}`: {cnt}")

        with open(os.path.join(out_dir, "pseudo_label_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
