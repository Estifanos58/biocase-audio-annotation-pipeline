"""Configurable Rule-Based Annotation Engine.

Translates aligned dual-model comparison outputs into standardized automated annotations,
applying formal decision rules without hardcoded heuristics.
Ensures transparent reasoning, documents evidence, preserves unassigned cases,
and guards against improper assignment of environment_sounds.
Explicitly distinguishes bird_activity from environmental_noise, preserving simultaneous
bird and environmental evidence in mixed acoustic scenes without allowing environmental
conditions to override positive bird detections.
"""

import csv
import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from ..comparison.model_comparator import ComparisonRecord

logger = logging.getLogger(__name__)


@dataclass
class AnnotationRecord:
    recording_id: str
    interval_start_sec: float
    interval_end_sec: float
    temporal_overlap_sec: float
    temporal_iou: float
    shorter_window_coverage: float
    assigned_target_class: str  # One of the 5 taxonomy classes or empty
    unassigned_reason: str
    rule_applied: str
    evidence: str
    comparison_status: str
    model_exposure: str
    birdnet_scientific_name: str
    birdnet_common_name: str
    birdnet_confidence: float
    birdnet_mapped_class: str
    birdnet_candidates_json: str
    rwandan_winning_class: str
    rwandan_winning_score: float
    rwandan_mapped_class: str
    rwandan_all_scores_json: str
    source: str
    source_label: str
    acoustic_scene_type: str = "quiet_background"  # pure_bird, mixed_bird_and_environment, pure_environment, quiet_background
    environmental_conditions: str = ""
    bird_activity_detected: bool = False
    environmental_noise_detected: bool = False
    has_bird_evidence: bool = False
    has_environmental_evidence: bool = False
    comparison_id: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


class RuleEngine:
    def __init__(
        self,
        config: Optional[Dict] = None,
        config_path: Optional[str] = None,
    ):
        if config is not None:
            self.config = config.get("annotation_rules", config)
        elif config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
                self.config = raw_cfg.get("annotation_rules", raw_cfg)
        else:
            self.config = {
                "agreement_target_threshold": 0.40,
                "agreement_nontarget_threshold": 0.30,
                "strong_agreement_threshold": 0.70,
                "single_model_target_threshold": 0.70,
                "single_model_nontarget_threshold": 0.60,
                "other_ambiguity_threshold": 0.60,
                "environment_sound_threshold": 0.40,
                "allow_unverified_environment_assignment": False,
            }

        # Resolve canonical keys and aliases explicitly
        agr_val = None
        for k in ("agreement_target_threshold", "agreement_threshold", "both_models_target_threshold"):
            if k in self.config:
                agr_val = self.config[k]
                break
        self.agr_target_thresh = float(agr_val if agr_val is not None else 0.40)

        self.agr_nontarget_thresh = float(self.config.get("agreement_nontarget_threshold", 0.30))
        self.strong_agr_thresh = float(self.config.get("strong_agreement_threshold", 0.70))
        self.single_target_thresh = float(self.config.get("single_model_target_threshold", 0.70))
        self.single_nontarget_thresh = float(self.config.get("single_model_nontarget_threshold", 0.60))
        self.other_ambiguity_thresh = float(self.config.get("other_ambiguity_threshold", 0.60))

        env_val = None
        for k in ("environment_sound_threshold", "environment_threshold"):
            if k in self.config:
                env_val = self.config[k]
                break
        self.env_threshold = float(env_val if env_val is not None else 0.40)

        self.allow_env = bool(self.config.get("allow_unverified_environment_assignment", False))

    def get_effective_thresholds(self) -> Dict[str, float]:
        """Returns the canonical dictionary of effective thresholds used for decision rules."""
        return {
            "agreement_target_threshold": self.agr_target_thresh,
            "agreement_nontarget_threshold": self.agr_nontarget_thresh,
            "strong_agreement_threshold": self.strong_agr_thresh,
            "single_model_target_threshold": self.single_target_thresh,
            "single_model_nontarget_threshold": self.single_nontarget_thresh,
            "other_ambiguity_threshold": self.other_ambiguity_thresh,
            "environment_sound_threshold": self.env_threshold,
            "both_models_target_threshold": self.agr_target_thresh,  # Backward-compatible alias
        }

    def annotate(self, comp: ComparisonRecord) -> AnnotationRecord:
        """Applies annotation decision rules to an aligned comparison record."""
        b_map = comp.birdnet_mapped_class
        b_conf = comp.birdnet_confidence
        r_map = comp.rwandan_mapped_class
        r_score = comp.rwandan_winning_score
        r_win = comp.rwandan_winning_class

        target_classes = {"red_billed_quelea", "village_weaver", "common_bulbul"}
        valid_bird_classes = target_classes | {"non_target_bird"}

        # Parse BirdNET candidate list
        try:
            candidates = json.loads(comp.birdnet_candidates_json) if comp.birdnet_candidates_json else []
        except Exception:
            candidates = []

        bird_candidates = [
            c for c in candidates
            if c.get("mapped_target_class") in valid_bird_classes and c.get("confidence", 0.0) >= 0.25
        ]
        if b_map in valid_bird_classes and not any(c.get("common_name") == comp.birdnet_common_name for c in bird_candidates):
            bird_candidates.append({
                "scientific_name": comp.birdnet_scientific_name,
                "common_name": comp.birdnet_common_name,
                "confidence": b_conf,
                "mapped_target_class": b_map,
            })

        env_candidates = [
            c for c in candidates
            if c.get("mapped_target_class") == "environment_sounds"
        ]
        if b_map == "environment_sounds" and not any(c.get("common_name") == comp.birdnet_common_name for c in env_candidates):
            env_candidates.append({
                "scientific_name": comp.birdnet_scientific_name,
                "common_name": comp.birdnet_common_name,
                "confidence": b_conf,
                "mapped_target_class": b_map,
            })
        best_env = max(env_candidates, key=lambda c: c.get("confidence", 0.0)) if env_candidates else None
        best_env_conf = best_env.get("confidence", 0.0) if best_env else (b_conf if b_map == "environment_sounds" else 0.0)
        best_env_name = best_env.get("common_name", "") if best_env else (comp.birdnet_common_name if b_map == "environment_sounds" else "")

        env_noise = comp.environmental_conditions
        has_env = comp.has_environmental_evidence or bool(env_noise)
        has_bird = comp.has_bird_evidence or bool(bird_candidates) or (r_map in valid_bird_classes)

        assigned_class = ""
        unassigned_reason = ""
        rule_applied = ""
        evidence = ""
        bird_detected = False
        env_detected = has_env
        acoustic_scene = comp.acoustic_scene_type

        # 0. Insufficient audio (incomplete/severely underfilled window)
        if comp.comparison_status == "insufficient_audio":
            rule_applied = "RULE_INSUFFICIENT_AUDIO"
            assigned_class = ""
            unassigned_reason = "Audio window contains insufficient usable audio (< 0.50s); excluded from model inference"
            evidence = f"Incomplete window: duration {comp.overlap_end_sec - comp.overlap_start_sec:.3f}s < minimum 0.50s"
            acoustic_scene = "unknown"
            bird_detected = False
            env_detected = False

        # 1. Inference failure
        elif comp.comparison_status == "inference_failed":
            rule_applied = "RULE_INFERENCE_FAILURE"
            assigned_class = ""
            unassigned_reason = "Model inference failed on audio segment"
            evidence = f"BirdNET status: {comp.birdnet_detection_status}, Rwandan status: {r_win}"
            acoustic_scene = "unknown"

        # 2. Mixed Acoustic Scene (Simultaneous bird evidence + environmental sound)
        # Guarantees bird evidence is prioritized and never suppressed by environmental sounds
        elif acoustic_scene == "mixed_bird_and_environment" or (has_bird and has_env):
            acoustic_scene = "mixed_bird_and_environment"
            env_detected = True

            # Check if models agree on target bird
            agreed_target = None
            agreed_b_conf = 0.0
            if r_map in target_classes:
                if b_map == r_map:
                    agreed_target = r_map
                    agreed_b_conf = b_conf
                else:
                    for c in bird_candidates:
                        if c.get("mapped_target_class") == r_map:
                            agreed_target = r_map
                            agreed_b_conf = c.get("confidence", 0.0)
                            break

            if agreed_target:
                if agreed_b_conf >= self.agr_target_thresh and r_score >= self.agr_target_thresh:
                    rule_applied = "RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT"
                    assigned_class = agreed_target
                    bird_detected = True
                    evidence = (
                        f"Both models agree on {agreed_target} (BirdNET conf={agreed_b_conf:.3f}, Rwandan score={r_score:.3f}) "
                        f"in mixed acoustic scene with simultaneous environmental noise: {env_noise}"
                    )
                else:
                    rule_applied = "RULE_MIXED_SCENE_BIRD_LOW_CONFIDENCE"
                    assigned_class = ""
                    unassigned_reason = (
                        f"Models indicate {agreed_target} in mixed scene with {env_noise}, "
                        f"but confidence is below target agreement threshold ({self.agr_target_thresh})"
                    )
                    evidence = f"BirdNET conf={agreed_b_conf:.3f}, Rwandan score={r_score:.3f}, Env={env_noise}"
            elif r_map == "non_target_bird" and (b_map == "non_target_bird" or any(c.get("mapped_target_class") == "non_target_bird" for c in bird_candidates)):
                cand_conf = b_conf if b_map == "non_target_bird" else max(c.get("confidence", 0.0) for c in bird_candidates if c.get("mapped_target_class") == "non_target_bird")
                if r_score >= self.agr_nontarget_thresh and cand_conf >= self.agr_nontarget_thresh:
                    rule_applied = "RULE_MIXED_SCENE_NONTARGET_AGREEMENT"
                    assigned_class = "non_target_bird"
                    bird_detected = True
                    evidence = f"Both models agree on non_target_bird despite simultaneous environmental sound: {env_noise}"
                else:
                    rule_applied = "RULE_MIXED_SCENE_NONTARGET_LOW_CONFIDENCE"
                    assigned_class = ""
                    unassigned_reason = f"Non-target bird detected in mixed scene with {env_noise}, but confidence below threshold"
                    evidence = f"BirdNET conf={cand_conf:.3f}, Rwandan score={r_score:.3f}, Env={env_noise}"
            elif r_map in target_classes and r_score >= self.single_target_thresh:
                if comp.source in ("xeno_canto", "biodcase2026", "non_target_bird"):
                    rule_applied = "RULE_EXTERNAL_RWANDAN_OOD"
                    assigned_class = ""
                    unassigned_reason = (
                        f"Rwandan model prediction ({r_win}) is out-of-distribution on external mixed scene ({comp.source}); "
                        "cannot provide single-model annotation"
                    )
                    evidence = f"Rwandan win={r_win}, score={r_score:.3f} (OOD on {comp.source}), Env={env_noise}"
                else:
                    rule_applied = "RULE_MIXED_SCENE_RWANDAN_BIRD_STRONG"
                    assigned_class = r_map
                    bird_detected = True
                    evidence = (
                        f"Strong Rwandan single-model detection of {r_map} (win={r_win}, score={r_score:.3f}) "
                        f"with simultaneous environmental sound: {env_noise}"
                    )
            elif bird_candidates and max(c.get("confidence", 0.0) for c in bird_candidates) >= self.single_target_thresh:
                best_bird = max(bird_candidates, key=lambda c: c.get("confidence", 0.0))
                assigned_class = best_bird.get("mapped_target_class", "")
                bird_detected = True
                rule_applied = "RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG"
                evidence = (
                    f"Strong BirdNET detection of {assigned_class} ({best_bird.get('common_name')}, conf={best_bird.get('confidence'):.3f}) "
                    f"with simultaneous environmental sound: {env_noise}"
                )
            elif b_map in target_classes and r_map in target_classes and b_map != r_map:
                rule_applied = "RULE_TARGET_SPECIES_DISAGREEMENT"
                assigned_class = ""
                unassigned_reason = f"Conflicting target species in mixed scene: BirdNET={b_map}, Rwandan={r_map}"
                evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}, Env={env_noise}"
            else:
                rule_applied = "RULE_MIXED_SCENE_AMBIGUOUS_BIRD"
                assigned_class = ""
                unassigned_reason = f"Mixed acoustic scene with environmental sound ({env_noise}) and inconclusive bird evidence below thresholds"
                evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}, Env={env_noise}"

        # 3. Pure Environmental Sound (No positive bird activity detected)
        elif acoustic_scene == "pure_environment" or (has_env and not has_bird):
            acoustic_scene = "pure_environment"
            env_detected = True
            bird_detected = False
            if best_env_conf >= self.env_threshold:
                rule_applied = "RULE_POSITIVE_ENVIRONMENT_ASSIGNED"
                assigned_class = "environment_sounds"
                evidence = (
                    f"Recognized positive environmental sound detected: {best_env_name} "
                    f"(confidence={best_env_conf:.3f} >= threshold {self.env_threshold:.2f}); "
                    "no bird activity detected"
                )
            else:
                rule_applied = "RULE_ENVIRONMENT_BELOW_CONFIDENCE"
                assigned_class = ""
                unassigned_reason = (
                    f"Recognized positive environmental sound ({best_env_name}, conf={best_env_conf:.3f}) "
                    f"is below environmental threshold ({self.env_threshold:.2f}); left unassigned; no bird activity detected"
                )
                evidence = f"Environmental sound: {best_env_name} (conf={best_env_conf:.3f})"

        # 4. Pure Bird Agreement
        elif comp.comparison_status == "agreement":
            acoustic_scene = "pure_bird"
            bird_detected = True
            if b_map in target_classes:
                if b_conf >= self.agr_target_thresh and r_score >= self.agr_target_thresh:
                    rule_applied = "RULE_AGREEMENT_TARGET"
                    assigned_class = b_map
                    evidence = (
                        f"Both models agree on {b_map} (BirdNET: {comp.birdnet_common_name} "
                        f"conf={b_conf:.3f}, Rwandan: {r_win} score={r_score:.3f})"
                    )
                else:
                    rule_applied = "RULE_AGREEMENT_BELOW_CONFIDENCE"
                    assigned_class = ""
                    unassigned_reason = (
                        f"Models agree on {b_map} but confidence is below target agreement threshold ({self.agr_target_thresh})"
                    )
                    evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}"
            elif b_map == "non_target_bird":
                if b_conf >= self.agr_nontarget_thresh and r_score >= self.agr_nontarget_thresh:
                    rule_applied = "RULE_AGREEMENT_NONTARGET"
                    assigned_class = "non_target_bird"
                    evidence = (
                        f"Both models agree on non_target_bird (BirdNET: {comp.birdnet_common_name} "
                        f"conf={b_conf:.3f}, Rwandan: {r_win} score={r_score:.3f})"
                    )
                else:
                    rule_applied = "RULE_AGREEMENT_NONTARGET_LOW_CONFIDENCE"
                    assigned_class = ""
                    unassigned_reason = "Models agree on non_target_bird but confidence is low"
                    evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}"
            elif b_map == "environment_sounds":
                acoustic_scene = "pure_environment"
                env_detected = True
                bird_detected = False
                if b_conf >= self.env_threshold:
                    rule_applied = "RULE_POSITIVE_ENVIRONMENT_ASSIGNED"
                    assigned_class = "environment_sounds"
                    evidence = (
                        f"Recognized positive environmental sound detected: {comp.birdnet_common_name} "
                        f"(confidence={b_conf:.3f} >= threshold {self.env_threshold:.2f}); "
                        "no bird activity detected"
                    )
                else:
                    rule_applied = "RULE_ENVIRONMENT_BELOW_CONFIDENCE"
                    assigned_class = ""
                    unassigned_reason = (
                        f"Positive environmental sound ({comp.birdnet_common_name}, conf={b_conf:.3f}) "
                        f"is below environmental threshold ({self.env_threshold:.2f}); left unassigned"
                    )
                    evidence = f"BirdNET non-avian tag={comp.birdnet_common_name}, conf={b_conf:.3f}"

        # 5. Target species disagreement
        elif comp.comparison_status == "target_species_disagreement":
            acoustic_scene = "pure_bird"
            bird_detected = True
            rule_applied = "RULE_TARGET_SPECIES_DISAGREEMENT"
            assigned_class = ""
            unassigned_reason = (
                f"Conflicting target species predictions: BirdNET predicted {b_map} ({comp.birdnet_common_name}), "
                f"Rwandan model predicted {r_map} ({r_win})"
            )
            evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}"

        # 6. Target vs Non-target disagreement
        elif comp.comparison_status == "target_vs_nontarget_disagreement":
            acoustic_scene = "pure_bird"
            bird_detected = True
            rule_applied = "RULE_TARGET_VS_NONTARGET_DISAGREEMENT"
            assigned_class = ""
            unassigned_reason = (
                f"Disagreement between target and non-target bird: BirdNET={b_map} ({comp.birdnet_common_name}), "
                f"Rwandan={r_map} ({r_win})"
            )
            evidence = f"BirdNET conf={b_conf:.3f}, Rwandan score={r_score:.3f}"

        # 7. Bird prediction vs mixed Other
        elif comp.comparison_status == "bird_vs_mixed_other":
            acoustic_scene = "pure_bird"
            if b_map in target_classes and b_conf >= self.single_target_thresh:
                rule_applied = "RULE_BIRDNET_SUPPORT_OVER_MIXED_OTHER"
                assigned_class = b_map
                bird_detected = True
                evidence = (
                    f"Strong BirdNET detection of {b_map} ({comp.birdnet_common_name}, conf={b_conf:.3f}) "
                    f"over Rwandan mixed background category 'Other' (score={r_score:.3f})"
                )
            elif b_map == "non_target_bird" and b_conf >= self.single_nontarget_thresh:
                rule_applied = "RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER"
                assigned_class = "non_target_bird"
                bird_detected = True
                evidence = (
                    f"BirdNET detected non-target bird {comp.birdnet_common_name} (conf={b_conf:.3f}) "
                    f"while Rwandan model produced mixed 'Other' (score={r_score:.3f})"
                )
            else:
                rule_applied = "RULE_AMBIGUOUS_BIRD_VS_MIXED_OTHER"
                assigned_class = ""
                unassigned_reason = (
                    f"BirdNET detected {b_map} ({comp.birdnet_common_name}) but confidence ({b_conf:.3f}) "
                    f"insufficient to override Rwandan mixed 'Other' output"
                )
                evidence = f"BirdNET conf={b_conf:.3f}, Rwandan Other score={r_score:.3f}"

        # 8. Single model support
        elif comp.comparison_status == "single_model_support":
            acoustic_scene = comp.acoustic_scene_type if comp.acoustic_scene_type not in ("quiet_background", "unknown") else ("pure_bird" if has_bird else "quiet_background")
            is_external = comp.source in ("xeno_canto", "biodcase2026", "non_target_bird")

            if is_external:
                # Source-Aware Domain Rule: Rwandan model is OOD; only BirdNET is a valid single-model source
                if b_map in target_classes:
                    if b_conf >= self.single_target_thresh:
                        rule_applied = "RULE_SINGLE_MODEL_BIRDNET_STRONG"
                        assigned_class = b_map
                        bird_detected = True
                        evidence = (
                            f"Strong BirdNET single-model support for {b_map} ({comp.birdnet_common_name}, conf={b_conf:.3f} >= {self.single_target_thresh}); "
                            f"Rwandan model is out-of-distribution on {comp.source} (win={r_win}, score={r_score:.3f})"
                        )
                    else:
                        # Do not blindly promote uncalibrated BirdNET outputs
                        rule_applied = "RULE_SINGLE_MODEL_LOW_CONFIDENCE"
                        assigned_class = ""
                        bird_detected = False
                        unassigned_reason = (
                            f"Single-model BirdNET candidate {b_map} ({comp.birdnet_common_name}, conf={b_conf:.3f}) "
                            f"is below single-model decision threshold ({self.single_target_thresh}); preserved as unconfirmed candidate; "
                            f"unvalidated Rwandan closed-set prediction ({r_win}) does not veto"
                        )
                        evidence = f"BirdNET conf={b_conf:.3f}, Rwandan win={r_win} (score={r_score:.3f}, OOD on {comp.source})"
                elif b_map == "non_target_bird":
                    if b_conf >= self.single_nontarget_thresh:
                        rule_applied = "RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG"
                        assigned_class = "non_target_bird"
                        bird_detected = True
                        evidence = (
                            f"Strong BirdNET single-model support for non_target_bird ({comp.birdnet_common_name}, conf={b_conf:.3f}); "
                            f"Rwandan model is out-of-distribution on {comp.source}"
                        )
                    else:
                        rule_applied = "RULE_SINGLE_MODEL_LOW_CONFIDENCE"
                        assigned_class = ""
                        bird_detected = False
                        unassigned_reason = (
                            f"Single-model BirdNET detection of non-target bird ({comp.birdnet_common_name}, conf={b_conf:.3f}) "
                            f"is below non-target decision threshold ({self.single_nontarget_thresh})"
                        )
                        evidence = f"BirdNET conf={b_conf:.3f}"
                else:
                    # Rwandan model cannot provide single-model annotations on external data
                    rule_applied = "RULE_EXTERNAL_RWANDAN_OOD"
                    assigned_class = ""
                    bird_detected = False
                    unassigned_reason = (
                        f"Rwandan model prediction ({r_win}, score={r_score:.3f}) is out-of-distribution "
                        f"on external recording ({comp.source}); cannot provide single-model annotation"
                    )
                    evidence = f"Rwandan win={r_win}, score={r_score:.3f} (OOD on {comp.source})"

            else:
                # In-domain Rwandan evaluations
                if b_map in target_classes and b_conf >= self.single_target_thresh:
                    rule_applied = "RULE_SINGLE_MODEL_BIRDNET_STRONG"
                    assigned_class = b_map
                    bird_detected = True
                    evidence = (
                        f"Strong BirdNET single-model support for {b_map} ({comp.birdnet_common_name}, conf={b_conf:.3f}); "
                        f"Rwandan model had no primary target detection (win={r_win}, score={r_score:.3f})"
                    )
                elif b_map == "non_target_bird" and b_conf >= self.single_nontarget_thresh:
                    rule_applied = "RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG"
                    assigned_class = "non_target_bird"
                    bird_detected = True
                    evidence = (
                        f"Strong BirdNET single-model support for non_target_bird ({comp.birdnet_common_name}, conf={b_conf:.3f}); "
                        f"Rwandan model had no primary target detection"
                    )
                elif r_map in target_classes and r_score >= self.single_target_thresh:
                    rule_applied = "RULE_SINGLE_MODEL_RWANDAN_STRONG"
                    assigned_class = r_map
                    bird_detected = True
                    evidence = (
                        f"Strong Rwandan single-model support for {r_map} ({r_win}, score={r_score:.3f}); "
                        f"BirdNET returned no detection in this interval"
                    )
                elif r_map == "non_target_bird" and r_score >= self.single_nontarget_thresh:
                    rule_applied = "RULE_SINGLE_MODEL_RWANDAN_NONTARGET_STRONG"
                    assigned_class = "non_target_bird"
                    bird_detected = True
                    evidence = (
                        f"Strong Rwandan single-model support for non_target_bird ({r_win}, score={r_score:.3f}); "
                        f"BirdNET returned no detection in this interval"
                    )
                else:
                    active_model = "BirdNET" if b_map else "Rwandan"
                    active_conf = b_conf if b_map else r_score
                    rule_applied = "RULE_SINGLE_MODEL_LOW_CONFIDENCE"
                    assigned_class = ""
                    bird_detected = False
                    unassigned_reason = (
                        f"Single model ({active_model}) detection below single-model decision threshold ({self.single_target_thresh})"
                    )
                    evidence = f"Active model confidence={active_conf:.3f}"

        # 9. No detection
        elif comp.comparison_status == "no_detection":
            if comp.acoustic_scene_type == "pure_bird" or comp.has_bird_evidence:
                acoustic_scene = "pure_bird"
                bird_detected = False
                env_detected = has_env
                rule_applied = "RULE_NO_DETECTION"
                assigned_class = ""
                unassigned_reason = (
                    "Raw bird candidate evidence present below reporting thresholds or unvalidated on external recording; "
                    "candidate evidence preserved without assignment."
                )
                evidence = f"Candidate bird evidence: BirdNET status={comp.birdnet_detection_status} (conf={b_conf:.3f}), Rwandan winning={r_win} (score={r_score:.3f})"
            elif comp.acoustic_scene_type == "pure_environment" or comp.has_environmental_evidence:
                acoustic_scene = "pure_environment"
                bird_detected = False
                env_detected = True
                rule_applied = "RULE_NO_DETECTION"
                assigned_class = ""
                unassigned_reason = "Recognized environmental sound below reporting threshold; left unassigned."
                evidence = f"BirdNET environmental={comp.birdnet_common_name} (conf={b_conf:.3f})"
            elif comp.acoustic_scene_type == "mixed_bird_and_environment":
                acoustic_scene = "mixed_bird_and_environment"
                bird_detected = False
                env_detected = True
                rule_applied = "RULE_NO_DETECTION"
                assigned_class = ""
                unassigned_reason = "Both bird and environmental candidates present below decision thresholds; left unassigned."
                evidence = f"BirdNET status={comp.birdnet_detection_status} (conf={b_conf:.3f}), Rwandan winning={r_win} (score={r_score:.3f}), Env={env_noise}"
            else:
                acoustic_scene = "quiet_background"
                bird_detected = False
                env_detected = False
                rule_applied = "RULE_NO_DETECTION"
                assigned_class = ""
                unassigned_reason = (
                    "Neither model detected a target bird, non-target bird, or recognized positive environmental sound above reporting thresholds; "
                    "uninformative background noise, silence, and auxiliary tokens remain unassigned per methodology."
                )
                evidence = f"BirdNET status={comp.birdnet_detection_status}, Rwandan winning={r_win} (score={r_score:.3f})"

        else:
            rule_applied = "RULE_UNHANDLED_STATE"
            assigned_class = ""
            unassigned_reason = f"Unclassified comparison state: {comp.comparison_status}"
            evidence = f"Status={comp.comparison_status}"

        return AnnotationRecord(
            recording_id=comp.recording_id,
            interval_start_sec=comp.overlap_start_sec,
            interval_end_sec=comp.overlap_end_sec,
            temporal_overlap_sec=comp.temporal_overlap_sec,
            temporal_iou=comp.temporal_iou,
            shorter_window_coverage=comp.shorter_window_coverage,
            assigned_target_class=assigned_class,
            unassigned_reason=unassigned_reason,
            rule_applied=rule_applied,
            evidence=evidence,
            comparison_status=comp.comparison_status,
            model_exposure=comp.model_exposure,
            birdnet_scientific_name=comp.birdnet_scientific_name,
            birdnet_common_name=comp.birdnet_common_name,
            birdnet_confidence=comp.birdnet_confidence,
            birdnet_mapped_class=comp.birdnet_mapped_class,
            birdnet_candidates_json=comp.birdnet_candidates_json,
            rwandan_winning_class=comp.rwandan_winning_class,
            rwandan_winning_score=comp.rwandan_winning_score,
            rwandan_mapped_class=comp.rwandan_mapped_class,
            rwandan_all_scores_json=comp.rwandan_all_scores_json,
            source=comp.source,
            source_label=comp.source_label,
            acoustic_scene_type=acoustic_scene,
            environmental_conditions=env_noise,
            bird_activity_detected=bird_detected,
            environmental_noise_detected=env_detected,
            has_bird_evidence=comp.has_bird_evidence,
            has_environmental_evidence=comp.has_environmental_evidence,
            comparison_id=comp.comparison_id,
        )

    def export_annotations_csv(
        self,
        annotations: List[AnnotationRecord],
        output_csv_path: str,
    ) -> None:
        """Exports annotations to automated_annotations.csv."""
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        fieldnames = [
            "recording_id",
            "interval_start_sec",
            "interval_end_sec",
            "temporal_overlap_sec",
            "temporal_iou",
            "shorter_window_coverage",
            "assigned_target_class",
            "unassigned_reason",
            "rule_applied",
            "evidence",
            "comparison_status",
            "model_exposure",
            "birdnet_scientific_name",
            "birdnet_common_name",
            "birdnet_confidence",
            "birdnet_mapped_class",
            "birdnet_candidates_json",
            "rwandan_winning_class",
            "rwandan_winning_score",
            "rwandan_mapped_class",
            "rwandan_all_scores_json",
            "source",
            "source_label",
            "acoustic_scene_type",
            "environmental_conditions",
            "bird_activity_detected",
            "environmental_noise_detected",
            "has_bird_evidence",
            "has_environmental_evidence",
            "comparison_id",
        ]
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for a in annotations:
                writer.writerow(a.to_dict())
        logger.info("Exported %d automated annotations to %s", len(annotations), output_csv_path)
