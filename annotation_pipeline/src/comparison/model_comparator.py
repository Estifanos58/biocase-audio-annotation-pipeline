"""Model Comparison Engine.

Evaluates temporal alignment pairs between BirdNET and the Rwandan Edge Impulse model,
computes agreement/disagreement metrics, analyzes exposure tags, and generates
model_comparison.csv without discarding raw score vectors.
Explicitly identifies and preserves mixed acoustic scenes (simultaneous bird calls
and environmental sounds) so that bird evidence is never suppressed by environmental noise.
"""

import csv
import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from .time_aligner import AlignedWindowPair

logger = logging.getLogger(__name__)


@dataclass
class ComparisonRecord:
    comparison_id: str
    recording_id: str
    file_path: str
    overlap_start_sec: float
    overlap_end_sec: float
    temporal_overlap_sec: float
    temporal_iou: float
    shorter_window_coverage: float
    birdnet_scientific_name: str
    birdnet_common_name: str
    birdnet_confidence: float
    birdnet_mapped_class: str
    birdnet_detection_status: str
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
    comparison_status: str
    agreement: bool
    model_exposure: str
    source: str
    source_label: str
    acoustic_scene_type: str = "quiet_background"  # pure_bird, mixed_bird_and_environment, pure_environment, quiet_background, unknown
    environmental_conditions: str = ""  # e.g., "Engine_Engine (conf=0.620)"
    has_bird_evidence: bool = False
    has_environmental_evidence: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


class ModelComparator:
    def __init__(
        self,
        birdnet_confidence_threshold: float = 0.25,
        rwandan_confidence_threshold: float = 0.50,
    ):
        self.birdnet_threshold = birdnet_confidence_threshold
        self.rwandan_threshold = rwandan_confidence_threshold

    def compare_pair(
        self,
        pair: AlignedWindowPair,
        source: str = "",
        source_label: str = "",
    ) -> ComparisonRecord:
        """Evaluates an aligned window pair and assigns comparison status and acoustic scene metadata."""
        r_pred = pair.rwandan_pred
        b_pred = pair.birdnet_pred

        # Check failures and insufficient audio
        r_insufficient = r_pred is not None and r_pred.status == "insufficient_audio"
        r_failed = r_pred is not None and r_pred.status == "inference_failed"
        b_failed = b_pred is not None and b_pred.detection_status == "inference_failed"

        # Exposure & Domain Applicability
        exposure = r_pred.model_exposure if r_pred else "external"
        is_external_dataset = source in ("xeno_canto", "biodcase2026", "non_target_bird")
        rwandan_applicable = (
            exposure in ("in_sample", "held_out_test")
            or not is_external_dataset
        )

        r_score = r_pred.winning_score if r_pred else 0.0
        r_map = (
            r_pred.mapped_target_class
            if (
                r_pred is not None
                and not r_insufficient
                and not r_failed
                and r_score >= self.rwandan_threshold
            )
            else ""
        )

        if r_insufficient:
            status = "insufficient_audio"
            agreement = False
            acoustic_scene = "unknown"
            env_conditions = ""
            has_bird = False
            has_env = False
        elif r_failed or b_failed or (r_pred is None and b_pred is None):
            status = "inference_failed"
            agreement = False
            acoustic_scene = "unknown"
            env_conditions = ""
            has_bird = False
            has_env = False
        else:
            # BirdNET metrics
            b_conf = b_pred.confidence if b_pred else 0.0
            b_map = b_pred.mapped_target_class if (b_pred and b_conf >= self.birdnet_threshold) else ""
            b_status = b_pred.detection_status if b_pred else "no_detection"

            # Rwandan metrics
            r_win = r_pred.winning_class if r_pred else "none"

            # Detect environmental candidates across primary and all candidates
            env_candidates = []
            candidates = pair.birdnet_candidates or []
            seen_env_keys = set()

            for c in candidates:
                c_map = c.get("mapped_target_class", "")
                c_com = c.get("common_name", "")
                c_conf = c.get("confidence", 0.0)
                if c_map == "environment_sounds" and c_conf >= 0.15:
                    key = (c_com, round(c_conf, 2))
                    if key not in seen_env_keys:
                        seen_env_keys.add(key)
                        env_candidates.append(c)

            if b_pred and b_pred.mapped_target_class == "environment_sounds" and b_conf >= 0.15:
                key = (b_pred.common_name, round(b_conf, 2))
                if key not in seen_env_keys:
                    seen_env_keys.add(key)
                    env_candidates.append({
                        "common_name": b_pred.common_name,
                        "confidence": b_conf,
                        "mapped_target_class": "environment_sounds"
                    })

            has_env = len(env_candidates) > 0
            env_conditions = "; ".join(f"{c['common_name']} (conf={c['confidence']:.3f})" for c in env_candidates)

            # Detect bird candidates across primary and all candidates
            bird_candidates = []
            raw_bird_candidates = []
            target_species = {"red_billed_quelea", "village_weaver", "common_bulbul"}
            valid_bird_classes = target_species | {"non_target_bird"}

            for c in candidates:
                c_map = c.get("mapped_target_class", "")
                c_conf = c.get("confidence", 0.0)
                if c_map in valid_bird_classes:
                    if c_conf >= 0.05:
                        raw_bird_candidates.append(c)
                    if c_conf >= self.birdnet_threshold:
                        bird_candidates.append(c)

            if b_pred and b_pred.mapped_target_class in valid_bird_classes:
                if b_conf >= 0.05 and not any(c.get("common_name") == b_pred.common_name for c in raw_bird_candidates):
                    raw_bird_candidates.append({
                        "common_name": b_pred.common_name,
                        "confidence": b_conf,
                        "mapped_target_class": b_pred.mapped_target_class
                    })
                if b_conf >= self.birdnet_threshold and not any(c.get("common_name") == b_pred.common_name for c in bird_candidates):
                    bird_candidates.append({
                        "common_name": b_pred.common_name,
                        "confidence": b_conf,
                        "mapped_target_class": b_pred.mapped_target_class
                    })

            has_bird = bool(raw_bird_candidates) or (r_map in valid_bird_classes) or (b_map in valid_bird_classes)

            # Assign acoustic scene type
            if has_bird and has_env:
                acoustic_scene = "mixed_bird_and_environment"
            elif has_bird and not has_env:
                acoustic_scene = "pure_bird"
            elif not has_bird and has_env:
                acoustic_scene = "pure_environment"
            else:
                acoustic_scene = "quiet_background"

            # Check status categories with mixed-scene & source-aware fusion
            if is_external_dataset:
                # Source-Aware Domain Rule: On external datasets (Xeno-canto, BioDCASE),
                # Rwandan closed-set outputs are unvalidated / OOD and MUST NOT veto BirdNET target candidates.
                # 1. Consensus: If both models independently detect the exact same target class
                if (b_map in valid_bird_classes) and r_map and b_map == r_map:
                    status = "agreement"
                    agreement = True
                elif r_map and any(c.get("mapped_target_class") == r_map for c in bird_candidates):
                    status = "agreement"
                    agreement = True
                # 2. Both models detect different TARGET species -> genuine target disagreement
                elif b_map in target_species and r_map in target_species and b_map != r_map:
                    status = "target_species_disagreement"
                    agreement = False
                # 3. BirdNET detects target, Rwandan predicts non-target/Other -> NO VETO!
                # Treated as single-model support for BirdNET (Rwandan OOD non-target ignored)
                elif (b_map in valid_bird_classes) or bird_candidates:
                    if r_win == "Other":
                        status = "bird_vs_mixed_other"
                    else:
                        status = "single_model_support"
                    agreement = False
                # 4. Pure environmental sound scene
                elif acoustic_scene == "pure_environment":
                    status = "pure_environment"
                    agreement = False
                # 5. No validated detection (Rwandan OOD output cannot claim single-model support on external data)
                else:
                    status = "no_detection"
                    agreement = False

            # Internal / In-Domain Rwandan Acoustic Scenes
            elif acoustic_scene == "mixed_bird_and_environment":
                # Check if models agree on bird identity
                # Case 1: Primary birdnet agrees with rwandan
                if b_map and r_map and b_map == r_map:
                    status = "agreement"
                    agreement = True
                # Case 2: Primary birdnet was environmental sound, but candidate birdnet agrees with rwandan
                elif r_map and any(c.get("mapped_target_class") == r_map for c in bird_candidates):
                    status = "agreement"
                    agreement = True
                # Case 3: Bird disagreement
                elif r_map and bird_candidates and not any(c.get("mapped_target_class") == r_map for c in bird_candidates):
                    first_b_bird = bird_candidates[0].get("mapped_target_class", "")
                    if first_b_bird in target_species and r_map in target_species:
                        status = "target_species_disagreement"
                    else:
                        status = "target_vs_nontarget_disagreement"
                    agreement = False
                # Case 4: Strong Rwandan bird detection, no BirdNET bird candidate (only environmental noise)
                elif r_map and not bird_candidates:
                    status = "single_model_support"
                    agreement = False
                # Case 5: BirdNET bird candidate, Rwandan Other/none
                elif bird_candidates and not r_map:
                    if r_win == "Other":
                        status = "bird_vs_mixed_other"
                    else:
                        status = "single_model_support"
                    agreement = False
                else:
                    status = "single_model_support"
                    agreement = False

            # Pure environmental sound scene (positive environmental evidence, no bird evidence)
            elif acoustic_scene == "pure_environment":
                status = "pure_environment"
                agreement = False

            # Pure bird or standard comparison in native Rwandan domain
            elif b_map and r_map:
                if b_map == r_map:
                    status = "agreement"
                    agreement = True
                else:
                    if b_map in target_species and r_map in target_species:
                        status = "target_species_disagreement"
                        agreement = False
                    else:
                        status = "target_vs_nontarget_disagreement"
                        agreement = False
            elif b_map and r_win == "Other":
                status = "bird_vs_mixed_other"
                agreement = False
            elif b_map and not r_map:
                status = "single_model_support"
                agreement = False
            elif not b_map and r_map:
                status = "single_model_support"
                agreement = False
            elif not b_map and not r_map and has_env:
                status = "pure_environment"
                agreement = False
            else:
                status = "no_detection"
                agreement = False

        # Build raw scores JSON
        r_scores_dict = {
            "Bulbul": r_pred.bulbul_score if r_pred else 0.0,
            "Chubbs_cis": r_pred.chubbs_cis_score if r_pred else 0.0,
            "ComWaxbill": r_pred.comwaxbill_score if r_pred else 0.0,
            "Other": r_pred.other_score if r_pred else 0.0,
            "RedBilledQuelea": r_pred.red_billed_quelea_score if r_pred else 0.0,
            "VillageWeaver": r_pred.village_weaver_score if r_pred else 0.0,
            "WBRchat": r_pred.wbrchat_score if r_pred else 0.0,
            "Yellow-fronted Canary": r_pred.yellow_fronted_canary_score if r_pred else 0.0,
        }

        exposure = r_pred.model_exposure if r_pred else "external"

        return ComparisonRecord(
            comparison_id=pair.comparison_id,
            recording_id=pair.recording_id,
            file_path=pair.file_path,
            overlap_start_sec=pair.overlap_start_sec,
            overlap_end_sec=pair.overlap_end_sec,
            temporal_overlap_sec=pair.temporal_overlap_sec,
            temporal_iou=pair.temporal_iou,
            shorter_window_coverage=pair.shorter_window_coverage,
            birdnet_scientific_name=b_pred.scientific_name if b_pred else "none",
            birdnet_common_name=b_pred.common_name if b_pred else "none",
            birdnet_confidence=b_pred.confidence if b_pred else 0.0,
            birdnet_mapped_class=b_pred.mapped_target_class if b_pred else "",
            birdnet_detection_status=b_pred.detection_status if b_pred else "no_detection",
            birdnet_candidates_json=json.dumps(pair.birdnet_candidates or []),
            rwandan_winning_class=r_pred.winning_class if r_pred else "none",
            rwandan_winning_score=r_pred.winning_score if r_pred else 0.0,
            rwandan_mapped_class=r_map,
            rwandan_score_bulbul=r_scores_dict["Bulbul"],
            rwandan_score_chubbs_cis=r_scores_dict["Chubbs_cis"],
            rwandan_score_comwaxbill=r_scores_dict["ComWaxbill"],
            rwandan_score_other=r_scores_dict["Other"],
            rwandan_score_red_billed_quelea=r_scores_dict["RedBilledQuelea"],
            rwandan_score_village_weaver=r_scores_dict["VillageWeaver"],
            rwandan_score_wbrchat=r_scores_dict["WBRchat"],
            rwandan_score_yellow_fronted_canary=r_scores_dict["Yellow-fronted Canary"],
            rwandan_all_scores_json=json.dumps(r_scores_dict),
            comparison_status=status,
            agreement=agreement,
            model_exposure=exposure,
            source=source,
            source_label=source_label,
            acoustic_scene_type=acoustic_scene,
            environmental_conditions=env_conditions,
            has_bird_evidence=has_bird,
            has_environmental_evidence=has_env,
        )

    def export_comparisons_csv(
        self,
        comparisons: List[ComparisonRecord],
        output_csv_path: str,
    ) -> None:
        """Exports comparison records to model_comparison.csv."""
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        fieldnames = [
            "comparison_id",
            "recording_id",
            "file_path",
            "overlap_start_sec",
            "overlap_end_sec",
            "temporal_overlap_sec",
            "temporal_iou",
            "shorter_window_coverage",
            "birdnet_scientific_name",
            "birdnet_common_name",
            "birdnet_confidence",
            "birdnet_mapped_class",
            "birdnet_detection_status",
            "birdnet_candidates_json",
            "rwandan_winning_class",
            "rwandan_winning_score",
            "rwandan_mapped_class",
            "rwandan_score_bulbul",
            "rwandan_score_chubbs_cis",
            "rwandan_score_comwaxbill",
            "rwandan_score_other",
            "rwandan_score_red_billed_quelea",
            "rwandan_score_village_weaver",
            "rwandan_score_wbrchat",
            "rwandan_score_yellow_fronted_canary",
            "rwandan_all_scores_json",
            "comparison_status",
            "agreement",
            "model_exposure",
            "source",
            "source_label",
            "acoustic_scene_type",
            "environmental_conditions",
            "has_bird_evidence",
            "has_environmental_evidence",
        ]
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for c in comparisons:
                writer.writerow(c.to_dict())
        logger.info("Exported %d model comparisons to %s", len(comparisons), output_csv_path)
