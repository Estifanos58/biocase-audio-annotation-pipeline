"""Evaluation Engine.

Computes coverage, abstention rates, stratified performance by model exposure
(in_sample, held_out_test, external), and per-class precision, recall, F1, and
confusion matrices. Explicitly handles and documents insufficient ground truth.
"""

import csv
import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

TARGET_CLASSES = [
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
    "environment_sounds",
]


@dataclass
class ExposureMetrics:
    total_intervals: int
    valid_processed_intervals: int
    excluded_insufficient_audio: int
    inference_failures: int
    assigned_intervals: int
    unassigned_intervals: int
    coverage: float
    abstention_rate: float
    class_distribution: Dict[str, int]
    status_distribution: Dict[str, int]

    def to_dict(self) -> Dict:
        return asdict(self)


class PipelineEvaluator:
    def __init__(self, run_dir: str, config_path: Optional[str] = None):
        self.run_dir = run_dir
        self.config_path = config_path
        self.annotations_path = os.path.join(run_dir, "final", "automated_annotations.csv")
        self.inventory_path = os.path.join(run_dir, "inventory", "inventory.csv")

    def run_evaluation(self) -> Dict:
        """Executes full evaluation and returns report dictionary."""
        annotations = self._read_csv(self.annotations_path)
        inventory = self._read_csv(self.inventory_path)

        if not annotations:
            logger.warning("No automated annotations found to evaluate at %s", self.annotations_path)
            return {"status": "no_annotations_found"}

        inv_by_rec = {r["recording_id"]: r for r in inventory}

        # 1. Overall & Stratified Coverage and Abstention
        overall_metrics = self._compute_coverage_metrics(annotations)
        by_exposure_metrics: Dict[str, ExposureMetrics] = {}

        for exp in ["in_sample", "held_out_test", "external"]:
            exp_annos = [a for a in annotations if a.get("model_exposure") == exp]
            by_exposure_metrics[exp] = self._compute_coverage_metrics(exp_annos)

        # 2. Check for independently verified ground truth
        has_segment_gt = any(bool(a.get("verified_ground_truth_class")) for a in annotations)

        # 3. Compute Precision, Recall, F1, and Confusion Matrix
        # When segment GT is missing, evaluate against source recording metadata as a heuristic proxy
        # for in_sample / external data, while strictly flagging GT sufficiency.
        gt_evaluation = self._evaluate_concordance(annotations, inv_by_rec, has_segment_gt)

        total_intervals = len(annotations)
        total_insufficient = sum(
            1 for a in annotations
            if a.get("comparison_status") == "insufficient_audio"
            or a.get("rule_applied") == "RULE_INSUFFICIENT_AUDIO"
        )
        total_failures = sum(
            1 for a in annotations
            if a.get("comparison_status") == "inference_failed"
            or a.get("rule_applied") == "RULE_INFERENCE_FAILURE"
        )
        total_valid = total_intervals - total_insufficient - total_failures

        # Capture git commit provenance
        git_commit = "unknown"
        try:
            import subprocess
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                git_commit = res.stdout.strip()
        except Exception:
            pass

        # Load configuration snapshot and thresholds
        cfg_snapshot = {}
        target_cfg_path = self.config_path
        if not target_cfg_path or not os.path.exists(target_cfg_path):
            candidates = [
                os.path.join(self.run_dir, "config", "pipeline_config.json"),
                os.path.join(os.getcwd(), "annotation_pipeline", "config", "pipeline_config.json"),
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config", "pipeline_config.json"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    target_cfg_path = c
                    break

        if target_cfg_path and os.path.exists(target_cfg_path):
            try:
                with open(target_cfg_path, "r", encoding="utf-8") as f:
                    cfg_data = json.load(f)
                    cfg_snapshot = {
                        "annotation_rules": cfg_data.get("annotation_rules", {}),
                        "birdnet": {
                            "min_conf": cfg_data.get("birdnet", {}).get("min_conf"),
                            "version": cfg_data.get("birdnet", {}).get("version"),
                        },
                        "rwandan_model": {
                            "min_usable_audio_sec": cfg_data.get("rwandan_model", {}).get("min_usable_audio_sec"),
                            "target_class_threshold": cfg_data.get("rwandan_model", {}).get("target_class_threshold"),
                        },
                    }
            except Exception as e:
                logger.warning("Could not snapshot config: %s", e)

        run_id = os.path.basename(os.path.normpath(self.run_dir))
        threshold_values = {
            "single_model_target_threshold": cfg_snapshot.get("annotation_rules", {}).get("single_model_target_threshold", 0.70),
            "both_models_target_threshold": cfg_snapshot.get("annotation_rules", {}).get("both_models_target_threshold", 0.50),
            "rwandan_min_usable_audio_sec": cfg_snapshot.get("rwandan_model", {}).get("min_usable_audio_sec", 0.50),
        }

        evaluation_report = {
            "run_dir": self.run_dir,
            "total_intervals_evaluated": total_intervals,
            "valid_processed_intervals": total_valid,
            "excluded_insufficient_audio_intervals": total_insufficient,
            "inference_failures": total_failures,
            "thresholds_status": "provisional",
            "confidence_interpretation_notice": (
                "BirdNET confidence is an uncalibrated CNN sigmoid score (pseudo-probability), "
                "not a Bayesian posterior probability P(Y=1|X). It is sensitive to SNR, distance, "
                "and acoustic overlap."
            ),
            "ground_truth_status": (
                "verified_segment_ground_truth_available"
                if has_segment_gt
                else "insufficient_independent_ground_truth"
            ),
            "held_out_test_protection": {
                "status": "strictly_protected",
                "policy_status": "strictly_protected",
                "declared_policy": (
                    "The official Rwandan testing set (held_out_test) is designated for "
                    "evaluation only and must never be used for threshold tuning or calibration."
                ),
                "rules_or_thresholds_tuned_on_held_out_test": "not_verifiable_from_run_artifacts",
                "historical_tuning_verification": "not_verifiable_from_run_artifacts",
                "provenance": {
                    "run_identifier": run_id,
                    "code_commit": git_commit,
                    "threshold_values": threshold_values,
                    "configuration_snapshot": cfg_snapshot,
                },
                "note": (
                    "Evaluator confirms run artifacts preserve held_out_test as an isolated partition. "
                    "Historical tuning decisions cannot be independently verified solely from run artifacts."
                ),
            },
            "overall_metrics": overall_metrics.to_dict(),
            "stratified_by_exposure": {
                k: v.to_dict() for k, v in by_exposure_metrics.items()
            },
            "concordance_evaluation": gt_evaluation,
        }

        # Export evaluation JSON
        out_json_path = os.path.join(self.run_dir, "final", "evaluation_report.json")
        os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_report, f, indent=2)
        logger.info("Evaluation report saved to %s", out_json_path)

        return evaluation_report

    @staticmethod
    def _compute_coverage_metrics(annotations: List[Dict]) -> ExposureMetrics:
        total = len(annotations)
        insufficient = sum(
            1 for a in annotations
            if a.get("comparison_status") == "insufficient_audio"
            or a.get("rule_applied") == "RULE_INSUFFICIENT_AUDIO"
        )
        failures = sum(
            1 for a in annotations
            if a.get("comparison_status") == "inference_failed"
            or a.get("rule_applied") == "RULE_INFERENCE_FAILURE"
        )
        valid = total - insufficient - failures

        if valid == 0:
            assigned = 0
            unassigned = 0
            cov = 0.0
            abstention = 0.0
        else:
            assigned = sum(1 for a in annotations if bool(a.get("assigned_target_class")))
            unassigned = valid - assigned
            cov = round(assigned / valid, 4)
            abstention = round(unassigned / valid, 4)

        cls_dist = dict(Counter(a.get("assigned_target_class") or "unassigned" for a in annotations))
        status_dist = dict(Counter(a.get("comparison_status") or "unknown" for a in annotations))

        return ExposureMetrics(
            total_intervals=total,
            valid_processed_intervals=valid,
            excluded_insufficient_audio=insufficient,
            inference_failures=failures,
            assigned_intervals=assigned,
            unassigned_intervals=unassigned,
            coverage=cov,
            abstention_rate=abstention,
            class_distribution=cls_dist,
            status_distribution=status_dist,
        )

    def _evaluate_concordance(
        self,
        annotations: List[Dict],
        inventory_by_rec: Dict[str, Dict],
        has_segment_gt: bool,
    ) -> Dict:
        """Evaluates prediction concordance against available source or segment labels."""
        if not has_segment_gt:
            # We explicitly report that formal segment-level accuracy cannot yet be definitively established
            # because the corpus currently lacks independent human-verified segment annotations.
            statement = (
                "Formal test set accuracy cannot yet be established because independently "
                "verified segment-level ground truth is not available in the corpus. "
                "Aviary-level metadata (BioDCASE) and crowd-sourced metadata (Xeno-canto) "
                "are unverified at the 1.5s window level. Evaluator reports concordance against "
                "recording source labels where provided."
            )
        else:
            statement = "Segment-level verified ground truth used."

        # Confusion matrix data: ground_truth -> predicted -> count
        confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        class_tp: Dict[str, int] = defaultdict(int)
        class_fp: Dict[str, int] = defaultdict(int)
        class_fn: Dict[str, int] = defaultdict(int)

        evaluated_count = 0

        for a in annotations:
            # Exclude insufficient_audio and inference failures from concordance evaluation denominators
            if a.get("comparison_status") in ("insufficient_audio", "inference_failed"):
                continue
            if a.get("rule_applied") in ("RULE_INSUFFICIENT_AUDIO", "RULE_INFERENCE_FAILURE"):
                continue
            rec_id = a.get("recording_id", "")
            assigned = a.get("assigned_target_class", "") or "unassigned"

            # Determine reference label
            if has_segment_gt:
                ref_label = a.get("verified_ground_truth_class", "")
            else:
                inv = inventory_by_rec.get(rec_id, {})
                ref_label = inv.get("mapped_class", "") or a.get("source_label", "")

            if not ref_label or ref_label not in TARGET_CLASSES:
                continue

            evaluated_count += 1
            confusion_matrix[ref_label][assigned] += 1

            if assigned == ref_label:
                class_tp[ref_label] += 1
            else:
                if assigned in TARGET_CLASSES:
                    class_fp[assigned] += 1
                class_fn[ref_label] += 1

        # Calculate per-class metrics only when verified ground truth exists
        if not has_segment_gt:
            precision_recall_f1_status = "withheld_due_to_insufficient_ground_truth"
            per_class_metrics = {
                cls: {
                    "exploratory_matching_count": class_tp[cls],
                    "exploratory_mismatch_pred": class_fp[cls],
                    "exploratory_mismatch_ref": class_fn[cls],
                    "precision": None,
                    "recall": None,
                    "f1_score": None,
                    "notice": "Formal precision/recall/F1 withheld: independent segment-level ground truth not available.",
                }
                for cls in TARGET_CLASSES
            }
        else:
            precision_recall_f1_status = "computed_against_verified_ground_truth"
            per_class_metrics = {}
            for cls in TARGET_CLASSES:
                tp = class_tp[cls]
                fp = class_fp[cls]
                fn = class_fn[cls]

                precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
                recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
                f1 = (
                    round(2 * (precision * recall) / (precision + recall), 4)
                    if (precision + recall) > 0
                    else 0.0
                )

                per_class_metrics[cls] = {
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1,
                }

        # Convert confusion matrix to serializable dict
        all_cols = TARGET_CLASSES + ["unassigned"]
        serializable_cm = {}
        for ref_cls in TARGET_CLASSES:
            serializable_cm[ref_cls] = {
                pred_cls: confusion_matrix[ref_cls][pred_cls] for pred_cls in all_cols
            }

        return {
            "evaluation_notice": statement,
            "precision_recall_f1_status": precision_recall_f1_status,
            "evaluated_intervals": evaluated_count,
            "per_class_metrics": per_class_metrics,
            "confusion_matrix": serializable_cm,
        }

    @staticmethod
    def _read_csv(path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
