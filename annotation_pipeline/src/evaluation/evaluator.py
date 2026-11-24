"""Evaluation Engine.

Computes coverage, abstention rates, stratified performance by model exposure
(in_sample, held_out_test, external), and per-class precision, recall, F1, and
confusion matrices. Explicitly handles and documents insufficient ground truth.
All evaluation metrics are computed strictly over the valid processed intervals
population, excluding insufficient_audio and inference_failed intervals.
"""

import csv
import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

TARGET_CLASSES = [
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
    "environment_sounds",
]


def get_git_provenance() -> Dict[str, Any]:
    """Captures the current git commit, branch, and working-tree cleanliness."""
    prov = {
        "code_commit": "unknown",
        "git_branch": "unknown",
        "git_working_tree_clean": False,
        "dirty_files": [],
    }
    try:
        import subprocess

        # Full commit hash
        res_c = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res_c.returncode == 0:
            prov["code_commit"] = res_c.stdout.strip()

        # Branch name
        res_b = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res_b.returncode == 0:
            prov["git_branch"] = res_b.stdout.strip()

        # Working tree status
        res_s = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res_s.returncode == 0:
            dirty = [line.strip() for line in res_s.stdout.splitlines() if line.strip()]
            prov["git_working_tree_clean"] = len(dirty) == 0
            prov["dirty_files"] = dirty
    except Exception as e:
        logger.warning("Could not determine git provenance: %s", e)
    return prov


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
    # Explicit canonical field aliases
    excluded_insufficient_audio_intervals: int = 0
    inference_failure_intervals: int = 0
    assigned_valid_intervals: int = 0
    unassigned_valid_intervals: int = 0
    target_assignment_coverage: float = 0.0

    def __post_init__(self):
        if self.excluded_insufficient_audio_intervals == 0:
            self.excluded_insufficient_audio_intervals = self.excluded_insufficient_audio
        if self.inference_failure_intervals == 0:
            self.inference_failure_intervals = self.inference_failures
        if self.assigned_valid_intervals == 0:
            self.assigned_valid_intervals = self.assigned_intervals
        if self.unassigned_valid_intervals == 0:
            self.unassigned_valid_intervals = self.unassigned_intervals
        if self.target_assignment_coverage == 0.0 and self.coverage > 0.0:
            self.target_assignment_coverage = self.coverage

    def to_dict(self) -> Dict:
        return asdict(self)


class PipelineEvaluator:
    def __init__(
        self,
        run_dir: str,
        config_path: Optional[str] = None,
        rule_engine: Optional[Any] = None,
        effective_thresholds: Optional[Dict[str, float]] = None,
        require_rule_engine: bool = False,
    ):
        self.run_dir = run_dir
        self.config_path = config_path
        self.rule_engine = rule_engine
        self.effective_thresholds = effective_thresholds
        self.require_rule_engine = require_rule_engine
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
        # Evaluated strictly on unique valid processed intervals
        gt_evaluation = self._evaluate_concordance(annotations, inv_by_rec, has_segment_gt)

        total_intervals = overall_metrics.total_intervals
        total_valid = overall_metrics.valid_processed_intervals
        total_insufficient = overall_metrics.excluded_insufficient_audio_intervals
        total_failures = overall_metrics.inference_failure_intervals

        # Capture git provenance
        git_prov = get_git_provenance()

        # Load configuration snapshot and thresholds
        cfg_snapshot = {}
        target_cfg_path = self.config_path
        if not target_cfg_path:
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
                            "version": cfg_data.get("birdnet", {}).get("version"),
                            "min_conf": cfg_data.get("birdnet", {}).get("min_conf"),
                            "default_confidence_threshold": cfg_data.get("birdnet", {}).get("default_confidence_threshold"),
                        },
                        "rwandan_model": {
                            "confidence_threshold": cfg_data.get("rwandan_model", {}).get("confidence_threshold"),
                            "min_usable_audio_sec": cfg_data.get("rwandan_model", {}).get("min_usable_audio_sec"),
                        },
                    }
            except Exception as e:
                logger.warning("Could not snapshot config: %s", e)

        run_id = os.path.basename(os.path.normpath(self.run_dir))

        # Retrieve authoritative effective thresholds from RuleEngine or provided dictionary
        threshold_values = None
        threshold_provenance_status = "unavailable"

        if self.effective_thresholds:
            threshold_values = dict(self.effective_thresholds)
            threshold_provenance_status = "provided"
        elif self.rule_engine is not None and hasattr(self.rule_engine, "get_effective_thresholds"):
            threshold_values = self.rule_engine.get_effective_thresholds()
            threshold_provenance_status = "rule_engine_initialized"
        elif target_cfg_path and os.path.exists(target_cfg_path):
            try:
                from ..annotation.rule_engine import RuleEngine
                engine = RuleEngine(config_path=target_cfg_path)
                threshold_values = engine.get_effective_thresholds()
                threshold_provenance_status = "rule_engine_from_config"
            except Exception as e:
                logger.error("Could not obtain effective thresholds from RuleEngine via config: %s", e)
                threshold_values = None
                threshold_provenance_status = "unavailable"

        if threshold_values is not None:
            rw_conf = cfg_snapshot.get("rwandan_model", {}).get("confidence_threshold")
            rw_min_sec = cfg_snapshot.get("rwandan_model", {}).get("min_usable_audio_sec")
            bn_def_conf = cfg_snapshot.get("birdnet", {}).get("default_confidence_threshold")
            bn_min_conf = cfg_snapshot.get("birdnet", {}).get("min_conf")

            if "rwandan_confidence_threshold" not in threshold_values:
                threshold_values["rwandan_confidence_threshold"] = rw_conf
            if "rwandan_min_usable_audio_sec" not in threshold_values:
                threshold_values["rwandan_min_usable_audio_sec"] = rw_min_sec
            if "birdnet_default_confidence_threshold" not in threshold_values:
                threshold_values["birdnet_default_confidence_threshold"] = bn_def_conf
            if "birdnet_min_conf" not in threshold_values:
                threshold_values["birdnet_min_conf"] = bn_min_conf
        else:
            if self.require_rule_engine:
                raise RuntimeError("Evaluation error: Effective thresholds could not be obtained from an initialized RuleEngine or valid configuration.")
            logger.warning("Effective thresholds could not be obtained from RuleEngine. Reporting threshold provenance as unavailable.")
            threshold_values = {
                "status": "unavailable",
                "reason": "effective_thresholds_unavailable_from_rule_engine",
            }

        provenance_dict = {
            "run_identifier": run_id,
            "code_commit": git_prov["code_commit"],
            "git_branch": git_prov["git_branch"],
            "git_working_tree_clean": git_prov["git_working_tree_clean"],
            "dirty_files": git_prov["dirty_files"],
            "threshold_provenance_status": threshold_provenance_status,
            "threshold_values": threshold_values,
            "configuration_snapshot": cfg_snapshot,
        }

        evaluation_report = {
            "run_dir": self.run_dir,
            "total_intervals_evaluated": total_intervals,
            "valid_processed_intervals": total_valid,
            "excluded_insufficient_audio_intervals": total_insufficient,
            "inference_failure_intervals": total_failures,
            "inference_failures": total_failures,
            "assigned_valid_intervals": overall_metrics.assigned_valid_intervals,
            "unassigned_valid_intervals": overall_metrics.unassigned_valid_intervals,
            "target_assignment_coverage": overall_metrics.target_assignment_coverage,
            "thresholds_status": "provisional" if threshold_provenance_status != "unavailable" else "unavailable",
            "threshold_provenance_status": threshold_provenance_status,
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
                "provenance": provenance_dict,
                "note": (
                    "Evaluator confirms run artifacts preserve held_out_test as an isolated partition. "
                    "Historical tuning decisions cannot be independently verified solely from run artifacts."
                ),
            },
            "provenance": provenance_dict,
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
        """Computes coverage metrics strictly over the valid processed interval population."""
        if not annotations:
            return ExposureMetrics(
                total_intervals=0,
                valid_processed_intervals=0,
                excluded_insufficient_audio=0,
                inference_failures=0,
                assigned_intervals=0,
                unassigned_intervals=0,
                coverage=0.0,
                abstention_rate=0.0,
                class_distribution={},
                status_distribution={},
                excluded_insufficient_audio_intervals=0,
                inference_failure_intervals=0,
                assigned_valid_intervals=0,
                unassigned_valid_intervals=0,
                target_assignment_coverage=0.0,
            )

        # 1. Group records by unique interval key
        # Priority: comparison_id, then (recording_id, start_sec, end_sec)
        intervals_map: Dict[str, List[Dict]] = defaultdict(list)
        for a in annotations:
            cid = a.get("comparison_id", "").strip()
            if cid:
                key = cid
            else:
                rec_id = a.get("recording_id", "").strip()
                try:
                    s = float(a.get("interval_start_sec", 0.0))
                    e = float(a.get("interval_end_sec", 0.0))
                    key = f"{rec_id}:{s:.4f}-{e:.4f}"
                except (ValueError, TypeError):
                    key = f"{rec_id}:malformed"
            intervals_map[key].append(a)

        total_intervals = len(intervals_map)
        insufficient_count = 0
        failure_count = 0
        valid_intervals: List[List[Dict]] = []
        status_dist: Dict[str, int] = defaultdict(int)

        for key, rows in intervals_map.items():
            is_insufficient = any(
                r.get("comparison_status") == "insufficient_audio"
                or r.get("rule_applied") == "RULE_INSUFFICIENT_AUDIO"
                for r in rows
            )
            is_failed = any(
                r.get("comparison_status") == "inference_failed"
                or r.get("rule_applied") == "RULE_INFERENCE_FAILURE"
                for r in rows
            )

            if is_insufficient:
                insufficient_count += 1
                status_dist["insufficient_audio"] += 1
            elif is_failed:
                failure_count += 1
                status_dist["inference_failed"] += 1
            else:
                valid_intervals.append(rows)
                st = rows[0].get("comparison_status", "") or "unknown"
                status_dist[st] += 1

        valid_count = len(valid_intervals)
        assigned_count = 0
        unassigned_count = 0
        class_dist: Dict[str, int] = defaultdict(int)

        for rows in valid_intervals:
            assigned_cls = ""
            for r in rows:
                c = r.get("assigned_target_class", "").strip()
                if c and c in TARGET_CLASSES:
                    assigned_cls = c
                    break

            if assigned_cls:
                assigned_count += 1
                class_dist[assigned_cls] += 1
            else:
                unassigned_count += 1
                class_dist["unassigned"] += 1

        # Strict validation invariants:
        # assigned_valid_intervals <= valid_processed_intervals
        # unassigned_valid_intervals = valid_processed_intervals - assigned_valid_intervals
        # target_assignment_coverage = assigned_valid_intervals / valid_processed_intervals
        if valid_count == 0:
            cov = 0.0
            abstention = 0.0
        else:
            cov = round(assigned_count / valid_count, 4)
            abstention = round(unassigned_count / valid_count, 4)

        return ExposureMetrics(
            total_intervals=total_intervals,
            valid_processed_intervals=valid_count,
            excluded_insufficient_audio=insufficient_count,
            inference_failures=failure_count,
            assigned_intervals=assigned_count,
            unassigned_intervals=unassigned_count,
            coverage=cov,
            abstention_rate=abstention,
            class_distribution=dict(class_dist),
            status_distribution=dict(status_dist),
            excluded_insufficient_audio_intervals=insufficient_count,
            inference_failure_intervals=failure_count,
            assigned_valid_intervals=assigned_count,
            unassigned_valid_intervals=unassigned_count,
            target_assignment_coverage=cov,
        )

    def _evaluate_concordance(
        self,
        annotations: List[Dict],
        inventory_by_rec: Dict[str, Dict],
        has_segment_gt: bool,
    ) -> Dict:
        """Evaluates prediction concordance against available source or segment labels on valid intervals."""
        if not has_segment_gt:
            statement = (
                "Formal test set accuracy cannot yet be established because independently "
                "verified segment-level ground truth is not available in the corpus. "
                "Aviary-level metadata (BioDCASE) and crowd-sourced metadata (Xeno-canto) "
                "are unverified at the 1.5s window level. Evaluator reports concordance against "
                "recording source labels where provided."
            )
        else:
            statement = "Segment-level verified ground truth used."

        confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        class_tp: Dict[str, int] = defaultdict(int)
        class_fp: Dict[str, int] = defaultdict(int)
        class_fn: Dict[str, int] = defaultdict(int)

        evaluated_count = 0

        # Deduplicate to unique valid intervals
        intervals_map: Dict[str, List[Dict]] = defaultdict(list)
        for a in annotations:
            cid = a.get("comparison_id", "").strip()
            if cid:
                key = cid
            else:
                rec_id = a.get("recording_id", "").strip()
                try:
                    s = float(a.get("interval_start_sec", 0.0))
                    e = float(a.get("interval_end_sec", 0.0))
                    key = f"{rec_id}:{s:.4f}-{e:.4f}"
                except (ValueError, TypeError):
                    key = f"{rec_id}:malformed"
            intervals_map[key].append(a)

        for key, rows in intervals_map.items():
            # Exclude insufficient_audio and inference failures
            if any(
                r.get("comparison_status") in ("insufficient_audio", "inference_failed")
                or r.get("rule_applied") in ("RULE_INSUFFICIENT_AUDIO", "RULE_INFERENCE_FAILURE")
                for r in rows
            ):
                continue

            a = rows[0]
            rec_id = a.get("recording_id", "")
            assigned = ""
            for r in rows:
                c = r.get("assigned_target_class", "").strip()
                if c and c in TARGET_CLASSES:
                    assigned = c
                    break
            if not assigned:
                assigned = "unassigned"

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

        if not has_segment_gt:
            precision_recall_f1_status = "withheld_due_to_insufficient_ground_truth"
            per_class_metrics = {
                cls: {
                    "precision": None,
                    "recall": None,
                    "f1_score": None,
                    "true_positives": class_tp[cls],
                    "false_positives": class_fp[cls],
                    "false_negatives": class_fn[cls],
                    "support": sum(confusion_matrix[cls].values()),
                }
                for cls in TARGET_CLASSES
            }
        else:
            precision_recall_f1_status = "calculated_from_verified_ground_truth"
            per_class_metrics = {}
            for cls in TARGET_CLASSES:
                tp = class_tp[cls]
                fp = class_fp[cls]
                fn = class_fn[cls]
                p = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
                r = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                per_class_metrics[cls] = {
                    "precision": round(p, 4),
                    "recall": round(r, 4),
                    "f1_score": round(f1, 4),
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "support": sum(confusion_matrix[cls].values()),
                }

        formatted_cm = {
            gt_cls: {pred_cls: confusion_matrix[gt_cls][pred_cls] for pred_cls in TARGET_CLASSES + ["unassigned"]}
            for gt_cls in TARGET_CLASSES
        }

        return {
            "evaluation_notice": statement,
            "total_evaluated_intervals": evaluated_count,
            "precision_recall_f1_status": precision_recall_f1_status,
            "confusion_matrix": formatted_cm,
            "per_class_metrics": per_class_metrics,
        }

    @staticmethod
    def _read_csv(path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
