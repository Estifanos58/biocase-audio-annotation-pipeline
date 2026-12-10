"""Evaluation metrics and support reporting for Phase 6B."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from annotation_pipeline.src.training.dataset import BaselineSample, CLASSES


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    samples: Sequence[BaselineSample],
    classes: Sequence[str] = CLASSES,
) -> Dict[str, Any]:
    """Computes silver-label agreement metrics, confusion matrix, and sample/recording support."""
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    rec_by_cls: Dict[str, set] = {c: set() for c in classes}
    for s in samples:
        rec_by_cls[s.assigned_class].add(s.recording_id)

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls_name in enumerate(classes):
        per_class[cls_name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support_samples": int(support[idx]),
            "support_unique_recordings": len(rec_by_cls[cls_name]),
        }

    return {
        "silver_label_agreement_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "total_samples": len(y_true),
        "total_unique_recordings": len({s.recording_id for s in samples}),
        "confusion_matrix_labels": list(classes),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def compute_split_support(
    samples_by_split: Dict[str, Sequence[BaselineSample]],
    classes: Sequence[str] = CLASSES,
) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Returns sample and unique-recording counts per split and class."""
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for sp, samples in samples_by_split.items():
        samp_cnt = Counter(s.assigned_class for s in samples)
        recs = {c: set() for c in classes}
        for s in samples:
            recs[s.assigned_class].add(s.recording_id)
        out[sp] = {
            c: {
                "samples": int(samp_cnt[c]),
                "unique_recordings": len(recs[c]),
            }
            for c in classes
        }
    return out
