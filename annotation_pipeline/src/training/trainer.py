"""Reproducible CPU training loop, experiment runner, and report exporter."""

from __future__ import annotations

import datetime
import json
import math
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from annotation_pipeline.src.training.dataset import (
    CLASSES,
    BaselineSample,
    CachedLogMelDataset,
    load_validated_baseline_samples,
)
from annotation_pipeline.src.training.evaluator import (
    compute_classification_metrics,
    compute_split_support,
)
from annotation_pipeline.src.training.features import (
    FeatureConfig,
    expected_feature_shape,
    fit_train_normalization_stats,
    precompute_feature_cache,
)
from annotation_pipeline.src.training.model import CompactLogMelCNN2D, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preference: str = "auto") -> torch.device:
    """Resolves auto/cpu/cuda to a concrete device or raises for invalid requests."""
    normalized = preference.strip().lower()
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for Phase 6B training, but torch.cuda.is_available() is false."
            )
        return torch.device("cuda")
    raise ValueError(f"Unsupported training device '{preference}'; expected 'auto', 'cpu', or 'cuda'.")


def _gpu_name(device: torch.device) -> Optional[str]:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return None


def compute_inv_sqrt_class_weights(
    train_samples: Sequence[BaselineSample],
    classes: Sequence[str] = CLASSES,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes normalized inverse-square-root class weights from training counts only."""
    counts = Counter(s.assigned_class for s in train_samples)
    raw = []
    for c in classes:
        cnt = counts[c]
        if cnt <= 0:
            raise ValueError(f"Training split has 0 samples for class '{c}'")
        raw.append(1.0 / math.sqrt(float(cnt)))
    mean_raw = sum(raw) / len(raw)
    norm = [w / mean_raw for w in raw]
    weight_map = {c: round(w, 6) for c, w in zip(classes, norm)}
    return torch.tensor(norm, dtype=torch.float32), weight_map


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            total_n += len(yb)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(yb.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
    return total_loss / max(1, total_n), y_true, y_pred


def train_single_experiment(
    experiment_name: str,
    samples_by_split: Dict[str, List[BaselineSample]],
    feature_paths: Dict[str, str],
    train_mean: np.ndarray,
    train_std: np.ndarray,
    cfg: Dict[str, Any],
    run_dir: str,
    class_weights: Optional[torch.Tensor] = None,
    class_weight_map: Optional[Dict[str, float]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Trains one experiment with early stopping on validation macro-F1."""
    seed_everything(int(cfg["seed"]))
    device = device or select_device(str(cfg.get("training", {}).get("device", "auto")))
    gpu_name = _gpu_name(device)

    expected_shape = (
        int(cfg["features"]["n_mels"]),
        expected_feature_shape(FeatureConfig(
            sample_rate_hz=int(cfg["features"]["sample_rate_hz"]),
            expected_samples=int(cfg["features"]["expected_samples"]),
            n_fft=int(cfg["features"]["n_fft"]),
            hop_length=int(cfg["features"]["hop_length"]),
            n_mels=int(cfg["features"]["n_mels"]),
            fmin_hz=float(cfg["features"]["fmin_hz"]),
            fmax_hz=float(cfg["features"]["fmax_hz"]),
            power=float(cfg["features"]["power"]),
            log_eps=float(cfg["features"]["log_eps"]),
            center=bool(cfg["features"].get("center", True)),
        ))[1],
    )
    train_ds = CachedLogMelDataset(
        samples_by_split["train"], feature_paths, train_mean, train_std, expected_shape
    )
    val_ds = CachedLogMelDataset(
        samples_by_split["val"], feature_paths, train_mean, train_std, expected_shape
    )

    t_cfg = cfg["training"]
    batch_size = int(t_cfg["batch_size"])
    num_workers = int(t_cfg.get("num_workers", 0))
    gen = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=gen
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    m_cfg = cfg["model"]
    model = CompactLogMelCNN2D(
        num_classes=int(m_cfg["num_classes"]),
        channels=m_cfg["channels"],
        dropout_conv=m_cfg["dropout_conv"],
        dropout_head=float(m_cfg["dropout_head"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )

    exp_dir = os.path.join(run_dir, "experiments", experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    ckpt_path = os.path.join(exp_dir, "best_model.pt")

    best_val_macro_f1 = -1.0
    best_epoch = 0
    patience = int(t_cfg["early_stopping_patience"])
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for epoch in range(1, int(t_cfg["max_epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_n += len(yb)

        train_loss = tr_loss_sum / max(1, tr_n)
        val_loss, val_true, val_pred = _evaluate_loader(model, val_loader, criterion, device)
        val_metrics = compute_classification_metrics(val_true, val_pred, samples_by_split["val"], cfg["classes"])
        val_macro_f1 = val_metrics["macro_f1"]

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        })

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "experiment_name": experiment_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_config": m_cfg,
                    "feature_config": cfg["features"],
                    "classes": cfg["classes"],
                    "val_macro_f1": best_val_macro_f1,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    elapsed_sec = round(time.perf_counter() - t0, 2)

    # Reload best checkpoint to compute final validation metrics
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    _, val_true, val_pred = _evaluate_loader(model, val_loader, criterion, device)
    best_val_metrics = compute_classification_metrics(val_true, val_pred, samples_by_split["val"], cfg["classes"])

    return {
        "experiment_name": experiment_name,
        "class_weights": class_weight_map,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "early_stopped": len(history) < int(t_cfg["max_epochs"]),
        "training_wall_time_sec": elapsed_sec,
        "device_type": device.type,
        "gpu_name": gpu_name,
        "parameter_count": count_parameters(model),
        "checkpoint_path": ckpt_path,
        "checkpoint_size_bytes": os.path.getsize(ckpt_path),
        "best_val_metrics": best_val_metrics,
        "history": history,
    }


def _next_training_run_dir(runs_root: str) -> str:
    os.makedirs(runs_root, exist_ok=True)
    idx = 1
    while True:
        cand = os.path.join(runs_root, f"run_phase6b_audio_baseline_{idx:03d}")
        if not os.path.exists(cand):
            os.makedirs(cand, exist_ok=True)
            return cand
        idx += 1


def run_phase6b_pipeline(
    config_path: str,
    project_root: str = ".",
    run_dir: Optional[str] = None,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs feature caching, both experiments, validation selection, and one test evaluation."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    training_cfg = cfg.setdefault("training", {})
    if device_override is not None:
        training_cfg["device"] = device_override
    selected_device = select_device(str(training_cfg.get("device", "auto")))

    root = os.path.abspath(project_root)
    manifest_path = os.path.join(root, cfg["baseline_manifest_path"])
    phase5_dir = os.path.join(root, cfg["phase5_run_dir"])
    runs_root = os.path.join(root, cfg["runs_root"])
    reports_dir = os.path.join(root, cfg["reports_dir"])
    os.makedirs(reports_dir, exist_ok=True)

    f_cfg_dict = cfg["features"]
    f_cfg = FeatureConfig(
        sample_rate_hz=int(f_cfg_dict["sample_rate_hz"]),
        expected_samples=int(f_cfg_dict["expected_samples"]),
        n_fft=int(f_cfg_dict["n_fft"]),
        hop_length=int(f_cfg_dict["hop_length"]),
        n_mels=int(f_cfg_dict["n_mels"]),
        fmin_hz=float(f_cfg_dict["fmin_hz"]),
        fmax_hz=float(f_cfg_dict["fmax_hz"]),
        power=float(f_cfg_dict["power"]),
        log_eps=float(f_cfg_dict["log_eps"]),
        center=bool(f_cfg_dict.get("center", True)),
    )

    samples_by_split = load_validated_baseline_samples(
        manifest_path=manifest_path,
        phase5_run_dir=phase5_dir,
        expected_sample_rate_hz=f_cfg.sample_rate_hz,
        expected_samples=f_cfg.expected_samples,
        allowed_classes=cfg["classes"],
        strict_baseline=bool(cfg.get("strict_baseline_validation", True)),
    )

    if run_dir:
        run_dir = os.path.abspath(run_dir) if os.path.isabs(run_dir) else os.path.join(root, run_dir)
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = _next_training_run_dir(runs_root)
    cache_cfg = cfg.get("feature_cache_dir")
    if cache_cfg:
        cache_dir = cache_cfg if os.path.isabs(cache_cfg) else os.path.join(root, cache_cfg)
    else:
        cache_dir = os.path.join(run_dir, "feature_cache")
    feature_paths = precompute_feature_cache(samples_by_split, cache_dir, f_cfg)

    train_mean, train_std = fit_train_normalization_stats(
        samples_by_split["train"], feature_paths, expected_shape=expected_feature_shape(f_cfg)
    )
    norm_path = os.path.join(run_dir, "norm_stats.npz")
    np.savez(norm_path, mean=train_mean, std=train_std)

    # Experiment 1: Unweighted Cross-Entropy
    exp1 = train_single_experiment(
        experiment_name="exp1_cross_entropy_baseline",
        samples_by_split=samples_by_split,
        feature_paths=feature_paths,
        train_mean=train_mean,
        train_std=train_std,
        cfg=cfg,
        run_dir=run_dir,
        device=selected_device,
    )

    # Experiment 2: Normalized Inverse-Square-Root Class Weights (training split only)
    inv_sqrt_weights, weight_map = compute_inv_sqrt_class_weights(samples_by_split["train"], cfg["classes"])
    exp2 = train_single_experiment(
        experiment_name="exp2_inv_sqrt_weighted_ce",
        samples_by_split=samples_by_split,
        feature_paths=feature_paths,
        train_mean=train_mean,
        train_std=train_std,
        cfg=cfg,
        run_dir=run_dir,
        class_weights=inv_sqrt_weights,
        class_weight_map=weight_map,
        device=selected_device,
    )

    # Select best experiment strictly using validation macro-F1
    selected = exp1 if exp1["best_val_metrics"]["macro_f1"] >= exp2["best_val_metrics"]["macro_f1"] else exp2

    # Evaluate selected model ONCE on the test split
    device = selected_device
    gpu_name = _gpu_name(device)
    m_cfg = cfg["model"]
    best_model = CompactLogMelCNN2D(
        num_classes=int(m_cfg["num_classes"]),
        channels=m_cfg["channels"],
        dropout_conv=m_cfg["dropout_conv"],
        dropout_head=float(m_cfg["dropout_head"]),
    ).to(device)
    ckpt = torch.load(selected["checkpoint_path"], map_location=device, weights_only=True)
    best_model.load_state_dict(ckpt["model_state_dict"])

    test_ds = CachedLogMelDataset(
        samples_by_split["test"],
        feature_paths,
        train_mean,
        train_std,
        expected_feature_shape(f_cfg),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)),
    )
    _, test_true, test_pred = _evaluate_loader(best_model, test_loader, nn.CrossEntropyLoss(), device)
    test_metrics = compute_classification_metrics(test_true, test_pred, samples_by_split["test"], cfg["classes"])

    split_support = compute_split_support(samples_by_split, cfg["classes"])
    resource_info = {
        "device": device.type,
        "device_type": device.type,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "batch_size": int(cfg["training"]["batch_size"]),
        "num_workers": int(cfg["training"].get("num_workers", 0)),
        "parameter_count": selected["parameter_count"],
        "selected_checkpoint_size_bytes": selected["checkpoint_size_bytes"],
        "selected_checkpoint_path": os.path.relpath(selected["checkpoint_path"], root).replace("\\", "/"),
        "norm_stats_path": os.path.relpath(norm_path, root).replace("\\", "/"),
    }

    summary = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_dir": os.path.relpath(run_dir, root).replace("\\", "/"),
        "label_disclaimer": (
            "All labels are machine-generated silver labels, not human-verified ground truth. "
            "Metrics measure agreement with silver labels, not verified real-world accuracy."
        ),
        "dataset_support": split_support,
        "selected_experiment": selected["experiment_name"],
        "selection_criterion": "val_macro_f1",
        "experiments": {
            "exp1_cross_entropy_baseline": {
                k: v for k, v in exp1.items() if k != "checkpoint_path"
            },
            "exp2_inv_sqrt_weighted_ce": {
                k: v for k, v in exp2.items() if k != "checkpoint_path"
            },
        },
        "selected_test_evaluation": test_metrics,
        "resources": resource_info,
    }

    metrics_out = {
        "selected_experiment": selected["experiment_name"],
        "label_disclaimer": summary["label_disclaimer"],
        "validation_metrics": selected["best_val_metrics"],
        "test_metrics": test_metrics,
        "resources": resource_info,
    }

    with open(os.path.join(reports_dir, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(reports_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    with open(os.path.join(reports_dir, "model_feature_spec.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": cfg["classes"], "features": cfg["features"], "model": cfg["model"], "training": cfg["training"]}, f, indent=2)
    with open(os.path.join(reports_dir, "training_report.md"), "w", encoding="utf-8") as f:
        f.write(_render_training_report(summary, exp1, exp2, test_metrics))

    return summary


def _render_training_report(
    summary: Dict[str, Any],
    exp1: Dict[str, Any],
    exp2: Dict[str, Any],
    test_metrics: Dict[str, Any],
) -> str:
    res = summary["resources"]
    lines = [
        "# Phase 6B Audio Classification Baseline Training Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Run Directory:** `{summary['run_dir']}`",
        f"- **Selected Experiment (by `val_macro_f1`):** `{summary['selected_experiment']}`",
        f"- **Selected Checkpoint:** `{res['selected_checkpoint_path']}` ({res['selected_checkpoint_size_bytes']:,} bytes, {res['parameter_count']:,} parameters)",
        f"- **Execution:** {res['device_type']}"
        + (f" ({res['gpu_name']})" if res["gpu_name"] else "")
        + f" (`torch {res['torch_version']}`, `cpu_count={res['cpu_count']}`, `batch_size={res['batch_size']}`, `num_workers={res['num_workers']}`)",
        "",
        "> **Silver-Label Disclaimer:** " + summary["label_disclaimer"],
        "",
        "> **Limited Evaluation Support Notice:** `red_billed_quelea` has only **2 unique recordings** (40 samples) in validation and **3 unique recordings** (52 samples) in test. Do not overstate generalization from these small recording counts.",
        "",
        "## 1. Validation Comparison (Model Selection)",
        "",
        "| Experiment | Best Epoch | Val Macro-F1 | Val Weighted-F1 | Val Balanced Acc | Wall Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `exp1_cross_entropy_baseline` | {exp1['best_epoch']} | {exp1['best_val_metrics']['macro_f1']} | {exp1['best_val_metrics']['weighted_f1']} | {exp1['best_val_metrics']['balanced_accuracy']} | {exp1['training_wall_time_sec']} |",
        f"| `exp2_inv_sqrt_weighted_ce` | {exp2['best_epoch']} | {exp2['best_val_metrics']['macro_f1']} | {exp2['best_val_metrics']['weighted_f1']} | {exp2['best_val_metrics']['balanced_accuracy']} | {exp2['training_wall_time_sec']} |",
        "",
        "## 2. Test Split Evaluation (Single Evaluation of Selected Model)",
        f"- **Macro-F1 (Silver Agreement):** {test_metrics['macro_f1']}",
        f"- **Weighted-F1 (Silver Agreement):** {test_metrics['weighted_f1']}",
        f"- **Balanced Accuracy:** {test_metrics['balanced_accuracy']}",
        f"- **Silver-Label Agreement Accuracy:** {test_metrics['silver_label_agreement_accuracy']}",
        "",
        "### Per-Class Test Metrics",
        "",
        "| Class | Precision | Recall | F1 | Samples | Unique Recordings |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cls_name, m in test_metrics["per_class"].items():
        lines.append(
            f"| `{cls_name}` | {m['precision']} | {m['recall']} | {m['f1']} | {m['support_samples']} | {m['support_unique_recordings']} |"
        )

    lines.extend([
        "",
        "### Test Confusion Matrix (Rows = Silver Label, Cols = Predicted)",
        "",
        "| True \\ Pred | " + " | ".join(test_metrics["confusion_matrix_labels"]) + " |",
        "|---|" + "|".join(["---:"] * len(test_metrics["confusion_matrix_labels"])) + "|",
    ])
    for cls_name, row_vals in zip(test_metrics["confusion_matrix_labels"], test_metrics["confusion_matrix"]):
        lines.append(f"| `{cls_name}` | " + " | ".join(str(v) for v in row_vals) + " |")

    lines.append("")
    return "\n".join(lines)
