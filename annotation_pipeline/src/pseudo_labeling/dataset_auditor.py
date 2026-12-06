"""Phase 4 Preparation: Training Dataset Audit & Grouped Split Designer.

Audits `training_annotations.csv` and `protected_held_out.csv` for:
- Unique recording counts per class, source, exposure, and annotation origin
- Intervals-per-recording distribution and dominant recordings
- Class imbalance and source/domain bias
- Machine-generated / non-human-verified provenance and zero held-out leakage
- Duplicate and temporally overlapping intervals
- Deterministic recording-grouped train/val/test splits for 4-class bird training
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

BIRD_CLASSES_RARITY_ORDER: Tuple[str, ...] = (
    "red_billed_quelea",
    "village_weaver",
    "common_bulbul",
    "non_target_bird",
)


def _safe_float(val: Any, default: float = 0.0) -> float:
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


@dataclass
class RecordingSplitRow:
    recording_id: str
    split: str
    primary_stratum_class: str
    classes_present: str
    interval_count: int
    source: str
    model_exposure: str
    is_held_out_protected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SplitDistributionRow:
    split: str
    assigned_class: str
    recording_count: int
    interval_count: int
    interval_pct_within_split: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrainingDatasetAuditor:
    """Audits training_annotations.csv and produces deterministic recording-grouped splits."""

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ):
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def audit_and_split(
        self,
        pseudo_labeling_dir: str,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        train_path = os.path.join(pseudo_labeling_dir, "training_annotations.csv")
        held_out_path = os.path.join(pseudo_labeling_dir, "protected_held_out.csv")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Missing training_annotations.csv at {train_path}")

        out_dir = output_dir or pseudo_labeling_dir
        os.makedirs(out_dir, exist_ok=True)

        with open(train_path, "r", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))

        held_out_rows: List[Dict[str, Any]] = []
        if os.path.exists(held_out_path):
            with open(held_out_path, "r", encoding="utf-8") as f:
                held_out_rows = list(csv.DictReader(f))

        held_out_rec_ids = {str(r.get("recording_id", "")) for r in held_out_rows if r.get("recording_id")}

        # 1. Provenance, held-out, and duplicate checks
        non_machine_count = 0
        human_verified_count = 0
        held_out_exposure_count = 0
        held_out_rec_overlap: Set[str] = set()
        seen_exact_keys: Set[Tuple[str, str, float, float]] = set()
        seen_class_interval_keys: Set[Tuple[str, float, float, str]] = set()
        exact_duplicates = 0
        class_interval_duplicates = 0

        intervals_by_rec: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
        recs_by_class: Dict[str, Set[str]] = defaultdict(set)
        recs_by_source: Dict[str, Set[str]] = defaultdict(set)
        recs_by_exposure: Dict[str, Set[str]] = defaultdict(set)
        recs_by_origin: Dict[str, Set[str]] = defaultdict(set)

        intervals_by_class: Counter = Counter()
        intervals_by_source: Counter = Counter()
        intervals_by_exposure: Counter = Counter()
        intervals_by_origin: Counter = Counter()
        class_by_source: Dict[str, Counter] = defaultdict(Counter)

        rec_meta: Dict[str, Dict[str, Any]] = {}

        for r in train_rows:
            rec_id = str(r.get("recording_id", ""))
            cid = str(r.get("comparison_id", ""))
            start_s = _safe_float(r.get("interval_start_sec", 0.0))
            end_s = _safe_float(r.get("interval_end_sec", 0.0))
            cls_name = str(r.get("assigned_class", "")).strip()
            source = str(r.get("source", "")).strip()
            exposure = str(r.get("model_exposure", "")).strip()
            origin = str(r.get("annotation_origin", "")).strip()

            if not _safe_bool(r.get("is_machine_generated", False)):
                non_machine_count += 1
            if _safe_bool(r.get("is_human_verified", False)):
                human_verified_count += 1
            if exposure == "held_out_test":
                held_out_exposure_count += 1
            if rec_id in held_out_rec_ids:
                held_out_rec_overlap.add(rec_id)

            ek = (rec_id, cid, start_s, end_s)
            if ek in seen_exact_keys:
                exact_duplicates += 1
            seen_exact_keys.add(ek)

            ck = (rec_id, start_s, end_s, cls_name)
            if ck in seen_class_interval_keys:
                class_interval_duplicates += 1
            seen_class_interval_keys.add(ck)

            intervals_by_rec[rec_id].append((start_s, end_s, cls_name))
            recs_by_class[cls_name].add(rec_id)
            recs_by_source[source].add(rec_id)
            recs_by_exposure[exposure].add(rec_id)
            recs_by_origin[origin].add(rec_id)

            intervals_by_class[cls_name] += 1
            intervals_by_source[source] += 1
            intervals_by_exposure[exposure] += 1
            intervals_by_origin[origin] += 1
            class_by_source[cls_name][source] += 1

            if rec_id not in rec_meta:
                rec_meta[rec_id] = {
                    "source": source,
                    "model_exposure": exposure,
                    "classes": set(),
                    "interval_count": 0,
                }
            rec_meta[rec_id]["classes"].add(cls_name)
            rec_meta[rec_id]["interval_count"] += 1

        if held_out_exposure_count > 0 or held_out_rec_overlap:
            raise ValueError(
                f"Held-out leakage detected in training_annotations.csv: "
                f"exposure_count={held_out_exposure_count}, overlap_recs={sorted(held_out_rec_overlap)}"
            )

        # 2. Temporal overlap check within same recording_id
        overlapping_pairs_count = 0
        recordings_with_overlaps = 0
        for rec_id, ivs in intervals_by_rec.items():
            ivs_sorted = sorted(ivs, key=lambda x: (x[0], x[1]))
            has_ov = False
            for i in range(1, len(ivs_sorted)):
                if ivs_sorted[i][0] < ivs_sorted[i - 1][1] - 1e-6:
                    overlapping_pairs_count += 1
                    has_ov = True
            if has_ov:
                recordings_with_overlaps += 1

        # 3. Intervals per recording stats
        counts_per_rec = sorted(len(v) for v in intervals_by_rec.values())
        n_recs = len(counts_per_rec)
        rec_stats = {}
        if n_recs > 0:
            rec_stats = {
                "unique_recordings": n_recs,
                "min": counts_per_rec[0],
                "median": counts_per_rec[n_recs // 2],
                "mean": round(sum(counts_per_rec) / n_recs, 2),
                "p90": counts_per_rec[int(0.90 * (n_recs - 1))],
                "max": counts_per_rec[-1],
            }
        top_recordings = [
            {
                "recording_id": rid,
                "interval_count": meta["interval_count"],
                "source": meta["source"],
                "model_exposure": meta["model_exposure"],
                "classes": sorted(meta["classes"]),
            }
            for rid, meta in sorted(
                rec_meta.items(), key=lambda kv: (-kv[1]["interval_count"], kv[0])
            )[:10]
        ]

        # 4. Recording-grouped stratified splits for 4-class bird classifier
        # Exclude environment_sounds-only recordings from the 4-class bird split
        strata_recs: Dict[str, List[str]] = defaultdict(list)
        env_only_recs: List[str] = []
        for rid in sorted(rec_meta.keys()):
            cls_set = rec_meta[rid]["classes"]
            chosen = None
            for bcls in BIRD_CLASSES_RARITY_ORDER:
                if bcls in cls_set:
                    chosen = bcls
                    break
            if chosen is None:
                env_only_recs.append(rid)
            else:
                strata_recs[chosen].append(rid)

        rng = random.Random(self.seed)
        rec_split: Dict[str, Tuple[str, str]] = {}
        for stratum in BIRD_CLASSES_RARITY_ORDER:
            rids = list(strata_recs.get(stratum, []))
            rng.shuffle(rids)
            n = len(rids)
            if n == 0:
                continue
            n_val = max(1, round(n * self.val_ratio)) if n >= 3 else 0
            n_test = max(1, round(n * self.test_ratio)) if n >= 3 else 0
            if n_val + n_test >= n:
                n_val = 1 if n >= 3 else 0
                n_test = 1 if n >= 3 else 0
            n_train = n - n_val - n_test

            for rid in rids[:n_train]:
                rec_split[rid] = ("train", stratum)
            for rid in rids[n_train : n_train + n_val]:
                rec_split[rid] = ("val", stratum)
            for rid in rids[n_train + n_val :]:
                rec_split[rid] = ("test", stratum)

        for rid in env_only_recs:
            rec_split[rid] = ("excluded_environment_only", "environment_sounds")

        # Verify zero recording-level leakage across splits
        split_rec_sets: Dict[str, Set[str]] = defaultdict(set)
        for rid, (sp, _) in rec_split.items():
            split_rec_sets[sp].add(rid)
        if (
            split_rec_sets["train"] & split_rec_sets["val"]
            or split_rec_sets["train"] & split_rec_sets["test"]
            or split_rec_sets["val"] & split_rec_sets["test"]
        ):
            raise AssertionError("Recording-level leakage detected across train/val/test splits")

        # Build recording_split_manifest.csv rows
        manifest_rows: List[RecordingSplitRow] = []
        for rid in sorted(rec_meta.keys()):
            sp, stratum = rec_split[rid]
            meta = rec_meta[rid]
            manifest_rows.append(
                RecordingSplitRow(
                    recording_id=rid,
                    split=sp,
                    primary_stratum_class=stratum,
                    classes_present=";".join(sorted(meta["classes"])),
                    interval_count=meta["interval_count"],
                    source=meta["source"],
                    model_exposure=meta["model_exposure"],
                    is_held_out_protected=False,
                )
            )

        # Build split_distribution.csv rows
        split_class_recs: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        split_class_ivs: Counter = Counter()
        split_total_ivs: Counter = Counter()
        for r in train_rows:
            rid = str(r.get("recording_id", ""))
            cls_name = str(r.get("assigned_class", "")).strip()
            sp, _ = rec_split[rid]
            split_class_recs[(sp, cls_name)].add(rid)
            split_class_ivs[(sp, cls_name)] += 1
            split_total_ivs[sp] += 1

        dist_rows: List[SplitDistributionRow] = []
        for sp in ("train", "val", "test", "excluded_environment_only"):
            tot_sp = split_total_ivs.get(sp, 0)
            if tot_sp == 0:
                continue
            for cls_name in sorted(intervals_by_class.keys()):
                iv_cnt = split_class_ivs.get((sp, cls_name), 0)
                rec_cnt = len(split_class_recs.get((sp, cls_name), set()))
                if iv_cnt == 0 and rec_cnt == 0:
                    continue
                dist_rows.append(
                    SplitDistributionRow(
                        split=sp,
                        assigned_class=cls_name,
                        recording_count=rec_cnt,
                        interval_count=iv_cnt,
                        interval_pct_within_split=round(100.0 * iv_cnt / tot_sp, 2) if tot_sp else 0.0,
                    )
                )

        # Class imbalance & 4-class readiness assessment
        bird_counts = {c: intervals_by_class.get(c, 0) for c in BIRD_CLASSES_RARITY_ORDER}
        bird_rec_counts = {c: len(recs_by_class.get(c, set())) for c in BIRD_CLASSES_RARITY_ORDER}
        max_bird_iv = max(bird_counts.values()) if bird_counts else 0
        min_bird_iv = min(v for v in bird_counts.values() if v > 0) if any(bird_counts.values()) else 0
        imbalance_ratio = round(max_bird_iv / min_bird_iv, 2) if min_bird_iv > 0 else 0.0

        audit = {
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": self.seed,
            "split_ratios": {
                "train": self.train_ratio,
                "val": self.val_ratio,
                "test": self.test_ratio,
            },
            "integrity_checks": {
                "total_training_intervals": len(train_rows),
                "unique_training_recordings": n_recs,
                "non_machine_generated_rows": non_machine_count,
                "human_verified_rows": human_verified_count,
                "held_out_exposure_rows": held_out_exposure_count,
                "held_out_recording_overlap_count": len(held_out_rec_overlap),
                "protected_held_out_intervals": len(held_out_rows),
                "protected_held_out_recordings": len(held_out_rec_ids),
                "exact_duplicate_intervals": exact_duplicates,
                "class_interval_duplicates": class_interval_duplicates,
                "temporally_overlapping_interval_pairs": overlapping_pairs_count,
                "recordings_with_overlapping_intervals": recordings_with_overlaps,
                "split_recording_leakage": False,
            },
            "unique_recordings_by_class": {k: len(v) for k, v in sorted(recs_by_class.items())},
            "unique_recordings_by_source": {k: len(v) for k, v in sorted(recs_by_source.items())},
            "unique_recordings_by_exposure": {k: len(v) for k, v in sorted(recs_by_exposure.items())},
            "unique_recordings_by_annotation_origin": {k: len(v) for k, v in sorted(recs_by_origin.items())},
            "intervals_by_class": dict(sorted(intervals_by_class.items())),
            "intervals_by_source": dict(sorted(intervals_by_source.items())),
            "intervals_by_exposure": dict(sorted(intervals_by_exposure.items())),
            "intervals_by_annotation_origin": dict(sorted(intervals_by_origin.items())),
            "class_by_source_intervals": {
                k: dict(sorted(v.items())) for k, v in sorted(class_by_source.items())
            },
            "intervals_per_recording_stats": rec_stats,
            "top_10_dominant_recordings": top_recordings,
            "imbalance_and_readiness": {
                "four_class_bird_supported": all(bird_rec_counts[c] >= 20 for c in BIRD_CLASSES_RARITY_ORDER),
                "bird_class_interval_imbalance_ratio": imbalance_ratio,
                "bird_class_recordings": bird_rec_counts,
                "bird_class_intervals": bird_counts,
                "environment_sounds_intervals": intervals_by_class.get("environment_sounds", 0),
                "environment_sounds_recordings": len(recs_by_class.get("environment_sounds", set())),
                "environment_sounds_recommendation": (
                    "Treat environment_sounds as a separate data-collection requirement; "
                    "excluded from 4-class bird splits because only 1 eligible interval/recording exists."
                ),
            },
            "split_summary": {
                sp: {
                    "recordings": len(split_rec_sets.get(sp, set())),
                    "intervals": split_total_ivs.get(sp, 0),
                }
                for sp in ("train", "val", "test", "excluded_environment_only")
                if split_total_ivs.get(sp, 0) > 0
            },
        }

        self._write_outputs(out_dir, audit, manifest_rows, dist_rows)
        return audit

    def _write_csv(self, path: str, rows: List[Any], cls: Any) -> None:
        fieldnames = list(cls.__dataclass_fields__.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r.to_dict())

    def _write_outputs(
        self,
        out_dir: str,
        audit: Dict[str, Any],
        manifest_rows: List[RecordingSplitRow],
        dist_rows: List[SplitDistributionRow],
    ) -> None:
        with open(os.path.join(out_dir, "dataset_audit.json"), "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)

        self._write_csv(os.path.join(out_dir, "recording_split_manifest.csv"), manifest_rows, RecordingSplitRow)
        self._write_csv(os.path.join(out_dir, "split_distribution.csv"), dist_rows, SplitDistributionRow)

        ic = audit["integrity_checks"]
        ir = audit["imbalance_and_readiness"]
        lines = [
            "# Phase 4 Preparation: Training Dataset Audit & Split Report",
            "",
            f"- **Generated At (UTC)**: `{audit['generated_at_utc']}`",
            f"- **Split Seed**: `{audit['seed']}` (`train={audit['split_ratios']['train']}`, `val={audit['split_ratios']['val']}`, `test={audit['split_ratios']['test']}`)",
            "",
            "## 1. Integrity & Provenance Checks",
            "",
            f"- Total training intervals: **{ic['total_training_intervals']}** across **{ic['unique_training_recordings']}** unique recordings",
            f"- Non-machine-generated rows: **{ic['non_machine_generated_rows']}**",
            f"- Human-verified rows: **{ic['human_verified_rows']}**",
            f"- Held-out exposure rows in training: **{ic['held_out_exposure_rows']}**",
            f"- Held-out recording ID overlap: **{ic['held_out_recording_overlap_count']}**",
            f"- Protected held-out preserved separately: **{ic['protected_held_out_intervals']}** intervals across **{ic['protected_held_out_recordings']}** recordings",
            f"- Exact duplicate intervals: **{ic['exact_duplicate_intervals']}**",
            f"- Temporally overlapping interval pairs (within same recording): **{ic['temporally_overlapping_interval_pairs']}** across **{ic['recordings_with_overlapping_intervals']}** recordings",
            f"- Split recording-level leakage: **{ic['split_recording_leakage']}**",
            "",
            "## 2. Unique Recordings & Intervals by Dimension",
            "",
            "### By Class",
        ]
        for k, cnt in audit["intervals_by_class"].items():
            lines.append(f"- `{k}`: {cnt} intervals across {audit['unique_recordings_by_class'].get(k, 0)} recordings")
        lines.extend(["", "### By Source"])
        for k, cnt in audit["intervals_by_source"].items():
            lines.append(f"- `{k}`: {cnt} intervals across {audit['unique_recordings_by_source'].get(k, 0)} recordings")
        lines.extend(["", "### By Exposure"])
        for k, cnt in audit["intervals_by_exposure"].items():
            lines.append(f"- `{k}`: {cnt} intervals across {audit['unique_recordings_by_exposure'].get(k, 0)} recordings")
        lines.extend(["", "### By Annotation Origin"])
        for k, cnt in audit["intervals_by_annotation_origin"].items():
            lines.append(f"- `{k}`: {cnt} intervals across {audit['unique_recordings_by_annotation_origin'].get(k, 0)} recordings")

        lines.extend([
            "",
            "## 3. Four-Class Bird Readiness & Environment Sounds",
            "",
            f"- Four-class bird classifier supported: **{ir['four_class_bird_supported']}**",
            f"- Bird class interval imbalance ratio (max/min): **{ir['bird_class_interval_imbalance_ratio']}x**",
            f"- `environment_sounds`: **{ir['environment_sounds_intervals']}** interval across **{ir['environment_sounds_recordings']}** recording — {ir['environment_sounds_recommendation']}",
            "",
            "## 4. Recording-Grouped Split Summary",
            "",
        ])
        for sp, vals in audit["split_summary"].items():
            lines.append(f"- `{sp}`: {vals['recordings']} recordings, {vals['intervals']} intervals")

        with open(os.path.join(out_dir, "dataset_audit_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
