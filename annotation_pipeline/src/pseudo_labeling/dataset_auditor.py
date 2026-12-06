"""Phase 4 Preparation: Hardened Training Dataset Audit & Grouped Split Designer.

Audits `training_annotations.csv` and `protected_held_out.csv` with fail-closed
integrity checks, nested temporal overlap detection, multi-class recording-grouped
stratified splits, and source/domain-bias analysis.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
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
VALID_TRAINING_CLASSES: Set[str] = set(BIRD_CLASSES_RARITY_ORDER) | {"environment_sounds"}
PERMITTED_TRAINING_EXPOSURES: Set[str] = {"external", "in_sample"}
REQUIRED_HELD_OUT_COLUMNS: Set[str] = {"recording_id", "comparison_id", "model_exposure"}
REQUIRED_TRAINING_COLUMNS: Set[str] = {
    "recording_id",
    "comparison_id",
    "interval_start_sec",
    "interval_end_sec",
    "assigned_class",
    "source",
    "model_exposure",
    "annotation_origin",
    "training_eligibility",
    "is_machine_generated",
    "is_human_verified",
}


def _parse_finite_float(val: Any, field_name: str, row_idx: int) -> float:
    if val is None or str(val).strip() == "":
        raise ValueError(f"Row {row_idx}: missing required numeric field '{field_name}'")
    try:
        parsed = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Row {row_idx}: invalid float '{val}' for '{field_name}'") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Row {row_idx}: non-finite value '{val}' for '{field_name}'")
    return parsed


def _parse_strict_bool(val: Any, field_name: str, row_idx: int) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"true", "1", "yes"}:
            return True
        if norm in {"false", "0", "no"}:
            return False
    raise ValueError(f"Row {row_idx}: invalid boolean '{val}' for '{field_name}'")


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


@dataclass
class IntervalSplitRow:
    recording_id: str
    comparison_id: str
    interval_start_sec: float
    interval_end_sec: float
    assigned_class: str
    split: str
    source: str
    model_exposure: str
    annotation_origin: str
    is_machine_generated: bool
    is_human_verified: bool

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

    def _load_and_validate_held_out(
        self, held_out_path: str, summary_path: str
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        if not os.path.exists(held_out_path):
            raise FileNotFoundError(f"Required protected_held_out.csv missing at {held_out_path}")
        with open(held_out_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing = REQUIRED_HELD_OUT_COLUMNS - fieldnames
            if missing:
                raise ValueError(f"protected_held_out.csv missing required columns: {sorted(missing)}")
            rows = list(reader)

        if not rows:
            raise ValueError("protected_held_out.csv must be non-empty")

        held_out_rec_ids: Set[str] = set()
        seen_held_out_pairs: Set[Tuple[str, str]] = set()
        for idx, row in enumerate(rows, start=1):
            rec_id = str(row.get("recording_id", "") or "").strip()
            if not rec_id:
                raise ValueError(f"protected_held_out.csv row {idx}: blank recording_id")
            comp_id = str(row.get("comparison_id", "") or "").strip()
            if not comp_id:
                raise ValueError(f"protected_held_out.csv row {idx} ({rec_id}): blank comparison_id")
            pair = (rec_id, comp_id)
            if pair in seen_held_out_pairs:
                raise ValueError(f"protected_held_out.csv row {idx}: duplicate (recording_id, comparison_id) {pair}")
            seen_held_out_pairs.add(pair)
            if str(row.get("model_exposure", "") or "").strip() != "held_out_test":
                raise ValueError(
                    f"protected_held_out.csv row {idx}: expected model_exposure='held_out_test', "
                    f"got '{row.get('model_exposure', '')}'"
                )
            held_out_rec_ids.add(rec_id)

        if not os.path.exists(summary_path):
            raise FileNotFoundError(f"Required pseudo_label_summary.json missing at {summary_path}")
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)
        counts_obj = summary_data.get("counts")
        if not isinstance(counts_obj, dict) or "protected_held_out_total" not in counts_obj:
            raise ValueError("pseudo_label_summary.json missing required 'counts.protected_held_out_total'")
        expected_total = counts_obj["protected_held_out_total"]
        if isinstance(expected_total, bool) or not isinstance(expected_total, int) or expected_total < 0:
            raise ValueError(
                f"pseudo_label_summary.json 'counts.protected_held_out_total' must be a non-negative int, "
                f"got {expected_total!r}"
            )
        if len(rows) != expected_total:
            raise ValueError(
                f"protected_held_out.csv row count ({len(rows)}) does not match "
                f"pseudo_label_summary.json protected_held_out_total ({expected_total})"
            )

        has_p2 = "protected_held_out_phase2_assigned" in counts_obj
        has_p3 = "protected_held_out_phase3_unassigned" in counts_obj
        if has_p2 or has_p3:
            if not (has_p2 and has_p3):
                raise ValueError(
                    "pseudo_label_summary.json must include both 'protected_held_out_phase2_assigned' "
                    "and 'protected_held_out_phase3_unassigned' when either is present"
                )
            p2_cnt = counts_obj["protected_held_out_phase2_assigned"]
            p3_cnt = counts_obj["protected_held_out_phase3_unassigned"]
            for k, v in (
                ("protected_held_out_phase2_assigned", p2_cnt),
                ("protected_held_out_phase3_unassigned", p3_cnt),
            ):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ValueError(f"pseudo_label_summary.json 'counts.{k}' must be a non-negative int, got {v!r}")
            if p2_cnt + p3_cnt != expected_total:
                raise ValueError(
                    f"pseudo_label_summary.json protected held-out subcounts ({p2_cnt} + {p3_cnt}) "
                    f"do not sum to protected_held_out_total ({expected_total})"
                )
        return rows, held_out_rec_ids

    def _assign_multiclass_grouped_splits(
        self,
        bird_rec_meta: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Tuple[str, str]]:
        """Assigns each bird recording deterministically to train/val/test accounting for all classes."""
        n_total = len(bird_rec_meta)
        if n_total == 0:
            return {}

        splits = ("train", "val", "test")
        ratios = {"train": self.train_ratio, "val": self.val_ratio, "test": self.test_ratio}

        n_val = round(n_total * self.val_ratio) if n_total >= 3 else 0
        n_test = round(n_total * self.test_ratio) if n_total >= 3 else 0
        if n_val + n_test >= n_total:
            n_val = 1 if n_total >= 3 else 0
            n_test = 1 if n_total >= 3 else 0
        n_train = n_total - n_val - n_test
        target_rec_counts = {"train": n_train, "val": n_val, "test": n_test}

        class_rec_sets: Dict[str, Set[str]] = defaultdict(set)
        for rid, meta in bird_rec_meta.items():
            for cls_name in meta["classes"]:
                if cls_name in BIRD_CLASSES_RARITY_ORDER:
                    class_rec_sets[cls_name].add(rid)

        target_class_recs: Dict[str, Dict[str, float]] = {
            sp: {c: len(class_rec_sets[c]) * ratios[sp] for c in BIRD_CLASSES_RARITY_ORDER}
            for sp in splits
        }

        assigned_recs: Dict[str, int] = {sp: 0 for sp in splits}
        assigned_class_recs: Dict[str, Counter] = {sp: Counter() for sp in splits}
        rec_split: Dict[str, Tuple[str, str]] = {}
        unassigned: Set[str] = set(bird_rec_meta.keys())

        rng = random.Random(self.seed)

        while unassigned:
            # Pick the bird class with the fewest remaining unassigned recordings (deterministic tie-break)
            remaining_by_class = {
                c: sorted(r for r in class_rec_sets[c] if r in unassigned)
                for c in BIRD_CLASSES_RARITY_ORDER
            }
            non_empty = [(len(rids), idx, c, rids) for idx, (c, rids) in enumerate(remaining_by_class.items()) if rids]
            if not non_empty:
                break
            _, _, rarest_cls, candidate_rids = min(non_empty, key=lambda x: (x[0], x[1]))
            rng.shuffle(candidate_rids)

            for rid in candidate_rids:
                if rid not in unassigned:
                    continue
                rec_classes = [c for c in BIRD_CLASSES_RARITY_ORDER if c in bird_rec_meta[rid]["classes"]]
                available_splits = [sp for sp in splits if assigned_recs[sp] < target_rec_counts[sp]]
                if not available_splits:
                    available_splits = list(splits)

                # Score each available split by multi-class deficit sum, then overall recording capacity deficit
                def _split_score(sp: str) -> Tuple[float, float, int]:
                    cls_deficit = sum(
                        target_class_recs[sp][c] - assigned_class_recs[sp][c] for c in rec_classes
                    )
                    cap_deficit = float(target_rec_counts[sp] - assigned_recs[sp])
                    return (cls_deficit, cap_deficit, -splits.index(sp))

                best_sp = max(available_splits, key=_split_score)
                rec_split[rid] = (best_sp, rarest_cls)
                assigned_recs[best_sp] += 1
                for c in rec_classes:
                    assigned_class_recs[best_sp][c] += 1
                unassigned.remove(rid)

        return rec_split

    def audit_and_split(
        self,
        pseudo_labeling_dir: str,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        train_path = os.path.join(pseudo_labeling_dir, "training_annotations.csv")
        held_out_path = os.path.join(pseudo_labeling_dir, "protected_held_out.csv")
        summary_path = os.path.join(pseudo_labeling_dir, "pseudo_label_summary.json")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Missing training_annotations.csv at {train_path}")

        held_out_rows, held_out_rec_ids = self._load_and_validate_held_out(held_out_path, summary_path)

        out_dir = output_dir or pseudo_labeling_dir
        os.makedirs(out_dir, exist_ok=True)

        with open(train_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = REQUIRED_TRAINING_COLUMNS - fieldnames
            if missing_cols:
                raise ValueError(f"training_annotations.csv missing required columns: {sorted(missing_cols)}")
            train_rows = list(reader)

        seen_exact_keys: Set[Tuple[str, str, float, float]] = set()
        seen_class_interval_keys: Set[Tuple[str, float, float, str]] = set()
        interval_labels_by_span: Dict[Tuple[str, float, float], Set[str]] = defaultdict(set)

        intervals_by_rec: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
        recs_by_class: Dict[str, Set[str]] = defaultdict(set)
        recs_by_source: Dict[str, Set[str]] = defaultdict(set)
        recs_by_exposure: Dict[str, Set[str]] = defaultdict(set)
        recs_by_origin: Dict[str, Set[str]] = defaultdict(set)
        recs_by_class_and_source: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))

        intervals_by_class: Counter = Counter()
        intervals_by_source: Counter = Counter()
        intervals_by_exposure: Counter = Counter()
        intervals_by_origin: Counter = Counter()
        class_by_source: Dict[str, Counter] = defaultdict(Counter)

        rec_meta: Dict[str, Dict[str, Any]] = {}

        for idx, r in enumerate(train_rows, start=1):
            rec_id = str(r.get("recording_id", "") or "").strip()
            if not rec_id:
                raise ValueError(f"Row {idx}: blank recording_id")

            cid = str(r.get("comparison_id", "") or "").strip()
            if not cid:
                raise ValueError(f"Row {idx} ({rec_id}): blank comparison_id")
            start_s = _parse_finite_float(r.get("interval_start_sec"), "interval_start_sec", idx)
            end_s = _parse_finite_float(r.get("interval_end_sec"), "interval_end_sec", idx)
            if end_s <= start_s:
                raise ValueError(
                    f"Row {idx} ({rec_id}): interval_end_sec ({end_s}) must be > interval_start_sec ({start_s})"
                )

            cls_name = str(r.get("assigned_class", "") or "").strip()
            if cls_name not in VALID_TRAINING_CLASSES:
                raise ValueError(f"Row {idx} ({rec_id}): unrecognized assigned_class '{cls_name}'")

            source = str(r.get("source", "") or "").strip()
            if not source:
                raise ValueError(f"Row {idx} ({rec_id}): blank source")
            exposure = str(r.get("model_exposure", "") or "").strip()
            if not exposure:
                raise ValueError(f"Row {idx} ({rec_id}): blank model_exposure")
            origin = str(r.get("annotation_origin", "") or "").strip()
            if not origin:
                raise ValueError(f"Row {idx} ({rec_id}): blank annotation_origin")

            is_machine = _parse_strict_bool(r.get("is_machine_generated"), "is_machine_generated", idx)
            is_human = _parse_strict_bool(r.get("is_human_verified"), "is_human_verified", idx)
            is_elig = _parse_strict_bool(r.get("training_eligibility"), "training_eligibility", idx)
            if not is_machine:
                raise ValueError(f"Row {idx} ({rec_id}): is_machine_generated must be True")
            if is_human:
                raise ValueError(f"Row {idx} ({rec_id}): is_human_verified must be False")
            if not is_elig:
                raise ValueError(f"Row {idx} ({rec_id}): training_eligibility must be True")

            if exposure == "held_out_test" or rec_id in held_out_rec_ids:
                raise ValueError(f"Row {idx}: held-out leakage detected for recording_id='{rec_id}'")
            if exposure not in PERMITTED_TRAINING_EXPOSURES:
                raise ValueError(
                    f"Row {idx} ({rec_id}): invalid model_exposure '{exposure}'; "
                    f"expected one of {sorted(PERMITTED_TRAINING_EXPOSURES)}"
                )

            ek = (rec_id, cid, start_s, end_s)
            if ek in seen_exact_keys:
                raise ValueError(f"Row {idx}: duplicate interval key {ek}")
            seen_exact_keys.add(ek)

            ck = (rec_id, round(start_s, 6), round(end_s, 6), cls_name)
            if ck in seen_class_interval_keys:
                raise ValueError(
                    f"Row {idx}: duplicate interval (independent of comparison_id) {ck}"
                )
            seen_class_interval_keys.add(ck)

            span_key = (rec_id, round(start_s, 6), round(end_s, 6))
            interval_labels_by_span[span_key].add(cls_name)
            if len(interval_labels_by_span[span_key]) > 1:
                raise ValueError(
                    f"Row {idx}: conflicting labels {sorted(interval_labels_by_span[span_key])} "
                    f"for same recording/time interval {span_key}"
                )

            if rec_id in rec_meta:
                if rec_meta[rec_id]["source"] != source:
                    raise ValueError(
                        f"Row {idx}: inconsistent source for recording_id='{rec_id}': "
                        f"'{rec_meta[rec_id]['source']}' vs '{source}'"
                    )
                if rec_meta[rec_id]["model_exposure"] != exposure:
                    raise ValueError(
                        f"Row {idx}: inconsistent model_exposure for recording_id='{rec_id}': "
                        f"'{rec_meta[rec_id]['model_exposure']}' vs '{exposure}'"
                    )
            else:
                rec_meta[rec_id] = {
                    "source": source,
                    "model_exposure": exposure,
                    "classes": set(),
                    "interval_count": 0,
                }

            rec_meta[rec_id]["classes"].add(cls_name)
            rec_meta[rec_id]["interval_count"] += 1

            intervals_by_rec[rec_id].append((start_s, end_s, cls_name))
            recs_by_class[cls_name].add(rec_id)
            recs_by_source[source].add(rec_id)
            recs_by_exposure[exposure].add(rec_id)
            recs_by_origin[origin].add(rec_id)
            recs_by_class_and_source[cls_name][source].add(rec_id)

            intervals_by_class[cls_name] += 1
            intervals_by_source[source] += 1
            intervals_by_exposure[exposure] += 1
            intervals_by_origin[origin] += 1
            class_by_source[cls_name][source] += 1

        # 2. Temporal overlap check (handles nested and multi-way overlaps)
        overlapping_pairs_count = 0
        recordings_with_overlaps = 0
        for rec_id, ivs in intervals_by_rec.items():
            ivs_sorted = sorted(ivs, key=lambda x: (x[0], x[1]))
            rec_overlaps = 0
            for i in range(len(ivs_sorted)):
                end_i = ivs_sorted[i][1]
                for j in range(i + 1, len(ivs_sorted)):
                    if ivs_sorted[j][0] < end_i - 1e-6:
                        rec_overlaps += 1
                    else:
                        break
            if rec_overlaps > 0:
                overlapping_pairs_count += rec_overlaps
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

        # 4. Multi-class recording-grouped splits (exclude environment_sounds-only recordings)
        bird_rec_meta: Dict[str, Dict[str, Any]] = {}
        env_only_recs: List[str] = []
        for rid in sorted(rec_meta.keys()):
            if any(c in BIRD_CLASSES_RARITY_ORDER for c in rec_meta[rid]["classes"]):
                bird_rec_meta[rid] = rec_meta[rid]
            else:
                env_only_recs.append(rid)

        rec_split = self._assign_multiclass_grouped_splits(bird_rec_meta)
        for rid in env_only_recs:
            rec_split[rid] = ("excluded_environment_only", "environment_sounds")

        split_rec_sets: Dict[str, Set[str]] = defaultdict(set)
        for rid, (sp, _) in rec_split.items():
            split_rec_sets[sp].add(rid)
        if (
            split_rec_sets["train"] & split_rec_sets["val"]
            or split_rec_sets["train"] & split_rec_sets["test"]
            or split_rec_sets["val"] & split_rec_sets["test"]
        ):
            raise AssertionError("Recording-level leakage detected across train/val/test splits")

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

        split_class_recs: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        split_class_ivs: Counter = Counter()
        split_total_ivs: Counter = Counter()
        interval_manifest_rows: List[IntervalSplitRow] = []
        env_recs_all: Set[str] = set()

        for r in train_rows:
            rid = str(r.get("recording_id", "")).strip()
            cid = str(r.get("comparison_id", "")).strip()
            start_s = _parse_finite_float(r.get("interval_start_sec"), "interval_start_sec", 0)
            end_s = _parse_finite_float(r.get("interval_end_sec"), "interval_end_sec", 0)
            cls_name = str(r.get("assigned_class", "")).strip()
            source = str(r.get("source", "")).strip()
            exposure = str(r.get("model_exposure", "")).strip()
            origin = str(r.get("annotation_origin", "")).strip()

            # Ensure environment_sounds intervals never enter the 4-class bird splits,
            # even when a recording contains both bird and environment_sounds labels.
            if cls_name == "environment_sounds":
                iv_split = "excluded_environment"
                env_recs_all.add(rid)
            else:
                iv_split, _ = rec_split[rid]

            interval_manifest_rows.append(
                IntervalSplitRow(
                    recording_id=rid,
                    comparison_id=cid,
                    interval_start_sec=start_s,
                    interval_end_sec=end_s,
                    assigned_class=cls_name,
                    split=iv_split,
                    source=source,
                    model_exposure=exposure,
                    annotation_origin=origin,
                    is_machine_generated=True,
                    is_human_verified=False,
                )
            )
            split_class_recs[(iv_split, cls_name)].add(rid)
            split_class_ivs[(iv_split, cls_name)] += 1
            split_total_ivs[iv_split] += 1

        interval_manifest_rows.sort(
            key=lambda x: (x.recording_id, x.interval_start_sec, x.interval_end_sec, x.comparison_id)
        )

        dist_rows: List[SplitDistributionRow] = []
        for sp in ("train", "val", "test", "excluded_environment"):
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

        # 5. Domain-bias & readiness assessment
        unique_recs_by_class_and_source = {
            c: {s: len(rids) for s, rids in sorted(src_map.items())}
            for c, src_map in sorted(recs_by_class_and_source.items())
        }
        source_exclusive_classes: List[str] = []
        highly_source_correlated_classes: Dict[str, Dict[str, Any]] = {}
        for c, src_counts in unique_recs_by_class_and_source.items():
            tot_c_recs = len(recs_by_class[c])
            if tot_c_recs == 0:
                continue
            top_src, top_cnt = max(src_counts.items(), key=lambda kv: (kv[1], kv[0]))
            share = round(top_cnt / tot_c_recs, 4)
            if len(src_counts) == 1:
                source_exclusive_classes.append(c)
            if share >= 0.85:
                highly_source_correlated_classes[c] = {
                    "dominant_source": top_src,
                    "dominant_source_recordings": top_cnt,
                    "total_class_recordings": tot_c_recs,
                    "dominant_source_share": share,
                }

        bird_counts = {c: intervals_by_class.get(c, 0) for c in BIRD_CLASSES_RARITY_ORDER}
        bird_rec_counts = {c: len(recs_by_class.get(c, set())) for c in BIRD_CLASSES_RARITY_ORDER}
        max_bird_iv = max(bird_counts.values()) if bird_counts else 0
        min_bird_iv = min(v for v in bird_counts.values() if v > 0) if any(bird_counts.values()) else 0
        imbalance_ratio = round(max_bird_iv / min_bird_iv, 2) if min_bird_iv > 0 else 0.0

        corr_details = ", ".join(
            f"{c} ({info['dominant_source_share'] * 100:.1f}% {info['dominant_source']})"
            for c, info in sorted(highly_source_correlated_classes.items())
        )
        cross_source_text = (
            "Limited cross-source generalization testability: "
            + (f"source-exclusive classes={source_exclusive_classes}; " if source_exclusive_classes else "")
            + (f"highly source-correlated classes: {corr_details}. " if corr_details else "no single-source dominance >=85%. ")
            + "Internal val/test splits primarily measure agreement with machine-generated labels within "
            "the same source distribution, not real-world accuracy or cross-domain generalization."
        )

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
                "non_machine_generated_rows": 0,
                "human_verified_rows": 0,
                "held_out_exposure_rows": 0,
                "held_out_recording_overlap_count": 0,
                "protected_held_out_intervals": len(held_out_rows),
                "protected_held_out_recordings": len(held_out_rec_ids),
                "exact_duplicate_intervals": 0,
                "conflicting_interval_labels": 0,
                "temporally_overlapping_interval_pairs": overlapping_pairs_count,
                "recordings_with_overlapping_intervals": recordings_with_overlaps,
                "split_recording_leakage": False,
            },
            "unique_recordings_by_class": {k: len(v) for k, v in sorted(recs_by_class.items())},
            "unique_recordings_by_source": {k: len(v) for k, v in sorted(recs_by_source.items())},
            "unique_recordings_by_exposure": {k: len(v) for k, v in sorted(recs_by_exposure.items())},
            "unique_recordings_by_annotation_origin": {k: len(v) for k, v in sorted(recs_by_origin.items())},
            "unique_recordings_by_class_and_source": unique_recs_by_class_and_source,
            "intervals_by_class": dict(sorted(intervals_by_class.items())),
            "intervals_by_source": dict(sorted(intervals_by_source.items())),
            "intervals_by_exposure": dict(sorted(intervals_by_exposure.items())),
            "intervals_by_annotation_origin": dict(sorted(intervals_by_origin.items())),
            "class_by_source_intervals": {
                k: dict(sorted(v.items())) for k, v in sorted(class_by_source.items())
            },
            "intervals_per_recording_stats": rec_stats,
            "top_10_dominant_recordings": top_recordings,
            "domain_bias_and_readiness": {
                "source_exclusive_classes": source_exclusive_classes,
                "highly_source_correlated_classes": highly_source_correlated_classes,
                "cross_source_generalization_assessment": cross_source_text,
                "evaluation_provenance_notice": (
                    "All labels in training_annotations.csv are machine-generated (is_machine_generated=True, "
                    "is_human_verified=False). Model evaluation against these splits measures agreement with "
                    "machine-generated labels, not independently verified ground-truth accuracy."
                ),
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
                    "intervals": split_total_ivs.get(
                        "excluded_environment" if sp == "excluded_environment_only" else sp, 0
                    )
                    if sp != "excluded_environment_only"
                    else sum(
                        1
                        for x in interval_manifest_rows
                        if x.recording_id in split_rec_sets.get("excluded_environment_only", set())
                    ),
                }
                for sp in ("train", "val", "test", "excluded_environment_only")
                if split_rec_sets.get(sp)
            },
            "environment_exclusion_summary": {
                "excluded_environment_intervals": split_total_ivs.get("excluded_environment", 0),
                "recordings_with_environment_intervals": len(env_recs_all),
                "environment_only_recordings": len(split_rec_sets.get("excluded_environment_only", set())),
                "mixed_bird_and_environment_recordings": len(
                    env_recs_all - split_rec_sets.get("excluded_environment_only", set())
                ),
            },
        }

        self._write_outputs(out_dir, audit, manifest_rows, interval_manifest_rows, dist_rows)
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
        interval_manifest_rows: List[IntervalSplitRow],
        dist_rows: List[SplitDistributionRow],
    ) -> None:
        with open(os.path.join(out_dir, "dataset_audit.json"), "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)

        self._write_csv(os.path.join(out_dir, "recording_split_manifest.csv"), manifest_rows, RecordingSplitRow)
        self._write_csv(os.path.join(out_dir, "interval_split_manifest.csv"), interval_manifest_rows, IntervalSplitRow)
        self._write_csv(os.path.join(out_dir, "split_distribution.csv"), dist_rows, SplitDistributionRow)

        ic = audit["integrity_checks"]
        db = audit["domain_bias_and_readiness"]
        lines = [
            "# Phase 4 Preparation: Training Dataset Audit & Split Report",
            "",
            f"- **Generated At (UTC)**: `{audit['generated_at_utc']}`",
            f"- **Split Seed**: `{audit['seed']}` (`train={audit['split_ratios']['train']}`, `val={audit['split_ratios']['val']}`, `test={audit['split_ratios']['test']}`)",
            "",
            "> **Provenance Notice**: " + db["evaluation_provenance_notice"],
            "",
            "## 1. Integrity & Provenance Checks (Fail-Closed)",
            "",
            f"- Total training intervals: **{ic['total_training_intervals']}** across **{ic['unique_training_recordings']}** unique recordings",
            f"- Non-machine-generated rows: **{ic['non_machine_generated_rows']}**",
            f"- Human-verified rows: **{ic['human_verified_rows']}**",
            f"- Held-out exposure rows in training: **{ic['held_out_exposure_rows']}**",
            f"- Held-out recording ID overlap: **{ic['held_out_recording_overlap_count']}**",
            f"- Protected held-out preserved separately: **{ic['protected_held_out_intervals']}** intervals across **{ic['protected_held_out_recordings']}** recordings",
            f"- Exact duplicate intervals: **{ic['exact_duplicate_intervals']}**",
            f"- Conflicting interval labels: **{ic['conflicting_interval_labels']}**",
            f"- Temporally overlapping interval pairs (within same recording): **{ic['temporally_overlapping_interval_pairs']}** across **{ic['recordings_with_overlapping_intervals']}** recordings",
            f"- Split recording-level leakage: **{ic['split_recording_leakage']}**",
            "",
            "## 2. Unique Recordings by Class & Source",
            "",
        ]
        for cls_name, src_map in audit["unique_recordings_by_class_and_source"].items():
            lines.append(f"- `{cls_name}` (total {audit['unique_recordings_by_class'].get(cls_name, 0)} recs): {src_map}")

        lines.extend([
            "",
            "## 3. Domain Bias & Cross-Source Generalization Assessment",
            "",
            f"- Source-exclusive classes: `{db['source_exclusive_classes']}`",
            f"- Highly source-correlated classes (>=85% recordings from one source): `{list(db['highly_source_correlated_classes'].keys())}`",
            f"- Bird class interval imbalance ratio (max/min): **{db['bird_class_interval_imbalance_ratio']}x**",
            f"- Cross-source assessment: {db['cross_source_generalization_assessment']}",
            f"- `environment_sounds`: **{db['environment_sounds_intervals']}** interval across **{db['environment_sounds_recordings']}** recording — {db['environment_sounds_recommendation']}",
            "",
            "## 4. Recording-Grouped Split Summary",
            "",
        ])
        for sp, vals in audit["split_summary"].items():
            lines.append(f"- `{sp}`: {vals['recordings']} recordings, {vals['intervals']} intervals")

        ee = audit["environment_exclusion_summary"]
        lines.extend([
            "",
            "## 5. Environment Sounds Exclusion Summary",
            "",
            f"- Excluded `environment_sounds` intervals (`excluded_environment` in `interval_split_manifest.csv`): **{ee['excluded_environment_intervals']}**",
            f"- Recordings containing `environment_sounds` intervals: **{ee['recordings_with_environment_intervals']}** "
            f"(environment-only: {ee['environment_only_recordings']}, mixed bird+environment: {ee['mixed_bird_and_environment_recordings']})",
        ])

        with open(os.path.join(out_dir, "dataset_audit_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
