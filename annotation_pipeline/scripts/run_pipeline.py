#!/usr/bin/env python3
"""Central CLI and Orchestrator for Dual-Model Audio Annotation Pipeline.

Provides commands to:
  inspect-model   : Inspect Rwandan and BirdNET model configurations
  build-inventory : Build and validate recording inventory
  run-birdnet     : Run BirdNET inference
  run-rwandan     : Run Rwandan Edge Impulse standalone model inference
  compare         : Align timestamps and compare model predictions
  annotate        : Apply configurable decision rules to generate annotations
  validate        : Validate schemas, target taxonomy classes, and protections
  report          : Generate structured metrics and markdown reports
  pilot           : Run end-to-end pilot on representative sample (10-20 recordings)
  all             : Run full pipeline across target recordings
"""

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Set

# Ensure project root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from annotation_pipeline.src.inventory.manifest_loader import ManifestLoader, RecordingRecord
from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter, BirdNetPrediction
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter, RwandanPrediction
from annotation_pipeline.src.comparison.time_aligner import TimeAligner
from annotation_pipeline.src.comparison.model_comparator import ModelComparator, ComparisonRecord
from annotation_pipeline.src.annotation.rule_engine import RuleEngine, AnnotationRecord
from annotation_pipeline.src.validation.validator import PipelineValidator
from annotation_pipeline.src.reporting.report_generator import ReportGenerator
from annotation_pipeline.src.evaluation.evaluator import PipelineEvaluator
from annotation_pipeline.src.pseudo_labeling.pseudo_labeler import PseudoLabeler, PseudoLabelingResult
from annotation_pipeline.src.pseudo_labeling.dataset_auditor import TrainingDatasetAuditor

logger = logging.getLogger("annotation_pipeline")


def setup_logging(run_dir: Optional[str] = None, verbose: bool = False) -> None:
    """Configures console and file logging."""
    log_level = logging.DEBUG if verbose else logging.INFO
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    handlers = [logging.StreamHandler(sys.stdout)]
    if run_dir:
        log_dir = os.path.join(run_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, "pipeline.log"), encoding="utf-8")
        handlers.append(file_handler)

    logging.basicConfig(level=log_level, format=log_format, handlers=handlers, force=True)


class ProcessTreeMonitor:
    """Monitors resource usage across the parent Python process and all child processes recursively."""

    def __init__(self, sample_interval_sec: float = 0.2):
        import psutil
        self.sample_interval = sample_interval_sec
        self.parent = psutil.Process()
        self._stop_event = threading.Event()
        self._thread = None
        self.parent_peak_ram_mb = round(self.parent.memory_info().rss / (1024 * 1024), 2)
        self.child_peak_ram_mb = 0.0
        self.combined_peak_ram_mb = self.parent_peak_ram_mb
        self._start_parent_cpu = None
        self._end_parent_cpu = None
        self._seen_child_pids = set()

    def start(self):
        self._start_parent_cpu = self.parent.cpu_times()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def _monitor_loop(self):
        import psutil
        while not self._stop_event.is_set():
            try:
                p_mem = self.parent.memory_info().rss / (1024 * 1024)
                if p_mem > self.parent_peak_ram_mb:
                    self.parent_peak_ram_mb = p_mem

                children = self.parent.children(recursive=True)
                c_mem_total = 0.0
                for c in children:
                    try:
                        c_rss = c.memory_info().rss / (1024 * 1024)
                        c_mem_total += c_rss
                        self._seen_child_pids.add(c.pid)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                if c_mem_total > self.child_peak_ram_mb:
                    self.child_peak_ram_mb = c_mem_total

                combined = p_mem + c_mem_total
                if combined > self.combined_peak_ram_mb:
                    self.combined_peak_ram_mb = combined
            except Exception:
                pass
            self._stop_event.wait(self.sample_interval)

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._end_parent_cpu = self.parent.cpu_times()

    def get_summary(self, elapsed_sec: float) -> Dict:
        p_user = (self._end_parent_cpu.user - self._start_parent_cpu.user) if self._start_parent_cpu and self._end_parent_cpu else 0.0
        p_sys = (self._end_parent_cpu.system - self._start_parent_cpu.system) if self._start_parent_cpu and self._end_parent_cpu else 0.0
        p_total = p_user + p_sys
        p_cpu_pct = (p_total / elapsed_sec * 100) if elapsed_sec > 0 else 0.0

        return {
            "parent_peak_ram_mb": round(self.parent_peak_ram_mb, 2),
            "child_peak_ram_mb": round(self.child_peak_ram_mb, 2),
            "combined_peak_ram_mb": round(max(self.combined_peak_ram_mb, self.parent_peak_ram_mb), 2),
            "parent_cpu_user_seconds": round(p_user, 2),
            "parent_cpu_system_seconds": round(p_sys, 2),
            "parent_cpu_utilization_pct": round(p_cpu_pct, 2),
            "total_child_processes_monitored": len(self._seen_child_pids),
            "monitoring_explanation": (
                "Parent Python process sits idle in a blocking wait during child subprocess execution, "
                "explaining the parent's low CPU utilization (~1%) and moderate memory (~94 MB). "
                "Child processes (BirdNET TensorFlow / TFLite and Rwandan C++ runner) perform the actual "
                "DSP and neural network compute."
            ),
        }


class PipelineOrchestrator:
    def __init__(
        self,
        run_dir: str,
        config_path: Optional[str] = None,
        taxonomy_path: Optional[str] = None,
        dry_run: bool = False,
        resume: bool = False,
    ):
        self.run_dir = os.path.abspath(run_dir)
        self.dry_run = dry_run
        self.resume = resume
        self.project_root = PROJECT_ROOT

        # Load configs
        default_cfg_path = os.path.join(PROJECT_ROOT, "annotation_pipeline", "config", "pipeline_config.json")
        default_tax_path = os.path.join(PROJECT_ROOT, "annotation_pipeline", "config", "taxonomy_config.json")

        cfg_file = config_path or default_cfg_path
        tax_file = taxonomy_path or default_tax_path
        self.config_path = cfg_file
        self.taxonomy_path = tax_file

        with open(cfg_file, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        with open(tax_file, "r", encoding="utf-8") as f:
            self.taxonomy_config = json.load(f)

        # Initialize directories
        self.inv_dir = os.path.join(self.run_dir, "inventory")
        self.birdnet_dir = os.path.join(self.run_dir, "birdnet")
        self.rwandan_dir = os.path.join(self.run_dir, "rwandan")
        self.comp_dir = os.path.join(self.run_dir, "comparison")
        self.final_dir = os.path.join(self.run_dir, "final")
        self.logs_dir = os.path.join(self.run_dir, "logs")

        for d in [self.inv_dir, self.birdnet_dir, self.rwandan_dir, self.comp_dir, self.final_dir, self.logs_dir]:
            os.makedirs(d, exist_ok=True)

        setup_logging(self.run_dir)

    def cmd_inspect_model(self) -> None:
        """Inspects and prints metadata for both models."""
        logger.info("=== Model Metadata Inspection ===")
        rw_cfg = self.config["rwandan_model"]
        rw_adapter = RwandanAdapter(
            runner_executable=rw_cfg["runner_executable"],
            project_root=self.project_root,
        )
        try:
            rw_meta = rw_adapter.get_model_metadata()
            logger.info("Rwandan Model Metadata: %s", json.dumps(rw_meta, indent=2))
        except Exception as e:
            logger.error("Failed to read Rwandan model metadata: %s", e)

        bn_cfg = self.config["birdnet"]
        logger.info("BirdNET-Analyzer Configuration: %s", json.dumps(bn_cfg, indent=2))
        logger.info("Target Taxonomy Classes: %s", json.dumps(self.taxonomy_config["target_taxonomy"], indent=2))

    def cmd_build_inventory(
        self,
        limit: Optional[int] = None,
        source_filter: Optional[str] = None,
        pilot_mode: bool = False,
        count_per_group: int = 2,
        include_extra_recording_ids: Optional[List[str]] = None,
    ) -> List[RecordingRecord]:
        """Loads and validates inventory, writing inventory.csv to run_dir."""
        logger.info("Building recording inventory...")
        loader = ManifestLoader(project_root=self.project_root)
        records = loader.load()
        val_report = loader.validate_inventory()
        logger.info("Inventory validation report: %s", json.dumps(val_report))

        if pilot_mode:
            logger.info("Selecting representative pilot subset across 7 stratified groups (count_per_group=%d)...", count_per_group)
            records = loader.get_pilot_records(count_per_group=count_per_group, include_extra_recording_ids=include_extra_recording_ids)
        elif source_filter:
            records = [r for r in records if r.source == source_filter]
            logger.info("Filtered inventory by source '%s': %d records", source_filter, len(records))

        if limit and len(records) > limit:
            records = records[:limit]
            logger.info("Applied limit: %d records", limit)

        out_path = os.path.join(self.inv_dir, "inventory.csv")
        loader.export_inventory_csv(out_path, records=records)
        logger.info("Inventory ready at %s (%d records)", out_path, len(records))
        return records

    def _load_run_inventory(self) -> List[RecordingRecord]:
        inv_file = os.path.join(self.inv_dir, "inventory.csv")
        if not os.path.exists(inv_file):
            return self.cmd_build_inventory()

        records = []
        with open(inv_file, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel = row.get("file_path", "")
                abs_p = os.path.normpath(os.path.join(self.project_root, rel))
                if not os.path.exists(abs_p):
                    candidate = os.path.normpath(os.path.join(self.project_root, "corpus", rel))
                    if os.path.exists(candidate):
                        abs_p = candidate

                records.append(
                    RecordingRecord(
                        recording_id=row.get("recording_id", ""),
                        file_path=rel,
                        file_name=row.get("file_name", ""),
                        source=row.get("source", ""),
                        source_recording_id=row.get("source_recording_id", ""),
                        species=row.get("species", ""),
                        species_common_name=row.get("species_common_name", ""),
                        source_label=row.get("source_label", ""),
                        mapped_class=row.get("mapped_class", ""),
                        original_split=row.get("original_split", ""),
                        effective_duration_sec=float(row.get("effective_duration_sec", 0.0)),
                        sample_rate_hz=int(float(row.get("sample_rate_hz", 0))),
                        channels=int(float(row.get("channels", 1))),
                        audio_format=row.get("audio_format", ""),
                        sha256=row.get("sha256", ""),
                        mp3_integrity_status=row.get("mp3_integrity_status", ""),
                        quality_quality_status=row.get("quality_quality_status", ""),
                        quality_issue_flags=row.get("quality_issue_flags", ""),
                        model_exposure=row.get("model_exposure", "external"),
                        absolute_file_path=abs_p,
                    )
                )
        return records

    def cmd_run_birdnet(self) -> List[BirdNetPrediction]:
        """Runs BirdNET inference with resumability and checkpointing."""
        logger.info("Starting BirdNET inference stage...")
        records = self._load_run_inventory()
        out_csv = os.path.join(self.birdnet_dir, "birdnet_predictions.csv")

        bn_cfg = self.config["birdnet"]
        adapter = BirdNetAdapter(
            min_conf=bn_cfg["min_conf"],
            overlap=bn_cfg["overlap"],
            threads=bn_cfg["threads"],
            batch_size=bn_cfg["batch_size"],
            sensitivity=bn_cfg["sensitivity"],
            model_version=bn_cfg["version"],
            window_duration_sec=bn_cfg.get("window_duration_sec", 3.0),
        )

        completed_ids: Set[str] = set()
        existing_predictions: List[BirdNetPrediction] = []

        if self.resume and os.path.exists(out_csv):
            from annotation_pipeline.src.birdnet.birdnet_adapter import NON_EVENT_LABELS
            with open(out_csv, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    completed_ids.add(r["recording_id"])
                    sci = r["scientific_name"]
                    com = r["common_name"]
                    if sci and sci != "none":
                        mapped_cls, is_tgt = adapter.map_species(sci, com)
                        sci_l = sci.lower()
                        if sci_l in NON_EVENT_LABELS:
                            det_status = "no_detection"
                        elif not mapped_cls:
                            det_status = "unrecognized_label"
                        else:
                            det_status = "detected"
                    else:
                        mapped_cls = r.get("mapped_target_class", "")
                        is_tgt = str(r.get("is_target_species", "false")).lower() == "true"
                        det_status = r.get("detection_status", "no_detection")

                    existing_predictions.append(
                        BirdNetPrediction(
                            recording_id=r["recording_id"],
                            file_path=r["file_path"],
                            start_sec=float(r["start_sec"]),
                            end_sec=float(r["end_sec"]),
                            scientific_name=sci,
                            common_name=com,
                            confidence=float(r["confidence"]),
                            mapped_target_class=mapped_cls,
                            is_target_species=is_tgt,
                            detection_status=det_status,
                            model_version=r["model_version"],
                            inference_config=r["inference_config"],
                        )
                    )
            # Re-export to keep persisted CSV in sync with latest taxonomy mappings
            adapter.export_predictions_csv(existing_predictions, out_csv)
            logger.info("Resuming BirdNET: %d recordings already completed (taxonomy verified/remapped)", len(completed_ids))

        all_predictions = list(existing_predictions)
        pending_records = [rec for rec in records if rec.recording_id not in completed_ids]
        bn_mode = bn_cfg.get("inference_mode", "directory_batch")

        if pending_records and not self.dry_run:
            if bn_mode == "directory_batch":
                logger.info(
                    "Executing BirdNET directory-level batch analysis for %d recordings (threads=%d, batch_size=%d)...",
                    len(pending_records), adapter.threads, adapter.batch_size,
                )
                t0 = time.time()
                batch_preds = adapter.process_recordings_directory(
                    pending_records,
                    batch_size=adapter.batch_size,
                    threads=adapter.threads,
                )
                elapsed = time.time() - t0
                logger.info("BirdNET directory batch completed in %.2fs (%d predictions)", elapsed, len(batch_preds))
                all_predictions.extend(batch_preds)
                adapter.export_predictions_csv(all_predictions, out_csv)
            else:
                for idx, rec in enumerate(pending_records, 1):
                    logger.info("[%d/%d] BirdNET: %s (%s, %.2fs)", idx, len(pending_records), rec.recording_id, rec.audio_format, rec.effective_duration_sec)
                    t0 = time.time()
                    preds = adapter.process_recording(
                        recording_id=rec.recording_id,
                        file_path=rec.file_path,
                        absolute_file_path=rec.absolute_file_path,
                        effective_duration_sec=rec.effective_duration_sec,
                    )
                    elapsed = time.time() - t0
                    logger.debug("BirdNET %s yielded %d predictions (%.2fs)", rec.recording_id, len(preds), elapsed)
                    all_predictions.extend(preds)
                    adapter.export_predictions_csv(all_predictions, out_csv)
                    completed_ids.add(rec.recording_id)

        logger.info("BirdNET inference finished: %d total predictions", len(all_predictions))
        return all_predictions

    def cmd_run_rwandan(self) -> List[RwandanPrediction]:
        """Runs Rwandan Edge Impulse standalone model inference."""
        logger.info("Starting Rwandan model inference stage...")
        records = self._load_run_inventory()
        out_csv = os.path.join(self.rwandan_dir, "rwandan_model_predictions.csv")

        completed_ids: Set[str] = set()
        existing_predictions: List[RwandanPrediction] = []

        if self.resume and os.path.exists(out_csv):
            with open(out_csv, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    completed_ids.add(r["recording_id"])
                    pad_samples = int(r["padding_samples"])
                    existing_predictions.append(
                        RwandanPrediction(
                            recording_id=r["recording_id"],
                            file_path=r["file_path"],
                            start_sec=float(r["start_sec"]),
                            end_sec=float(r["end_sec"]),
                            window_index=int(r["window_index"]),
                            is_padded=r["is_padded"].lower() == "true",
                            padding_samples=pad_samples,
                            bulbul_score=float(r["bulbul_score"]),
                            chubbs_cis_score=float(r["chubbs_cis_score"]),
                            comwaxbill_score=float(r["comwaxbill_score"]),
                            other_score=float(r["other_score"]),
                            red_billed_quelea_score=float(r["red_billed_quelea_score"]),
                            village_weaver_score=float(r["village_weaver_score"]),
                            wbrchat_score=float(r["wbrchat_score"]),
                            yellow_fronted_canary_score=float(r["yellow_fronted_canary_score"]),
                            winning_index=int(r["winning_index"]),
                            winning_class=r["winning_class"],
                            winning_score=float(r["winning_score"]),
                            mapped_target_class=r["mapped_target_class"],
                            model_version=r["model_version"],
                            model_exposure=r["model_exposure"],
                            dsp_time_ms=float(r["dsp_time_ms"]),
                            classification_time_ms=float(r["classification_time_ms"]),
                            status=r["status"],
                            real_samples=int(r.get("real_samples", 48000 - pad_samples)),
                            actual_duration_sec=float(r.get("actual_duration_sec", r["end_sec"])),
                            valid_audio_fraction=float(r.get("valid_audio_fraction", (48000 - pad_samples) / 48000.0)),
                            window_real_duration_sec=float(r.get("window_real_duration_sec", float(r.get("real_samples", 48000 - pad_samples)) / 32000.0)),
                        )
                    )
            logger.info("Resuming Rwandan: %d recordings already completed", len(completed_ids))

        rw_cfg = self.config["rwandan_model"]
        adapter = RwandanAdapter(
            runner_executable=rw_cfg["runner_executable"],
            project_root=self.project_root,
            sample_rate_hz=rw_cfg["sample_rate_hz"],
            window_duration_sec=rw_cfg["window_duration_sec"],
            hop_duration_sec=rw_cfg["hop_duration_sec"],
            scale_factor=rw_cfg["scale_factor"],
            min_usable_audio_sec=rw_cfg.get("min_usable_audio_sec", 0.50),
        )

        all_predictions = list(existing_predictions)
        adapter.start_runner()

        try:
            for idx, rec in enumerate(records, 1):
                if rec.recording_id in completed_ids:
                    continue

                logger.info("[%d/%d] Rwandan: %s (%s, exp=%s)", idx, len(records), rec.recording_id, rec.audio_format, rec.model_exposure)
                if self.dry_run:
                    continue

                preds = adapter.process_recording(
                    recording_id=rec.recording_id,
                    file_path=rec.file_path,
                    absolute_file_path=rec.absolute_file_path,
                    model_exposure=rec.model_exposure,
                    effective_duration_sec=rec.effective_duration_sec,
                )

                all_predictions.extend(preds)
                adapter.export_predictions_csv(all_predictions, out_csv)
                completed_ids.add(rec.recording_id)
        finally:
            adapter.stop_runner()

        logger.info("Rwandan inference finished: %d total window predictions", len(all_predictions))
        return all_predictions

    def cmd_compare(self) -> List[ComparisonRecord]:
        """Aligns Rwandan and BirdNET predictions and evaluates comparisons."""
        if self.dry_run:
            logger.info("[Dry Run] Skipping comparison stage.")
            return []
        logger.info("Starting prediction alignment and comparison stage...")
        records = self._load_run_inventory()
        rec_meta = {r.recording_id: r for r in records}

        # Load predictions
        b_csv = os.path.join(self.birdnet_dir, "birdnet_predictions.csv")
        r_csv = os.path.join(self.rwandan_dir, "rwandan_model_predictions.csv")

        if not os.path.exists(b_csv) or not os.path.exists(r_csv):
            raise FileNotFoundError("Missing prediction CSVs. Run 'run-birdnet' and 'run-rwandan' first.")

        bn_cfg = self.config.get("birdnet", {})
        bn_adapter = BirdNetAdapter(
            min_conf=bn_cfg.get("min_conf", 0.05),
            overlap=bn_cfg.get("overlap", 0.0),
            threads=bn_cfg.get("threads", 4),
            batch_size=bn_cfg.get("batch_size", 1),
            sensitivity=bn_cfg.get("sensitivity", 1.0),
            model_version=bn_cfg.get("version", "2.4"),
            window_duration_sec=bn_cfg.get("window_duration_sec", 3.0),
        )
        from annotation_pipeline.src.birdnet.birdnet_adapter import NON_EVENT_LABELS

        b_by_rec: Dict[str, List[BirdNetPrediction]] = {}
        with open(b_csv, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sci = r["scientific_name"]
                com = r["common_name"]
                if sci and sci != "none":
                    mapped_cls, is_tgt = bn_adapter.map_species(sci, com)
                    sci_l = sci.lower()
                    if sci_l in NON_EVENT_LABELS:
                        det_status = "no_detection"
                    elif not mapped_cls:
                        det_status = "unrecognized_label"
                    else:
                        det_status = "detected"
                else:
                    mapped_cls = r.get("mapped_target_class", "")
                    is_tgt = str(r.get("is_target_species", "false")).lower() == "true"
                    det_status = r.get("detection_status", "no_detection")

                p = BirdNetPrediction(
                    recording_id=r["recording_id"],
                    file_path=r["file_path"],
                    start_sec=float(r["start_sec"]),
                    end_sec=float(r["end_sec"]),
                    scientific_name=sci,
                    common_name=com,
                    confidence=float(r["confidence"]),
                    mapped_target_class=mapped_cls,
                    is_target_species=is_tgt,
                    detection_status=det_status,
                    model_version=r["model_version"],
                    inference_config=r["inference_config"],
                )
                b_by_rec.setdefault(p.recording_id, []).append(p)

        r_by_rec: Dict[str, List[RwandanPrediction]] = {}
        with open(r_csv, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pad_samples = int(r["padding_samples"])
                p = RwandanPrediction(
                    recording_id=r["recording_id"],
                    file_path=r["file_path"],
                    start_sec=float(r["start_sec"]),
                    end_sec=float(r["end_sec"]),
                    window_index=int(r["window_index"]),
                    is_padded=r["is_padded"].lower() == "true",
                    padding_samples=pad_samples,
                    bulbul_score=float(r["bulbul_score"]),
                    chubbs_cis_score=float(r["chubbs_cis_score"]),
                    comwaxbill_score=float(r["comwaxbill_score"]),
                    other_score=float(r["other_score"]),
                    red_billed_quelea_score=float(r["red_billed_quelea_score"]),
                    village_weaver_score=float(r["village_weaver_score"]),
                    wbrchat_score=float(r["wbrchat_score"]),
                    yellow_fronted_canary_score=float(r["yellow_fronted_canary_score"]),
                    winning_index=int(r["winning_index"]),
                    winning_class=r["winning_class"],
                    winning_score=float(r["winning_score"]),
                    mapped_target_class=r["mapped_target_class"],
                    model_version=r["model_version"],
                    model_exposure=r["model_exposure"],
                    dsp_time_ms=float(r["dsp_time_ms"]),
                    classification_time_ms=float(r["classification_time_ms"]),
                    status=r["status"],
                    real_samples=int(r.get("real_samples", 48000 - pad_samples)),
                    actual_duration_sec=float(r.get("actual_duration_sec", r["end_sec"])),
                    valid_audio_fraction=float(r.get("valid_audio_fraction", (48000 - pad_samples) / 48000.0)),
                    window_real_duration_sec=float(r.get("window_real_duration_sec", float(r.get("real_samples", 48000 - pad_samples)) / 32000.0)),
                )
                r_by_rec.setdefault(p.recording_id, []).append(p)

        aligner = TimeAligner(
            min_overlap_sec=self.config["time_alignment"]["min_overlap_sec"],
            iou_threshold=self.config["time_alignment"]["iou_threshold"],
        )
        comparator = ModelComparator(
            birdnet_confidence_threshold=self.config["birdnet"]["default_confidence_threshold"],
            rwandan_confidence_threshold=self.config["rwandan_model"]["confidence_threshold"],
        )

        all_comparisons: List[ComparisonRecord] = []

        for rec_id, rec in rec_meta.items():
            r_preds = r_by_rec.get(rec_id, [])
            b_preds = b_by_rec.get(rec_id, [])

            aligned_pairs = aligner.align_recording_predictions(
                recording_id=rec_id,
                file_path=rec.file_path,
                rwandan_predictions=r_preds,
                birdnet_predictions=b_preds,
            )

            for pair in aligned_pairs:
                comp = comparator.compare_pair(
                    pair=pair,
                    source=rec.source,
                    source_label=rec.source_label,
                )
                all_comparisons.append(comp)

        out_csv = os.path.join(self.comp_dir, "model_comparison.csv")
        comparator.export_comparisons_csv(all_comparisons, out_csv)
        logger.info("Comparison complete: %d aligned comparisons generated at %s", len(all_comparisons), out_csv)
        return all_comparisons

    def cmd_annotate(self) -> List[AnnotationRecord]:
        """Applies decision rules and produces automated_annotations.csv."""
        if self.dry_run:
            logger.info("[Dry Run] Skipping annotation stage.")
            return []
        logger.info("Starting rule-based annotation engine...")
        c_csv = os.path.join(self.comp_dir, "model_comparison.csv")
        if not os.path.exists(c_csv):
            raise FileNotFoundError("Missing model_comparison.csv. Run 'compare' first.")

        comparisons: List[ComparisonRecord] = []
        with open(c_csv, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                comparisons.append(
                    ComparisonRecord(
                        comparison_id=r["comparison_id"],
                        recording_id=r["recording_id"],
                        file_path=r["file_path"],
                        overlap_start_sec=float(r["overlap_start_sec"]),
                        overlap_end_sec=float(r["overlap_end_sec"]),
                        temporal_overlap_sec=float(r["temporal_overlap_sec"]),
                        temporal_iou=float(r["temporal_iou"]),
                        shorter_window_coverage=float(r.get("shorter_window_coverage", 1.0)),
                        birdnet_scientific_name=r["birdnet_scientific_name"],
                        birdnet_common_name=r["birdnet_common_name"],
                        birdnet_confidence=float(r["birdnet_confidence"]),
                        birdnet_mapped_class=r["birdnet_mapped_class"],
                        birdnet_detection_status=r["birdnet_detection_status"],
                        birdnet_candidates_json=r.get("birdnet_candidates_json", "[]"),
                        rwandan_winning_class=r["rwandan_winning_class"],
                        rwandan_winning_score=float(r["rwandan_winning_score"]),
                        rwandan_mapped_class=r["rwandan_mapped_class"],
                        rwandan_score_bulbul=float(r["rwandan_score_bulbul"]),
                        rwandan_score_chubbs_cis=float(r["rwandan_score_chubbs_cis"]),
                        rwandan_score_comwaxbill=float(r["rwandan_score_comwaxbill"]),
                        rwandan_score_other=float(r["rwandan_score_other"]),
                        rwandan_score_red_billed_quelea=float(r["rwandan_score_red_billed_quelea"]),
                        rwandan_score_village_weaver=float(r["rwandan_score_village_weaver"]),
                        rwandan_score_wbrchat=float(r["rwandan_score_wbrchat"]),
                        rwandan_score_yellow_fronted_canary=float(r["rwandan_score_yellow_fronted_canary"]),
                        rwandan_all_scores_json=r["rwandan_all_scores_json"],
                        comparison_status=r["comparison_status"],
                        agreement=r["agreement"].lower() == "true",
                        model_exposure=r["model_exposure"],
                        source=r["source"],
                        source_label=r["source_label"],
                        acoustic_scene_type=r.get("acoustic_scene_type", "quiet_background"),
                        environmental_conditions=r.get("environmental_conditions", ""),
                        has_bird_evidence=r.get("has_bird_evidence", "false").lower() == "true",
                        has_environmental_evidence=r.get("has_environmental_evidence", "false").lower() == "true",
                    )
                )

        engine = RuleEngine(config=self.config.get("annotation_rules"))
        self.rule_engine = engine
        annotations = [engine.annotate(c) for c in comparisons]

        out_csv = os.path.join(self.final_dir, "automated_annotations.csv")
        engine.export_annotations_csv(annotations, out_csv)
        logger.info("Annotation engine complete: %d final annotations at %s", len(annotations), out_csv)
        return annotations

    def cmd_validate(self) -> None:
        """Validates all outputs in run directory."""
        if self.dry_run:
            logger.info("[Dry Run] Skipping validation stage.")
            return
        logger.info("Validating run artifacts...")
        validator = PipelineValidator(self.run_dir)
        report = validator.validate_all()
        out_json = os.path.join(self.final_dir, "validation_report.json")
        validator.export_report_json(report, out_json)

        if report.is_valid:
            logger.info("VALIDATION PASSED: All %d checks passed cleanly.", report.total_checks)
        else:
            logger.error("VALIDATION FAILED: %d of %d checks failed.", report.failed_checks, report.total_checks)
            logger.error("Validation details: %s", json.dumps(report.details, indent=2))

    def cmd_evaluate(self) -> Dict:
        """Executes quantitative evaluation and generates evaluation_report.json."""
        if self.dry_run:
            logger.info("[Dry Run] Skipping evaluation stage.")
            return {}
        logger.info("Running evaluation stage...")
        evaluator = PipelineEvaluator(
            self.run_dir,
            config_path=self.config_path,
            rule_engine=getattr(self, "rule_engine", None),
        )
        report = evaluator.run_evaluation()
        logger.info("Evaluation complete. Report generated at %s", os.path.join(self.final_dir, "evaluation_report.json"))
        return report

    def cmd_report(self) -> None:
        """Generates markdown report and JSON summary."""
        if self.dry_run:
            logger.info("[Dry Run] Skipping report generation.")
            return
        logger.info("Generating reports...")
        generator = ReportGenerator(self.run_dir)
        summary = generator.generate_all_reports()
        logger.info("Reports successfully generated in %s", os.path.join(self.run_dir, "final"))

    def cmd_pseudo_label(self) -> PseudoLabelingResult:
        """Runs Phase 3 source-aware automatic pseudo-labeling on saved production outputs."""
        logger.info("=== STAGE: SOURCE-AWARE PSEUDO-LABELING ===")
        labeler = PseudoLabeler(
            config_path=self.config_path if hasattr(self, "config_path") else None,
            taxonomy_path=self.taxonomy_path if hasattr(self, "taxonomy_path") else None,
        )
        result = labeler.run_on_run_dir(self.run_dir)
        c = result.summary["counts"]
        logger.info(
            "Pseudo-labeling complete: analyzed=%d, silver=%d, candidate=%d, unlabeled=%d, protected_held_out=%d, training_total=%d, excluded=%d",
            c["eligible_unassigned_analyzed"],
            c["silver_training_eligible"],
            c["candidate_non_held_out"],
            c["unlabeled_non_held_out"],
            c["protected_held_out_total"],
            c["training_annotations_total"],
            c["excluded_insufficient_or_failed"],
        )
        return result

    def cmd_audit_training(self) -> Dict:
        """Runs Phase 4 training dataset audit and grouped split design on pseudo-labeling outputs."""
        logger.info("=== STAGE: TRAINING DATASET AUDIT & SPLIT DESIGN ===")
        pl_dir = os.path.join(self.final_dir, "pseudo_labeling")
        auditor = TrainingDatasetAuditor(seed=42)
        audit = auditor.audit_and_split(pl_dir)
        ic = audit["integrity_checks"]
        logger.info(
            "Audit complete: intervals=%d, recordings=%d, held_out_overlap=%d, split_leakage=%s",
            ic["total_training_intervals"],
            ic["unique_training_recordings"],
            ic["held_out_recording_overlap_count"],
            ic["split_recording_leakage"],
        )
        return audit

    def run_pilot(self, count_per_group: int = 2, include_extra_recording_ids: Optional[List[str]] = None) -> Dict:
        """Runs complete pilot pipeline on a diverse subset (14-22 recordings) with process-tree benchmarking."""
        logger.info("=== STARTING PILOT RUN (PHASE 2.6) ===")
        import platform
        import psutil

        b_csv = os.path.join(self.birdnet_dir, "birdnet_predictions.csv")
        r_csv = os.path.join(self.rwandan_dir, "rwandan_model_predictions.csv")
        was_cached = os.path.exists(b_csv) and os.path.exists(r_csv) and os.path.getsize(b_csv) > 100 and os.path.getsize(r_csv) > 100
        bench_type = "cached_resume" if was_cached else "fresh_inference"

        monitor = ProcessTreeMonitor()
        monitor.start()

        t0 = time.time()

        self.cmd_inspect_model()

        t_inv0 = time.time()
        self.cmd_build_inventory(pilot_mode=True, count_per_group=count_per_group, include_extra_recording_ids=include_extra_recording_ids)
        t_inv = round(time.time() - t_inv0, 3)

        t_bn0 = time.time()
        self.cmd_run_birdnet()
        t_bn = round(time.time() - t_bn0, 3)

        t_rw0 = time.time()
        self.cmd_run_rwandan()
        t_rw = round(time.time() - t_rw0, 3)

        t_cmp0 = time.time()
        self.cmd_compare()
        t_cmp = round(time.time() - t_cmp0, 3)

        t_ann0 = time.time()
        self.cmd_annotate()
        t_ann = round(time.time() - t_ann0, 3)

        t_val0 = time.time()
        self.cmd_validate()
        t_val = round(time.time() - t_val0, 3)

        t_eval0 = time.time()
        self.cmd_evaluate()
        t_eval = round(time.time() - t_eval0, 3)

        t_rep0 = time.time()
        self.cmd_report()
        t_rep = round(time.time() - t_rep0, 3)

        elapsed_sec = round(time.time() - t0, 2)
        monitor.stop()

        pt_metrics = monitor.get_summary(elapsed_sec)

        stage_times = {
            "inventory_stage_seconds": t_inv,
            "birdnet_stage_seconds": t_bn,
            "rwandan_stage_seconds": t_rw,
            "comparison_stage_seconds": t_cmp,
            "annotation_stage_seconds": t_ann,
            "validation_stage_seconds": t_val,
            "evaluation_stage_seconds": t_eval,
            "reporting_stage_seconds": t_rep,
        }

        inv_path = os.path.join(self.run_dir, "inventory", "inventory.csv")
        num_recordings = 0
        total_audio_sec = 0.0
        if os.path.exists(inv_path):
            with open(inv_path, "r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    num_recordings += 1
                    total_audio_sec += float(row.get("effective_duration_sec", 0.0))

        audio_hours = round(total_audio_sec / 3600.0, 4)
        total_windows = 0
        if os.path.exists(r_csv):
            with open(r_csv, "r", encoding="utf-8-sig") as f:
                total_windows = sum(1 for _ in csv.DictReader(f))

        win_per_sec = round(total_windows / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
        rec_per_hour = round((num_recordings / elapsed_sec) * 3600, 2) if elapsed_sec > 0 else 0.0
        rtf = round(elapsed_sec / total_audio_sec, 4) if total_audio_sec > 0 else 0.0

        benchmark = {
            "run_dir": self.run_dir,
            "benchmark_type": bench_type,
            "recordings_processed": num_recordings,
            "total_audio_seconds": round(total_audio_sec, 2),
            "total_audio_hours": audio_hours,
            "total_windows_processed": total_windows,
            "total_runtime_seconds": elapsed_sec,
            "windows_per_second": win_per_sec,
            "real_time_factor_rtf": rtf,
            "recordings_per_hour": rec_per_hour,
            "peak_ram_mb": pt_metrics["combined_peak_ram_mb"],
            "parent_peak_ram_mb": pt_metrics["parent_peak_ram_mb"],
            "child_peak_ram_mb": pt_metrics["child_peak_ram_mb"],
            "combined_peak_ram_mb": pt_metrics["combined_peak_ram_mb"],
            "cpu_user_seconds": pt_metrics["parent_cpu_user_seconds"],
            "cpu_system_seconds": pt_metrics["parent_cpu_system_seconds"],
            "cpu_utilization_pct": pt_metrics["parent_cpu_utilization_pct"],
            "process_tree_metrics": pt_metrics,
            "stage_execution_times_seconds": stage_times,
            "throughput_distinction_notice": (
                "Cached throughput is NEVER reported as actual inference throughput. "
                f"This benchmark represents {bench_type.upper()}. "
                + ("(Measurements reflect live BirdNET & Rwandan model inference on raw audio files)."
                   if bench_type == "fresh_inference"
                   else "(Measurements reflect CSV skip/validation/alignment overhead, NOT inference compute).")
            ),
            "hardware": {
                "cpu": platform.processor(),
                "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(logical=True),
                "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
                "os": f"{platform.system()} {platform.release()} (version {platform.version()})",
                "python_version": platform.python_version(),
            },
            "methodology": {
                "fresh_inference": "Measures true end-to-end wall-clock time executing BirdNET (CPU, batch_size=1) and Rwandan C++ runner on unanalyzed audio files from an empty directory.",
                "cached_resume": "Measures validation, CSV skip-checking, alignment, and reporting execution when model predictions already exist, demonstrating idempotency.",
                "real_time_factor_definition": "RTF = processing_time_seconds / total_audio_seconds. An RTF < 1.0 indicates faster-than-real-time throughput."
            }
        }

        bench_path = os.path.join(self.final_dir, "performance_benchmark.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump(benchmark, f, indent=2)

        specific_bench_path = os.path.join(self.final_dir, f"{bench_type}_benchmark.json")
        with open(specific_bench_path, "w", encoding="utf-8") as f:
            json.dump(benchmark, f, indent=2)

        self.cmd_report()

        logger.info("=== PILOT BENCHMARK SUMMARY (%s) ===", bench_type.upper())
        logger.info("Audio Duration: %ss (~%s hours)", round(total_audio_sec, 2), audio_hours)
        logger.info("Total Windows: %d", total_windows)
        logger.info("Total Runtime: %s seconds", elapsed_sec)
        logger.info("Throughput: %s windows/sec (%s rec/hr)", win_per_sec, rec_per_hour)
        logger.info("Real-Time Factor (RTF): %s", rtf)
        logger.info("Parent Peak RAM: %s MB | Combined Peak RAM: %s MB", pt_metrics["parent_peak_ram_mb"], pt_metrics["combined_peak_ram_mb"])
        logger.info("Parent CPU Util: %s%%", pt_metrics["parent_cpu_utilization_pct"])
        logger.info("Stage Times: BirdNET=%ss, Rwandan=%ss, Aligner=%ss, Engine=%ss", t_bn, t_rw, t_cmp, t_ann)
        logger.info("Benchmark written to: %s", bench_path)
        logger.info("=== PILOT RUN COMPLETED SUCCESSFULLY ===")
        return benchmark


def main():
    parser = argparse.ArgumentParser(
        description="Dual-Model Audio Annotation Pipeline CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("command", choices=[
        "inspect-model",
        "build-inventory",
        "run-birdnet",
        "run-rwandan",
        "compare",
        "annotate",
        "validate",
        "evaluate",
        "report",
        "pseudo-label",
        "audit-training",
        "pilot",
        "all",
    ], help="Pipeline command to execute")

    parser.add_argument("--run-dir", default="annotation_pipeline/runs/run_001", help="Target run directory")
    parser.add_argument("--config", default=None, help="Path to pipeline_config.json")
    parser.add_argument("--taxonomy", default=None, help="Path to taxonomy_config.json")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of recordings to process")
    parser.add_argument("--source", default=None, help="Filter by source (rwandan_edge_impulse, xeno_canto, etc.)")
    parser.add_argument("--count-per-group", type=int, default=2, help="Number of recordings per stratified group for pilot mode (default 2)")
    parser.add_argument("--dry-run", action="store_true", help="Perform setup without running inference")
    parser.add_argument("--resume", action="store_true", help="Resume previous incomplete run")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    orchestrator = PipelineOrchestrator(
        run_dir=args.run_dir,
        config_path=args.config,
        taxonomy_path=args.taxonomy,
        dry_run=args.dry_run,
        resume=args.resume,
    )

    if args.command == "inspect-model":
        orchestrator.cmd_inspect_model()
    elif args.command == "build-inventory":
        orchestrator.cmd_build_inventory(limit=args.limit, source_filter=args.source)
    elif args.command == "run-birdnet":
        orchestrator.cmd_run_birdnet()
    elif args.command == "run-rwandan":
        orchestrator.cmd_run_rwandan()
    elif args.command == "compare":
        orchestrator.cmd_compare()
    elif args.command == "annotate":
        orchestrator.cmd_annotate()
    elif args.command == "validate":
        orchestrator.cmd_validate()
    elif args.command == "evaluate":
        orchestrator.cmd_evaluate()
    elif args.command == "report":
        orchestrator.cmd_report()
    elif args.command == "pseudo-label":
        orchestrator.cmd_pseudo_label()
    elif args.command == "audit-training":
        orchestrator.cmd_audit_training()
    elif args.command == "pilot":
        orchestrator.run_pilot(count_per_group=args.count_per_group, include_extra_recording_ids=["rec_a6d569ba1cb8"])
    elif args.command == "all":
        orchestrator.cmd_inspect_model()
        orchestrator.cmd_build_inventory(limit=args.limit, source_filter=args.source)
        orchestrator.cmd_run_birdnet()
        orchestrator.cmd_run_rwandan()
        orchestrator.cmd_compare()
        orchestrator.cmd_annotate()
        orchestrator.cmd_validate()
        orchestrator.cmd_evaluate()
        orchestrator.cmd_report()


if __name__ == "__main__":
    main()
