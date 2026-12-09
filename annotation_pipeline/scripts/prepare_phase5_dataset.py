"""CLI entrypoint for Phase 5: Audio Dataset Preparation and Export."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

# Ensure project root is on sys.path when invoked as a script
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from annotation_pipeline.src.preparation.dataset_preparer import (
    AudioPreprocessingConfig,
    DatasetPreparer,
    Phase5PreparationConfig,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5 Audio Dataset Preparation and Export")
    parser.add_argument("--project-root", default=_PROJECT_ROOT, help="Repository root directory")
    parser.add_argument(
        "--phase4-run-dir",
        default="annotation_pipeline/runs/run_full_production_002_repaired",
        help="Audited Phase 4/4.5 production run directory",
    )
    parser.add_argument(
        "--master-manifest",
        default="reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv",
        help="Authoritative master dataset manifest CSV",
    )
    parser.add_argument(
        "--rwandan-window-manifest",
        default="rwandan_training_window_manifest.csv",
        help="Rwandan quality-approved training window manifest CSV",
    )
    parser.add_argument(
        "--source-inventory",
        default="source_labeled_audio_inventory.csv",
        help="Source-labeled audio inventory CSV",
    )
    parser.add_argument(
        "--excluded-recovery-audit",
        default="excluded_interval_recovery_audit.csv",
        help="Excluded interval recovery audit CSV",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Non-overwriting Phase 5 output directory (defaults to next run_phase5_dataset_preparation_NNN)",
    )
    parser.add_argument("--sample-rate", type=int, default=32000, help="Target canonical sample rate (Hz)")
    parser.add_argument("--subtype", default="PCM_16", help="WAV PCM subtype (default: PCM_16)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for Rwandan grouped splits")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = Phase5PreparationConfig(
        project_root=args.project_root,
        phase4_run_dir=args.phase4_run_dir,
        master_manifest_path=args.master_manifest,
        rwandan_window_manifest_path=args.rwandan_window_manifest,
        source_inventory_path=args.source_inventory,
        excluded_recovery_audit_path=args.excluded_recovery_audit,
        output_dir=args.output_dir,
        rwandan_split_seed=args.seed,
        audio=AudioPreprocessingConfig(
            target_sample_rate_hz=args.sample_rate,
            subtype=args.subtype,
        ),
    )
    summary = DatasetPreparer(cfg).prepare()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
