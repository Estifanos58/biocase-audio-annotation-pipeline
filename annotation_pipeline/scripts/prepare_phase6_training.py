"""CLI entrypoint for Phase 6A: Training Data Readiness and Baseline Dataset Preparation."""

from __future__ import annotations

import argparse
import json
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from annotation_pipeline.src.preparation.training_readiness import (
    Phase6Config,
    TrainingReadinessPreparer,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6A Training Data Readiness Audit and Preparation")
    parser.add_argument("--project-root", default=_PROJECT_ROOT, help="Repository root directory")
    parser.add_argument(
        "--phase5-run-dir",
        default="annotation_pipeline/runs/run_phase5_dataset_preparation_002",
        help="Phase 5 Run 002 directory",
    )
    parser.add_argument(
        "--phase4-run-dir",
        default="annotation_pipeline/runs/run_full_production_002_repaired",
        help="Phase 4/4.5 production run directory",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/phase6_training_preparation",
        help="Output directory for Phase 6A deliverables",
    )
    parser.add_argument(
        "--skip-checksum-verify",
        action="store_true",
        help="Skip on-disk WAV header and SHA-256 verification",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = Phase6Config(
        project_root=args.project_root,
        phase5_run_dir=args.phase5_run_dir,
        phase4_run_dir=args.phase4_run_dir,
        output_dir=args.output_dir,
        verify_audio_files_and_checksums=not args.skip_checksum_verify,
    )
    contract = TrainingReadinessPreparer(cfg).run()
    print(json.dumps(contract, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
