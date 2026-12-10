"""CLI entrypoint for Phase 6B: Train and Evaluate 4-Class Audio Baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from annotation_pipeline.src.training.trainer import run_phase6b_pipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6B 4-Class Audio Baseline Training")
    parser.add_argument(
        "--config",
        default=os.path.join(_PROJECT_ROOT, "annotation_pipeline", "config", "training_config.json"),
        help="Path to training_config.json",
    )
    parser.add_argument("--project-root", default=_PROJECT_ROOT, help="Repository root directory")
    parser.add_argument("--run-dir", default=None, help="Optional existing run directory to reuse feature cache")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="Override the configured device (default: training_config.json)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary = run_phase6b_pipeline(
        config_path=args.config,
        project_root=args.project_root,
        run_dir=args.run_dir,
        device_override=args.device,
    )
    print(json.dumps({
        "run_dir": summary["run_dir"],
        "selected_experiment": summary["selected_experiment"],
        "selected_checkpoint_path": summary["resources"]["selected_checkpoint_path"],
        "test_macro_f1": summary["selected_test_evaluation"]["macro_f1"],
        "test_balanced_accuracy": summary["selected_test_evaluation"]["balanced_accuracy"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
