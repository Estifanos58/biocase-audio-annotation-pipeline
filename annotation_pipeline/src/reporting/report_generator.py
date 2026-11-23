"""Comprehensive Pipeline Reporting and Metrics Generator.

Generates structured summaries, cross-tabulations, agreement matrices,
and human-readable Markdown reports for thesis documentation.
"""

import csv
import json
import logging
import os
from collections import Counter
from typing import Dict, List, Optional

from ..evaluation.evaluator import PipelineEvaluator

logger = logging.getLogger(__name__)


class ReportGenerator:
    def __init__(self, run_dir: str):
        self.run_dir = os.path.abspath(run_dir)

    def generate_all_reports(self) -> Dict:
        """Parses run outputs and generates Markdown and JSON reports."""
        inv_file = os.path.join(self.run_dir, "inventory", "inventory.csv")
        b_file = os.path.join(self.run_dir, "birdnet", "birdnet_predictions.csv")
        r_file = os.path.join(self.run_dir, "rwandan", "rwandan_model_predictions.csv")
        c_file = os.path.join(self.run_dir, "comparison", "model_comparison.csv")
        a_file = os.path.join(self.run_dir, "final", "automated_annotations.csv")

        inv_rows = self._read_csv_rows(inv_file)
        b_rows = self._read_csv_rows(b_file)
        r_rows = self._read_csv_rows(r_file)
        c_rows = self._read_csv_rows(c_file)
        a_rows = self._read_csv_rows(a_file)

        # Inventory statistics
        inv_summary = {
            "total_recordings": len(inv_rows),
            "sources": dict(Counter(r.get("source", "") for r in inv_rows)),
            "exposures": dict(Counter(r.get("model_exposure", "") for r in inv_rows)),
            "formats": dict(Counter(r.get("audio_format", "") for r in inv_rows)),
        }

        # Rwandan model statistics
        r_summary = {
            "total_windows": len(r_rows),
            "winning_classes": dict(Counter(r.get("winning_class", "") for r in r_rows)),
            "mapped_classes": dict(Counter(r.get("mapped_target_class", "") or "unassigned" for r in r_rows)),
            "avg_dsp_time_ms": round(
                sum(float(r.get("dsp_time_ms", 0.0)) for r in r_rows) / max(1, len(r_rows)), 2
            ),
            "avg_classification_time_ms": round(
                sum(float(r.get("classification_time_ms", 0.0)) for r in r_rows) / max(1, len(r_rows)), 2
            ),
        }

        # BirdNET statistics
        b_summary = {
            "total_predictions": len(b_rows),
            "detection_statuses": dict(Counter(r.get("detection_status", "") for r in b_rows)),
            "mapped_classes": dict(Counter(r.get("mapped_target_class", "") or "no_detection" for r in b_rows)),
            "top_species": dict(Counter(r.get("common_name", "") for r in b_rows).most_common(8)),
        }

        # Comparison statistics
        comp_summary = {
            "total_comparisons": len(c_rows),
            "statuses": dict(Counter(r.get("comparison_status", "") for r in c_rows)),
            "agreement_count": sum(1 for r in c_rows if r.get("agreement", "").lower() == "true"),
            "agreement_rate": round(
                sum(1 for r in c_rows if r.get("agreement", "").lower() == "true") / max(1, len(c_rows)), 4
            ),
            "by_exposure": dict(Counter(f"{r.get('model_exposure', '')}:{r.get('comparison_status', '')}" for r in c_rows)),
        }

        # Final annotation statistics
        ann_summary = {
            "total_annotations": len(a_rows),
            "assigned_classes": dict(Counter(r.get("assigned_target_class", "") or "unassigned" for r in a_rows)),
            "rules_applied": dict(Counter(r.get("rule_applied", "") for r in a_rows)),
            "unassigned_reasons": dict(
                Counter(r.get("unassigned_reason", "") for r in a_rows if not r.get("assigned_target_class", "")).most_common(5)
            ),
        }

        # Run quantitative evaluation (coverage, abstention, exposure stratification)
        evaluator = PipelineEvaluator(self.run_dir)
        eval_summary = evaluator.run_evaluation()

        full_summary = {
            "run_dir": self.run_dir,
            "inventory": inv_summary,
            "rwandan_model": r_summary,
            "birdnet": b_summary,
            "comparison": comp_summary,
            "annotations": ann_summary,
            "evaluation": eval_summary,
        }

        # Export JSON summary
        json_path = os.path.join(self.run_dir, "final", "pipeline_run_summary.json")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_summary, f, indent=2)

        # Export Markdown report
        md_path = os.path.join(self.run_dir, "final", "pipeline_run_report.md")
        self._write_markdown_report(full_summary, md_path)

        return full_summary

    def _read_csv_rows(self, path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def _write_markdown_report(self, summary: Dict, output_path: str) -> None:
        inv = summary["inventory"]
        r = summary["rwandan_model"]
        b = summary["birdnet"]
        c = summary["comparison"]
        a = summary["annotations"]
        ev = summary.get("evaluation", {})
        overall_ev = ev.get("overall_metrics", {})
        strat_ev = ev.get("stratified_by_exposure", {})

        md = f"""# Dual-Model Audio Annotation Pipeline Report

**Run Directory**: `{summary['run_dir']}`

## 1. Inventory Summary

- **Total Recordings Processed**: {inv['total_recordings']}
- **Sources Breakdown**:
{self._dict_to_md_list(inv['sources'])}
- **Model Exposure Categories**:
{self._dict_to_md_list(inv['exposures'])}
- **Audio Formats**:
{self._dict_to_md_list(inv['formats'])}

## 2. Model Performance

### Rwandan Model (Edge Impulse Float32 Standalone)
- **Total Windows (1.5s)**: {r['total_windows']}
- **Average DSP Time**: {r['avg_dsp_time_ms']} ms
- **Average Classification Time**: {r['avg_classification_time_ms']} ms
- **Native Winning Classes**:
{self._dict_to_md_list(r['winning_classes'])}
- **Mapped Taxonomy Classes**:
{self._dict_to_md_list(r['mapped_classes'])}

### BirdNET-Analyzer (CPU, v2.4.0)
- **Total Detections/Segments**: {b['total_predictions']}
- **Detection Status**:
{self._dict_to_md_list(b['detection_statuses'])}
- **Top Detected Species**:
{self._dict_to_md_list(b['top_species'])}
- **Mapped Taxonomy Classes**:
{self._dict_to_md_list(b['mapped_classes'])}

## 3. Dual-Model Comparison & Temporal Alignment

- **Total Aligned Intervals**: {c['total_comparisons']}
- **Strict Agreement Count**: {c['agreement_count']} ({c['agreement_rate'] * 100:.1f}%)
- **Comparison Status Breakdown**:
{self._dict_to_md_list(c['statuses'])}

## 4. Rule-Based Automated Annotations

- **Total Final Annotation Intervals**: {a['total_annotations']}
- **Assigned Target Classes (5-Class Taxonomy)**:
{self._dict_to_md_list(a['assigned_classes'])}
- **Decision Rules Triggered**:
{self._dict_to_md_list(a['rules_applied'])}
- **Top Reasons for Unassigned Intervals**:
{self._dict_to_md_list(a['unassigned_reasons'])}

## 5. Quantitative Evaluation & Metrics

- **Overall Coverage**: {overall_ev.get('coverage', 0.0) * 100:.2f}% ({overall_ev.get('assigned_intervals', 0)} / {overall_ev.get('valid_processed_intervals', overall_ev.get('total_intervals', 0))} valid processed intervals)
- **Overall Abstention Rate**: {overall_ev.get('abstention_rate', 0.0) * 100:.2f}% ({overall_ev.get('unassigned_intervals', 0)} / {overall_ev.get('valid_processed_intervals', overall_ev.get('total_intervals', 0))} intervals unassigned)
- **Total Aligned Intervals**: {overall_ev.get('total_intervals', 0)} (Valid Processed: {overall_ev.get('valid_processed_intervals', 0)}, Excluded Insufficient Audio: {overall_ev.get('excluded_insufficient_audio', 0)}, Failures: {overall_ev.get('inference_failures', 0)})
- **Ground Truth Status**: `{ev.get('ground_truth_status', 'unknown')}`
- **Notice**: *{ev.get('concordance_evaluation', {}).get('evaluation_notice', '')}*

### Stratified Metrics by Model Exposure
- **In-Sample (Training)**:
  - Intervals: {strat_ev.get('in_sample', {}).get('total_intervals', 0)}
  - Coverage: {strat_ev.get('in_sample', {}).get('coverage', 0.0) * 100:.1f}% | Abstention: {strat_ev.get('in_sample', {}).get('abstention_rate', 0.0) * 100:.1f}%
- **Held-Out Test (Protected Official Test Set)**:
  - Intervals: {strat_ev.get('held_out_test', {}).get('total_intervals', 0)}
  - Coverage: {strat_ev.get('held_out_test', {}).get('coverage', 0.0) * 100:.1f}% | Abstention: {strat_ev.get('held_out_test', {}).get('abstention_rate', 0.0) * 100:.1f}%
- **External (Xeno-canto, BioDCASE, Non-Target Bird)**:
  - Intervals: {strat_ev.get('external', {}).get('total_intervals', 0)}
  - Coverage: {strat_ev.get('external', {}).get('coverage', 0.0) * 100:.1f}% | Abstention: {strat_ev.get('external', {}).get('abstention_rate', 0.0) * 100:.1f}%

## 6. Protected Dataset Compliance
- The official Rwandan testing set (`held_out_test`) remains strictly protected.
- In-sample vs out-of-sample exposure tags are preserved in every record.
- Unassigned records retain explicit scientific reasoning and raw model score vectors.
{self._format_benchmark_section()}
"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(md)
        logger.info("Generated markdown report at %s", output_path)

    def _format_benchmark_section(self) -> str:
        bench_path = os.path.join(self.run_dir, "final", "performance_benchmark.json")
        if not os.path.exists(bench_path):
            return ""
        try:
            with open(bench_path, "r", encoding="utf-8") as bf:
                b = json.load(bf)
            stage_times = b.get("stage_execution_times_seconds", {})
            stage_str = ""
            if stage_times:
                stage_str = "\n### Stage-Level Execution Times\n" + "\n".join(
                    f"- **{k.replace('_', ' ').title()}**: {v}s" for k, v in stage_times.items()
                )

            comb_ram = b.get("combined_peak_ram_mb") or b.get("peak_ram_mb", 0.0)
            parent_ram = b.get("parent_peak_ram_mb", comb_ram)
            child_ram = b.get("child_peak_ram_mb", 0.0)

            return f"""
## 7. Performance Benchmark ({b.get('benchmark_type', 'N/A').upper()})
- **Execution Type**: {b.get('benchmark_type', 'N/A')}
- **Total Audio Processed**: {b.get('total_audio_seconds', 0.0)} seconds (~{b.get('total_audio_hours', 0.0)} hours)
- **Windows Processed**: {b.get('total_windows_processed', 0)} windows across {b.get('recordings_processed', 0)} recordings
- **Total Wall-Clock Time**: {b.get('total_runtime_seconds', 0.0)}s
- **Throughput**: {b.get('windows_per_second', 0.0)} windows/sec ({b.get('recordings_per_hour', 0.0)} rec/hr)
- **Real-Time Factor (RTF)**: {b.get('real_time_factor_rtf', 0.0)}
- **Peak RAM (Process Tree Combined)**: {comb_ram} MB (Parent orchestrator: {parent_ram} MB, Child processes: {child_ram} MB)
- **CPU Utilization**: {b.get('cpu_utilization_pct', 0.0)}%
- **Notice**: {b.get('throughput_distinction_notice', '')}
{stage_str}
"""
        except Exception:
            return ""

    @staticmethod
    def _dict_to_md_list(d: Dict) -> str:
        if not d:
            return "  - *(none)*\n"
        lines = []
        for k, v in d.items():
            lines.append(f"  - **{k}**: {v}")
        return "\n".join(lines)
