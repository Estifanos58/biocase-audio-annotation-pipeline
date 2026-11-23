#!/usr/bin/env python3
"""Benchmark BirdNET thread counts independently from batch size.

Measures:
1. Runtime (s)
2. Peak parent RSS (MB), Peak child RSS (MB), Combined instantaneous peak RSS (MB)
3. Parent CPU user, system, and utilization (%)
4. Process tree process counts
5. Prediction concordance (verifying 100% exact numerical match across all configurations)
"""

import csv
import json
import os
import sys
import time

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
from annotation_pipeline.src.inventory.manifest_loader import ManifestLoader
from annotation_pipeline.scripts.run_pipeline import ProcessTreeMonitor

def run_benchmark():
    loader = ManifestLoader(project_root=project_root)
    all_records = {r.recording_id: r for r in loader.load()}

    # Exact 7 benchmark recordings
    bench_ids = [
        "rec_81ac5a27149f",
        "rec_0e214a531d4e",
        "rec_b9c96948f707",
        "rec_f594ca047341",
        "rec_706fcdaf06ef",
        "rec_90c35a4d5700",
        "rec_8d8e22e60f6b",
    ]
    records = [all_records[rid] for rid in bench_ids]
    total_audio_sec = sum(r.effective_duration_sec for r in records)
    print(f"Benchmark Set: {len(records)} recordings, {total_audio_sec:.2f} audio seconds")

    configs = [
        ("batch1_threads1", 1, 1),
        ("batch1_threads2", 1, 2),
        ("batch1_threads4", 1, 4),
        ("batch2_threads1", 2, 1),
        ("batch2_threads2", 2, 2),
    ]

    results = {
        "benchmark_metadata": {
            "num_recordings": len(records),
            "total_audio_seconds": round(total_audio_sec, 4),
            "recording_ids": bench_ids,
        },
        "configurations": {},
        "concordance": {},
    }

    adapter = BirdNetAdapter(min_conf=0.05)
    baseline_preds = None

    for name, b_size, th in configs:
        print(f"\n--- Running Configuration: {name} (batch_size={b_size}, threads={th}) ---")
        monitor = ProcessTreeMonitor(sample_interval_sec=0.1)
        monitor.start()
        t0 = time.time()

        preds = adapter.process_recordings_directory(records, batch_size=b_size, threads=th)

        elapsed = time.time() - t0
        monitor.stop()
        metrics = monitor.get_summary(elapsed)

        print(f"  Wall-clock Runtime: {elapsed:.2f} s")
        print(f"  Combined Peak RAM: {metrics['combined_peak_ram_mb']} MB (Parent: {metrics['parent_peak_ram_mb']} MB, Child: {metrics['child_peak_ram_mb']} MB)")
        print(f"  Parent CPU: user={metrics['parent_cpu_user_seconds']}s, sys={metrics['parent_cpu_system_seconds']}s, util={metrics['parent_cpu_utilization_pct']}%")
        print(f"  Predictions generated: {len(preds)}")

        cfg_res = {
            "batch_size": b_size,
            "threads": th,
            "runtime_sec": round(elapsed, 2),
            "combined_peak_ram_mb": metrics["combined_peak_ram_mb"],
            "parent_peak_ram_mb": metrics["parent_peak_ram_mb"],
            "child_peak_ram_mb": metrics["child_peak_ram_mb"],
            "parent_cpu_user_seconds": metrics["parent_cpu_user_seconds"],
            "parent_cpu_system_seconds": metrics["parent_cpu_system_seconds"],
            "parent_cpu_utilization_pct": metrics["parent_cpu_utilization_pct"],
            "total_child_processes": metrics["total_child_processes_monitored"],
            "num_predictions": len(preds),
        }
        results["configurations"][name] = cfg_res

        if baseline_preds is None:
            baseline_preds = preds
        else:
            # Numerical concordance check against baseline (batch1_threads1)
            matches = 0
            mismatches = []
            for i, (p_base, p_curr) in enumerate(zip(baseline_preds, preds)):
                exact = (
                    p_base.recording_id == p_curr.recording_id
                    and abs(p_base.start_sec - p_curr.start_sec) < 0.001
                    and abs(p_base.end_sec - p_curr.end_sec) < 0.001
                    and p_base.scientific_name == p_curr.scientific_name
                    and abs(p_base.confidence - p_curr.confidence) < 0.001
                )
                if exact:
                    matches += 1
                else:
                    mismatches.append({
                        "index": i,
                        "base": (p_base.recording_id, p_base.start_sec, p_base.scientific_name, p_base.confidence),
                        "curr": (p_curr.recording_id, p_curr.start_sec, p_curr.scientific_name, p_curr.confidence),
                    })

            concordance_pct = (matches / len(baseline_preds) * 100) if baseline_preds else 0.0
            results["concordance"][f"{name}_vs_baseline"] = {
                "total_intervals": len(baseline_preds),
                "matched_intervals": matches,
                "concordance_pct": round(concordance_pct, 2),
                "mismatch_count": len(mismatches),
            }
            print(f"  Concordance vs baseline: {matches}/{len(baseline_preds)} ({concordance_pct:.1f}%)")

    out_json = os.path.join(project_root, "reports", "birdnet_thread_benchmark.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark exported to {out_json}")

if __name__ == "__main__":
    run_benchmark()
