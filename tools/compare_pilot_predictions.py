#!/usr/bin/env python3
"""Compare BirdNET predictions between Phase 2.3 baseline and Phase 2.5 optimized pilot."""

import csv
import json
import os
import sys

def compare_pilots(p2_3_csv: str, p2_5_csv: str, out_json: str = "reports/pilot_birdnet_concordance_phase2_5.json"):
    with open(p2_3_csv, "r", encoding="utf-8-sig") as f:
        r2_3 = list(csv.DictReader(f))

    with open(p2_5_csv, "r", encoding="utf-8-sig") as f:
        r2_5 = list(csv.DictReader(f))

    print(f"Phase 2.3 Predictions: {len(r2_3)}")
    print(f"Phase 2.5 Predictions: {len(r2_5)}")

    rec_ids_2_3 = sorted(set(r["recording_id"] for r in r2_3))
    rec_ids_2_5 = sorted(set(r["recording_id"] for r in r2_5))

    id_match = rec_ids_2_3 == rec_ids_2_5
    print(f"Recording IDs match (21 recordings): {id_match}")

    # Index by (recording_id, start_sec, end_sec, scientific_name)
    key_fn = lambda r: (r["recording_id"], round(float(r["start_sec"]), 3), round(float(r["end_sec"]), 3), r["scientific_name"])

    map_2_3 = {key_fn(r): r for r in r2_3}
    map_2_5 = {key_fn(r): r for r in r2_5}

    common_keys = set(map_2_3.keys()) & set(map_2_5.keys())
    only_2_3 = set(map_2_3.keys()) - set(map_2_5.keys())
    only_2_5 = set(map_2_5.keys()) - set(map_2_3.keys())

    max_conf_diff = 0.0
    conf_diffs = []
    exact_matches = 0

    for k in common_keys:
        c1 = float(map_2_3[k]["confidence"])
        c2 = float(map_2_5[k]["confidence"])
        diff = abs(c1 - c2)
        conf_diffs.append(diff)
        if diff > max_conf_diff:
            max_conf_diff = diff
        if diff < 1e-4:
            exact_matches += 1

    concordance_pct = (len(common_keys) / max(len(r2_3), len(r2_5)) * 100) if r2_3 else 0.0
    exact_conf_pct = (exact_matches / len(common_keys) * 100) if common_keys else 0.0

    print(f"Common Prediction Intervals: {len(common_keys)} / {len(r2_3)}")
    print(f"Concordance Percentage: {concordance_pct:.2f}%")
    print(f"Exact Confidence Matches: {exact_matches} / {len(common_keys)} ({exact_conf_pct:.2f}%)")
    print(f"Max Confidence Delta: {max_conf_diff:.6f}")
    if only_2_3:
        print(f"Keys only in 2.3 ({len(only_2_3)}): {list(only_2_3)[:3]}")
    if only_2_5:
        print(f"Keys only in 2.5 ({len(only_2_5)}): {list(only_2_5)[:3]}")

    results = {
        "p2_3_total_predictions": len(r2_3),
        "p2_5_total_predictions": len(r2_5),
        "recording_ids_concordance": id_match,
        "recording_count": len(rec_ids_2_5),
        "common_prediction_intervals": len(common_keys),
        "concordance_pct": round(concordance_pct, 2),
        "exact_confidence_matches": exact_matches,
        "exact_confidence_pct": round(exact_conf_pct, 2),
        "max_confidence_delta": round(max_conf_diff, 6),
        "mean_confidence_delta": round(sum(conf_diffs) / len(conf_diffs), 6) if conf_diffs else 0.0,
        "intervals_only_in_p2_3": len(only_2_3),
        "intervals_only_in_p2_5": len(only_2_5),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == "__main__":
    p2_3 = "annotation_pipeline/runs/run_pilot_phase2_3/birdnet/birdnet_predictions.csv"
    p2_5 = "annotation_pipeline/runs/run_pilot_phase2_5/birdnet/birdnet_predictions.csv"
    compare_pilots(p2_3, p2_5)
