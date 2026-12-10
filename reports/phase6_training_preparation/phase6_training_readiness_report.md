# Phase 6A Training Data Readiness Report

- **Generated (UTC):** 2026-12-10T07:30:08.890517+00:00
- **Source Phase 5 Run:** `C:\Users\estif\Desktop\Biocase_Dataset\annotation_pipeline\runs\run_phase5_dataset_preparation_002`
- **Verified On-Disk WAVs & SHA-256 Checksums:** 8240

> **Label Provenance Notice:** Evaluation metrics against Phase 6A splits measure agreement with machine-generated silver labels, NOT human-verified ground-truth accuracy.

## 1. Primary Sample Reconciliation
- **Phase 5 Primary Input:** 7842
- **Strict Baseline Candidate:** 5856 (`train`: 4172, `val`: 898, `test`: 786)
- **Excluded Primary Samples:** 1986

| Exclusion Reason | Count |
|---|---:|
| `quality_approved_partial_duration` | 90 |
| `quality_review_required` | 1848 |
| `quality_review_short_duration` | 23 |
| `rwandan_in_sample_excluded_from_external_baseline` | 25 |

## 2. Baseline Class & Split Distribution (Samples / Unique Recordings)

| Class | `train` (samples / recs) | `val` (samples / recs) | `test` (samples / recs) | Total Samples | Train Imbalance Ratio |
|---|---:|---:|---:|---:|---:|
| `common_bulbul` | 1314 / 124 | 353 / 20 | 272 / 25 | 1939 | 1.55x |
| `non_target_bird` | 2040 / 327 | 388 / 54 | 386 / 66 | 2814 | 1.0x |
| `red_billed_quelea` | 306 / 11 | 40 / 2 | 52 / 3 | 398 | 6.67x |
| `village_weaver` | 512 / 56 | 117 / 12 | 76 / 12 | 705 | 3.98x |

## 3. Quelea Validation/Test Support & Imbalance Strategy
- **Quelea Validation Support:** 40 samples across **2** unique recordings.
- **Quelea Test Support:** 52 samples across **3** unique recordings.
- **Recommended Strategy:** Apply inverse-frequency class weights (or effective-number weighting) in the training loss and/or class-balanced mini-batch sampling on the training split only. Never oversample, augment, or alter validation or test splits.

## 4. Supplementary & Protected Pools (Kept Separate)
- **Rwandan 3-Second Weak-Label Clips:** 397 (`train`: 279, `val`: 58, `test`: 60); verification: `clip_level_source_label_only_unverified_at_interval`; derived 1.5s traceability windows: 794 (not merged).
- **Environment Sounds Held Separate:** 1 sample (not included in 4-class training).
- **Protected Held-Out Isolation:** 245 recordings / 490 intervals (`0` leaked).
