# Phase 5 Audio Dataset Preparation Report

- **Generated (UTC):** 2026-12-09T08:52:41.666936+00:00
- **Output Directory:** `C:\Users\estif\Desktop\Biocase_Dataset\annotation_pipeline\runs\run_phase5_dataset_preparation_002`
- **Source Phase 4 Run:** `C:\Users\estif\Desktop\Biocase_Dataset\annotation_pipeline\runs\run_full_production_002_repaired`

> **Important:** Labels remain machine-generated or source-provided labels, not human-verified ground truth. No model training, inference, or threshold tuning was performed.

## Canonical Audio Preprocessing
- **Sample Rate:** 32000 Hz
- **Channels:** 1 (mono downmix by channel averaging)
- **Format / Encoding:** WAV (PCM_16)
- **Resampling:** `scipy_resample_poly`
- **Duration Handling:** Exact manifest interval boundaries preserved (no silent cropping, padding, merging, or mixing; tolerance 0.005s).

## Primary Phase 4 Bird Dataset
- **Total Extracted Samples:** 7842 across 924 unique recordings
- **Extraction Failures:** 0

### Class Counts
- `common_bulbul`: 2452
- `non_target_bird`: 4085
- `red_billed_quelea`: 454
- `village_weaver`: 851

### Split Distribution
- `test`: 905 ({'common_bulbul': 319, 'non_target_bird': 438, 'red_billed_quelea': 55, 'village_weaver': 93})
- `train`: 5694 ({'common_bulbul': 1708, 'non_target_bird': 3024, 'red_billed_quelea': 343, 'village_weaver': 619})
- `val`: 1243 ({'common_bulbul': 425, 'non_target_bird': 623, 'red_billed_quelea': 56, 'village_weaver': 139})

## Environment Sounds (Held Separate)
- **Total Samples:** 1 (rec_5bbec43dbece_c001)

## Rwandan Supplementary Clip-Level Weak-Label Dataset
- **Total 3-Second Parent Clips:** 397
- **Verification Status:** `clip_level_source_label_only_unverified_at_interval`
- **All Parent Clips by Split:** {'test': 60, 'train': 279, 'val': 58}
- **New Unrepresented Recordings (375, seed=42):** {'test': 57, 'train': 262, 'val': 56}
- **Derived 1.5s Traceability Windows:** 794 (sibling windows: 19 -> {'test': 2, 'train': 15, 'val': 2})

## Enforced Exclusions
- **Total Exclusion Records:** 39163
- `duplicate_recording`: 4
- `external_dual_agreement_candidate_biodcase`: 74
- `external_dual_agreement_candidate_xeno_or_nontarget`: 12961
- `held_out_overlap_quarantined_recording`: 29
- `phase2_in_sample_source_labeled_quality_approved_subset`: 426
- `phase2_in_sample_source_labeled_requires_quality_review_subset`: 816
- `phase2_must_exclude_duplicate_copy`: 28
- `phase2_must_exclude_protected_held_out`: 346
- `phase2_quarantine_held_out_overlap_review`: 49
- `phase3_candidate`: 20803
- `phase3_unlabeled`: 1950
- `protected_held_out_interval`: 490
- `protected_held_out_recording`: 245
- `rwandan_quality_review_recording`: 566
- `single_model_only_rwandan_candidate`: 126
- `unverified_biodcase_recording`: 200
- `phase4_interval_excluded_by_phase4_5_policy`: 50
