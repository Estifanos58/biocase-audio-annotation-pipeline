# Phase 4.5: Read-Only Dataset Recovery Audit Report

- **Generated At (UTC)**: `2026-12-07T11:41:39.785760+00:00`
- **Pipeline Run Audited**: `annotation_pipeline/runs/run_full_production_002_repaired`
- **Protected Held-Out Preserved**: `490` intervals across `245` recordings
- **Rwandan `Other` Policy**: `8851` `Other` windows kept excluded from `environment_sounds`

## 1. Executive Summary: Recoverable vs. Must-Exclude Samples

| Pool Audited | Total | Potentially Recoverable (Safe) | Must Remain Excluded / Quarantined |
| :--- | ---: | ---: | ---: |
| **Phase 2 Assigned Excluded from Phase 4** | 14,826 | **14,277** | **549** |
| **Rwandan Source-Labeled Training Clips (3.0s)** | 992 recs | **963** recs (1,926 windows) | **29** overlap-flagged recs (+245 held-out test recs) |
| **BirdNET Environment Windows (67 Recs)** | 107 windows | **0** (without threshold/multi-label change) | **107** (1 already in Phase 4) |
| **Phase 3 Candidate Intervals** | 20,660 | **0** (without lowering thresholds) | **20,660** |
| **Phase 3 Unlabeled Intervals** | 1,949 | **0** (no model evidence) | **1,949** |

## 2. Phase 2 Excluded Intervals Breakdown (`14,826` Intervals)

### By Class
- `common_bulbul`: **381**
- `non_target_bird`: **11,925**
- `red_billed_quelea`: **1,853**
- `village_weaver`: **667**

### By Exclusion Reason
- `excluded_external_rwandan_dependent`: **13,063**
- `excluded_held_out_test`: **346**
- `excluded_in_sample_rwandan_dependent`: **1,417**

### By Recovery Tier
- `excluded_single_model_rwandan_only`: **126**
- `must_exclude_duplicate_copy`: **28**
- `must_exclude_protected_held_out`: **346**
- `quarantine_held_out_overlap_review`: **49**
- `recoverable_external_dual_agreement`: **13,035**
- `recoverable_in_sample_triple_support`: **1,242**

### Red-billed Quelea Excluded Intervals (`1,853` Total)
- `external|RULE_AGREEMENT_TARGET|recoverable_external_dual_agreement`: **133**
- `held_out_test|RULE_AGREEMENT_TARGET|must_exclude_protected_held_out`: **295**
- `held_out_test|RULE_SINGLE_MODEL_BIRDNET_STRONG|must_exclude_protected_held_out`: **4**
- `held_out_test|RULE_SINGLE_MODEL_RWANDAN_STRONG|must_exclude_protected_held_out`: **31**
- `in_sample|RULE_AGREEMENT_TARGET|quarantine_held_out_overlap_review`: **43**
- `in_sample|RULE_AGREEMENT_TARGET|recoverable_in_sample_triple_support`: **1,242**
- `in_sample|RULE_SINGLE_MODEL_RWANDAN_STRONG|excluded_single_model_rwandan_only`: **100**
- `in_sample|RULE_SINGLE_MODEL_RWANDAN_STRONG|quarantine_held_out_overlap_review`: **5**

## 3. Source-Labeled Audio Inventory (`2,851` Corpus Recordings)

- `biodcase2026|unverified_aviary_level_only`: **200**
- `non_target_bird|must_exclude_duplicate_copy`: **4**
- `non_target_bird|recording_level_source_label_interval_gating_required`: **865**
- `rwandan_edge_impulse|must_exclude_protected_held_out`: **245**
- `rwandan_edge_impulse|quarantine_held_out_overlap_review`: **29**
- `rwandan_edge_impulse|recoverable_rwandan_source_labeled_clip`: **963**
- `xeno_canto|recording_level_source_label_interval_gating_required`: **545**

## 4. Environment Candidate Audit (`107` BirdNET Windows / `67` Recordings)

- `environmental_noise_detected == True` in Phase 2: **78** 1.5s intervals (only 1 assigned in pure environment >= 0.40).
- `assigned_pure_environment_above_0_40`: **1**
- `below_0_15_environmental_flag_threshold`: **68**
- `mixed_bird_and_environment_bird_precedence`: **32**
- `pure_environment_below_0_40_threshold`: **6**

## 5. Phase 3 Candidates (`20,660`) & Unlabeled (`1,949`)

- Candidates with `birdnet_confidence >= 0.40`: **2,908**; `>= 0.70` (conflicting or non-silver): **113**.
- Candidate rule `external_birdnet_below_threshold_candidate`: **20,113**
- Candidate rule `external_birdnet_candidate_conflict`: **20**
- Candidate rule `in_sample_unconfirmed_candidate`: **255**
- Candidate rule `rwandan_source_birdnet_candidate_conflict`: **4**
- Candidate rule `rwandan_source_model_disagreement_candidate`: **268**
- Unlabeled rule `external_no_birdnet_evidence`: **1,948**
- Unlabeled rule `in_sample_no_evidence`: **1**

## 6. Output Artifacts
- `excluded_interval_recovery_audit.csv`
- `source_labeled_audio_inventory.csv`
- `environment_candidate_audit.csv`
- `dataset_recovery_summary.json`
- `dataset_recovery_report.md`
