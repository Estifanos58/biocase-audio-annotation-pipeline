# Phase 4.5: Read-Only Dataset Recovery Audit Report

- **Generated At (UTC)**: `2026-12-07T14:01:05.867868+00:00`
- **Pipeline Run Audited**: `annotation_pipeline/runs/run_full_production_002_repaired`
- **Protected Held-Out Preserved**: `490` intervals across `245` recordings (`0` training recording/comparison leakage)
- **Rwandan `Other` Policy**: `8851` `Other` windows kept excluded from `environment_sounds`

## 1. Corrected Recovery Classification Summary (5-Way Separation)

| Category | Scope / Counts | Safe for Training? | Notes |
| :--- | :--- | :---: | :--- |
| **1. Independently source-labeled, quality-approved** | **397** Rwandan training recs (**794** usable 1.5s windows; includes 426 in-sample Phase 2 subset intervals) | **Yes** | Independent clip-level `RedBilledQuelea` label + `quality_status=ok` (no double-counting). |
| **2. Source-labeled requiring quality review** | **566** Rwandan training recs (**1,132** usable 1.5s windows; includes 816 in-sample Phase 2 subset intervals) + **1,410** external recording-level recs | **No** | Rwandan clips flagged for clipping/full-scale (`review`); external recs require interval-level gating. |
| **3. Model-agreement candidates** | **12,961** external dual-agreement intervals (Xeno-canto & non_target_bird) | **No** | BirdNET + Rwandan agreement only; requires independent source-label or defensible validation. |
| **4. Unverified samples** | **74** BioDCASE dual-agreement intervals; **200** BioDCASE recs; **126** Rwandan-only intervals; **20,660** Phase 3 candidates; **1,949** unlabeled; **107** env windows | **No** | BioDCASE clips remain unverified; single-model / below-threshold / unlabeled intervals excluded. |
| **5. Protected or duplicate samples** | **245** held-out recs (**490** protected intervals); **29** overlap-quarantined recs (**49** intervals); **4** duplicate recs (**28** intervals) | **No** | Strictly protected or quarantined to prevent evaluation leakage. |

## 2. Rwandan Training Recordings Quality Audit (`963` Non-Overlapping Clips)

- **Excluded from this pool**: `245` held-out testing recordings and `29` overlap-quarantined training recordings.
- **Label vs. Quality Eligibility**: `963` label-eligible -> `397` audio-quality-eligible (`ok`) and `566` requiring quality review (`review`).
- **Usable 1.5s Windows**: `1,926` total (`794` quality-approved, `1,132` quality-review).
- **Actual Duration Range**: `3.000031`s – `3.000094`s (effective `3.0s` for all `963` recordings).

### By Quality Status
- `ok`: **397**
- `review`: **566**

### By Clipping / Full-Scale Severity
- `none`: **397**
- `significant_full_scale_samples`: **250**
- `some_full_scale_samples`: **316**

### By Effective Duration
- `3.0s`: **963**

### Quality-Approved 1.5s Window Reconciliation vs. Phase 4 (`794` Windows)
- **Already in Phase 4 (`interval_split_manifest.csv`)**: **25** windows (`test`: 4, `train`: 19, `val`: 2).
- **Genuinely New Recoverable Windows**: **769** windows = **19** sibling windows (`required_split=test`: 2, `required_split=train`: 15, `required_split=val`: 2) + **750** previously unrepresented recording windows (`required_split=unassigned_requires_grouped_split`).
- **Phase 2 Subset Accounting (No Double-Counting)**: `426` within the Phase 2 426-interval subset + `343` outside it (**0** double-counted).
- **Interval-Level Prediction Support (Separate from Clip Source Label)**: `birdnet_only_red_billed_quelea`: 191, `both_models_red_billed_quelea`: 497, `neither_model_red_billed_quelea`: 43, `rwandan_only_red_billed_quelea`: 63.

## 3. Phase 2 Excluded Intervals Breakdown (`14,826` Intervals)

- **In-Sample Triple-Support Verification**: `1,242` intervals across `679` unique recordings (all within the `963` non-overlapping Rwandan training recordings; `0` source-label conflicts; `426` quality-approved, `816` quality-review; **not double-counted**).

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
- `candidate_external_dual_agreement_requires_validation`: **12,961**
- `excluded_single_model_rwandan_only`: **126**
- `in_sample_source_labeled_quality_approved_subset`: **426**
- `in_sample_source_labeled_requires_quality_review_subset`: **816**
- `must_exclude_duplicate_copy`: **28**
- `must_exclude_protected_held_out`: **346**
- `quarantine_held_out_overlap_review`: **49**
- `unverified_external_dual_agreement_candidate`: **74**

### Red-billed Quelea Excluded Intervals (`1,853` Total)
- `external|RULE_AGREEMENT_TARGET|candidate_external_dual_agreement_requires_validation`: **127**
- `external|RULE_AGREEMENT_TARGET|unverified_external_dual_agreement_candidate`: **6**
- `held_out_test|RULE_AGREEMENT_TARGET|must_exclude_protected_held_out`: **295**
- `held_out_test|RULE_SINGLE_MODEL_BIRDNET_STRONG|must_exclude_protected_held_out`: **4**
- `held_out_test|RULE_SINGLE_MODEL_RWANDAN_STRONG|must_exclude_protected_held_out`: **31**
- `in_sample|RULE_AGREEMENT_TARGET|in_sample_source_labeled_quality_approved_subset`: **426**
- `in_sample|RULE_AGREEMENT_TARGET|in_sample_source_labeled_requires_quality_review_subset`: **816**
- `in_sample|RULE_AGREEMENT_TARGET|quarantine_held_out_overlap_review`: **43**
- `in_sample|RULE_SINGLE_MODEL_RWANDAN_STRONG|excluded_single_model_rwandan_only`: **100**
- `in_sample|RULE_SINGLE_MODEL_RWANDAN_STRONG|quarantine_held_out_overlap_review`: **5**

## 4. Source-Labeled Audio Inventory (`2,851` Corpus Recordings)

- `biodcase2026|unverified_aviary_level_only`: **200**
- `non_target_bird|must_exclude_duplicate_copy`: **4**
- `non_target_bird|recording_level_source_label_interval_gating_required`: **865**
- `rwandan_edge_impulse|must_exclude_protected_held_out`: **245**
- `rwandan_edge_impulse|quarantine_held_out_overlap_review`: **29**
- `rwandan_edge_impulse|source_labeled_quality_approved`: **397**
- `rwandan_edge_impulse|source_labeled_requires_quality_review`: **566**
- `xeno_canto|recording_level_source_label_interval_gating_required`: **545**

## 5. Environment Candidate Audit (`107` BirdNET Windows / `67` Recordings)

- `environmental_noise_detected == True` in Phase 2: **78** 1.5s intervals (only 1 assigned in pure environment >= 0.40).
- `assigned_pure_environment_above_0_40`: **1**
- `below_0_15_environmental_flag_threshold`: **68**
- `mixed_bird_and_environment_bird_precedence`: **32**
- `pure_environment_below_0_40_threshold`: **6**

## 6. Phase 3 Candidates (`20,660`) & Unlabeled (`1,949`)

- Candidates with `birdnet_confidence >= 0.40`: **2,908**; `>= 0.70` (conflicting or non-silver): **113**.
- Candidate rule `external_birdnet_below_threshold_candidate`: **20,113**
- Candidate rule `external_birdnet_candidate_conflict`: **20**
- Candidate rule `in_sample_unconfirmed_candidate`: **255**
- Candidate rule `rwandan_source_birdnet_candidate_conflict`: **4**
- Candidate rule `rwandan_source_model_disagreement_candidate`: **268**
- Unlabeled rule `external_no_birdnet_evidence`: **1,948**
- Unlabeled rule `in_sample_no_evidence`: **1**

## 7. Output Artifacts
- `excluded_interval_recovery_audit.csv`
- `source_labeled_audio_inventory.csv`
- `rwandan_training_window_manifest.csv`
- `environment_candidate_audit.csv`
- `dataset_recovery_summary.json`
- `dataset_recovery_report.md`
