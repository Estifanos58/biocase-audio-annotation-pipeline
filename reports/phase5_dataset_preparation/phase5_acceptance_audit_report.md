# Phase 5 Acceptance Audit & Reconciliation Report

**Audit Mode:** Read-Only (no dataset, Phase 2–4.5 outputs, or Phase 5 artifacts modified; no extraction rerun; no model training).  
**Audited Run:** `annotation_pipeline/runs/run_phase5_dataset_preparation_002`  
**Source Phase 4/4.5 Run:** `annotation_pipeline/runs/run_full_production_002_repaired`  
**Branch / Code Commit:** `feat/phase5-audio-dataset-preparation` (`55dda54527cf79ff1c01d6bb4a22bc7eec4d130c`)  
**ID-Level Ledger:** [phase5_reconciliation_ledger.csv](phase5_reconciliation_ledger.csv) (7,892 rows)

> **Verdict: ACCEPTED (with zero unexplained counts, zero split leakage, and 0/8,240 file/checksum failures).**  
> All labels remain machine-generated or source-provided labels, not human-verified ground truth.

---

## 1. Reconciliation of 7,892 Phase 4 Bird Intervals

| Metric | Count | Verification |
|---|---:|---|
| Phase 4 input bird intervals (`interval_split_manifest.csv`) | 7,892 | Exact match (`469` Quelea, `851` Weaver, `2,452` Bulbul, `4,120` non-target) |
| Exported primary samples (`primary_sample_manifest.csv`) | 7,842 | 7,842 unique `sample_id`s across 924 recordings |
| Excluded Phase 4 intervals (`phase4_interval_excluded_by_phase4_5_policy`) | 50 | 50 unique `sample_id`s across 23 recordings |
| Overlap between exported & excluded | 0 | Disjoint sets |
| Unaccounted input intervals (`input - (exported \| excluded)`) | 0 | 100% coverage |
| Unexpected output intervals (`(exported \| excluded) - input`) | 0 | Zero extra rows |

### Exported Primary Split × Class Breakdown (7,842 samples)
| Class | `train` | `val` | `test` | Total |
|---|---:|---:|---:|---:|
| `common_bulbul` | 1,708 | 425 | 319 | 2,452 |
| `non_target_bird` | 3,024 | 623 | 438 | 4,085 |
| `red_billed_quelea` | 343 | 56 | 55 | 454 |
| `village_weaver` | 619 | 139 | 93 | 851 |
| **Total** | **5,694** | **1,243** | **905** | **7,842** |

---

## 2. Split Preservation & Phase 4.5 Disqualification of the 50 Removed Intervals

- **Split Preservation:** `0` mismatches between `primary_sample_manifest.csv` and `interval_split_manifest.csv` (`0` mismatches vs. `recording_split_manifest.csv`).
- **Disqualification Breakdown (50 intervals across 23 recordings):**

| Phase 4.5 Disqualification (`recovery_assessment`) | Class | Source | Recordings | Intervals |
|---|---|---|---:|---:|
| `must_exclude_duplicate_copy` | `non_target_bird` | `non_target_bird` | 4 | 30 |
| `source_labeled_requires_quality_review` | `red_billed_quelea` | `rwandan_edge_impulse` | 11 | 11 |
| `quarantine_held_out_overlap_review` | `red_billed_quelea` | `rwandan_edge_impulse` | 3 | 3 |
| `unverified_aviary_level_only` | `non_target_bird` | `biodcase2026` | 4 | 5 |
| `unverified_aviary_level_only` | `red_billed_quelea` | `biodcase2026` | 1 | 1 |
| **Total** | — | — | **23** | **50** |

### Duplicate-Copy Discrepancy Resolution (30 in Phase 5 vs. 28 in Phase 4.5 Recovery Audit)
The `30` intervals excluded by Phase 5 and the `28` `must_exclude_duplicate_copy` intervals in `excluded_interval_recovery_audit.csv` are **two completely disjoint interval sets (0 overlap)** from the same **4 exact PCM-SHA256 duplicate recordings** in `reports/duplicate_scan/decoded_audio_duplicates.csv`:

| Recording ID | Duplicate File (`source_b`) | Canonical Original (`source_a`) | Duplicate Group (`canonical_pcm_sha256`) | Phase 4.5 `excluded_interval_recovery_audit.csv` (`RULE_AGREEMENT_NONTARGET`) | Phase 4 `interval_split_manifest.csv` (BirdNET-supported, excluded in Phase 5) |
|---|---|---|---|---:|---:|
| `rec_0a745c2fb273` | `XC470024.mp3` | `XC465144.mp3` | `CANONICAL_PCM_SHA256_0001` | 18 | 12 (7 `RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER` + 5 `RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG`) |
| `rec_56e2c698d751` | `XC366410.mp3` | `XC365039.mp3` | `CANONICAL_PCM_SHA256_0002` | 6 | 7 (1 `RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER` + 6 `RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG`) |
| `rec_f7e2b63dee3d` | `XC742042.mp3` | `XC741669.mp3` | `CANONICAL_PCM_SHA256_0005` | 1 | 1 (1 `RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG`) |
| `rec_18e2cbde9dd3` | `XC613384.mp3` | `XC613380.mp3` | `CANONICAL_PCM_SHA256_0006` | 3 | 10 (5 `RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER` + 5 `RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG`) |
| **Total** | — | — | **4 recordings** | **28** | **30** |

- **Why they differ:** Phase 4.5's `excluded_interval_recovery_audit.csv` only audited intervals that Phase 2 had *excluded* (`RULE_AGREEMENT_NONTARGET`, 28 intervals). The other 30 intervals on those same 4 duplicate recordings used BirdNET-supported non-target rules (`RULE_BIRDNET_NONTARGET_OVER_MIXED_OTHER` / `RULE_SINGLE_MODEL_BIRDNET_NONTARGET_STRONG`), so they had already passed into Phase 4 `interval_split_manifest.csv` before Phase 4.5 flagged the 4 parent recordings as `must_exclude_duplicate_copy`. Phase 5's recording-level exclusion enforcement caught and removed all 30.

---

## 3. Rwandan Supplementary Dataset & 22 Overlapping Recordings

- **Parent Clips Exported:** `397` (`train`: 279, `val`: 58, `test`: 60), explicitly tagged `clip_level_source_label_only_unverified_at_interval`. All `397` clips are exported using `RecordingRecord.effective_duration_sec` (`3.0` s) as the authoritative source boundary, yielding **exact `96,000` samples at `32,000` Hz** for all 397 clips (`{96000: 397}`).
- **Derived 1.5s Traceability Windows:** `794` (`25` already in Phase 4 + `19` sibling windows + `750` new unrepresented windows).
- **22 Overlapping Recordings:** All `22` recordings present in both `primary_sample_manifest.csv` and `rwandan_weak_label_sample_manifest.csv` have **0 split mismatches** and are explicitly flagged with `in_phase4=True` (19 also have `has_phase4_sibling_windows=True`; 3 have both windows already in Phase 4 with `has_phase4_sibling_windows=False`).

| Recording ID | Split (Primary = Rwandan) | `in_phase4` | `has_phase4_sibling_windows` |
|---|---|---|---|
| `rec_0901437ac32f` | `train` | `True` | `True` |
| `rec_0aacc3e7e75e` | `val` | `True` | `True` |
| `rec_11a8ee4ee000` | `train` | `True` | `False` |
| `rec_2ea6f802de58` | `train` | `True` | `True` |
| `rec_3375dbf3b77b` | `train` | `True` | `True` |
| `rec_41546341bd22` | `test` | `True` | `True` |
| `rec_659a94739f4c` | `train` | `True` | `True` |
| `rec_6eff9861d682` | `train` | `True` | `True` |
| `rec_71e0ade3a2e1` | `train` | `True` | `True` |
| `rec_78aeeefa4e20` | `test` | `True` | `True` |
| `rec_88aa7f1a9408` | `train` | `True` | `True` |
| `rec_8be5cfd48cb0` | `train` | `True` | `True` |
| `rec_b31d509b90e6` | `train` | `True` | `True` |
| `rec_c1e58ff75b7e` | `val` | `True` | `True` |
| `rec_df6f50b8ce17` | `train` | `True` | `True` |
| `rec_e44548a6ac54` | `test` | `True` | `False` |
| `rec_e8b200dc3ca4` | `train` | `True` | `False` |
| `rec_ecb4834b5950` | `train` | `True` | `True` |
| `rec_ecbba8b26070` | `train` | `True` | `True` |
| `rec_f65f54f7954f` | `train` | `True` | `True` |
| `rec_fd80363a5087` | `train` | `True` | `True` |
| `rec_fdc818406cf8` | `train` | `True` | `True` |

---

## 4. Derived 794 Rwandan Windows Split Distribution & Leakage Check

| Window Group | `train` | `val` | `test` | Total |
|---|---:|---:|---:|---:|
| `previously_existing_phase4` | 19 | 2 | 4 | 25 |
| `sibling_of_phase4` | 15 | 2 | 2 | 19 |
| `newly_assigned_unrepresented` (seed 42, 70/15/15) | 524 | 112 | 114 | 750 |
| **Total** | **558** | **116** | **120** | **794** |

- **Recording-Level Split Leakage:** `0` recordings span multiple splits in either `rwandan_weak_label_sample_manifest.csv` or `rwandan_derived_windows_traceability_manifest.csv`.

---

## 5. Exclusion Manifest Breakdown (`39,163` Rows)

- **Total Rows:** `39,163` (`1,044` recording-level + `38,119` interval-level)
- **Unique Recording IDs Overall:** `2,837`
- **Unique Sample IDs Overall:** `37,629`
- **Overlapping Categories:**
  - Recording-level: `0` recordings appear in multiple recording-level categories (`1,044` rows = `1,044` unique recordings).
  - Interval-level: `490` samples appear in exactly two categories (`38,119 - 37,629 = 490`):
    - `phase2_must_exclude_protected_held_out` + `protected_held_out_interval`: **346**
    - `phase3_candidate` + `protected_held_out_interval`: **143**
    - `phase3_unlabeled` + `protected_held_out_interval`: **1**

| Level | Category | Provenance Source | Rows | Unique Recs | Unique Samples |
|---|---|---|---:|---:|---:|
| `recording` | `protected_held_out_recording` | `source_labeled_audio_inventory.csv` | 245 | 245 | 0 |
| `recording` | `held_out_overlap_quarantined_recording` | `source_labeled_audio_inventory.csv` | 29 | 29 | 0 |
| `recording` | `duplicate_recording` | `source_labeled_audio_inventory.csv` | 4 | 4 | 0 |
| `recording` | `rwandan_quality_review_recording` | `source_labeled_audio_inventory.csv` | 566 | 566 | 0 |
| `recording` | `unverified_biodcase_recording` | `source_labeled_audio_inventory.csv` | 200 | 200 | 0 |
| `interval` | `protected_held_out_interval` | `protected_held_out.csv` | 490 | 245 | 490 |
| `interval` | `phase2_must_exclude_protected_held_out` | `excluded_interval_recovery_audit.csv` | 346 | 191 | 346 |
| `interval` | `phase2_quarantine_held_out_overlap_review` | `excluded_interval_recovery_audit.csv` | 49 | 26 | 49 |
| `interval` | `phase2_must_exclude_duplicate_copy` | `excluded_interval_recovery_audit.csv` | 28 | 4 | 28 |
| `interval` | `phase2_in_sample_source_labeled_quality_approved_subset` | `excluded_interval_recovery_audit.csv` | 426 | 244 | 426 |
| `interval` | `phase2_in_sample_source_labeled_requires_quality_review_subset` | `excluded_interval_recovery_audit.csv` | 816 | 435 | 816 |
| `interval` | `external_dual_agreement_candidate_xeno_or_nontarget` | `excluded_interval_recovery_audit.csv` | 12,961 | 1,068 | 12,961 |
| `interval` | `external_dual_agreement_candidate_biodcase` | `excluded_interval_recovery_audit.csv` | 74 | 43 | 74 |
| `interval` | `single_model_only_rwandan_candidate` | `excluded_interval_recovery_audit.csv` | 126 | 79 | 126 |
| `interval` | `phase3_candidate` | `pseudo_label_decisions.csv` | 20,803 | 1,853 | 20,803 |
| `interval` | `phase3_unlabeled` | `pseudo_label_decisions.csv` | 1,950 | 580 | 1,950 |
| `interval` | `phase4_interval_excluded_by_phase4_5_policy` | `interval_split_manifest.csv` | 50 | 23 | 50 |

---

## 6. Environment Sample & Exported Audio Integrity

- **Environment Sample (`rec_5bbec43dbece_c001`):**
  - File path: `audio/environment_sounds_held_separate/excluded_environment/environment_sounds/rec_5bbec43dbece_c001.wav` (exists on disk: `True`, 48,000 samples @ 32,000 Hz mono PCM_16, SHA-256 `00fa465eada27b3d617b9744cb1cf3618445ee910589d24ac6408a1f2c6c332f`).
  - Manifest: `manifests/environment_sample_manifest.csv`, `split=excluded_environment`, absent from `primary_sample_manifest.csv` (`False`).
- **Source Checksum Verification:** `1,300 / 1,300` unique source audio files verified against `master_dataset_manifest_full_quality.csv` SHA-256 values before extraction (`0` mismatches).
- **Full 8,240-File Disk & Metadata Verification:**
  - Checked all `7,842` primary + `1` environment + `397` Rwandan WAV files:
    - Missing files: `0`
    - WAV header mismatches (`sample_rate_hz`, `channels`, `sample_count`): `0`
    - SHA-256 checksum mismatches: `0`
    - Null metadata fields across all 28 columns: `0`

---

## 7. Implementation & Test Review

- **Exact Slicing & Resampling:** `slice_exact_interval` slices `[round(start_sec * src_sr) : round(end_sec * src_sr)]` at source rate without padding/cropping and resamples via `scipy.signal.resample_poly` clipped to `[-1.0, 1.0]`.
- **Safe Reruns:** `_resolve_output_dir` auto-increments `run_phase5_dataset_preparation_NNN` and fails closed with `FileExistsError` if a non-empty `--output-dir` is provided.
- **Test Suite:** `python -m unittest discover -s annotation_pipeline/tests -v` passed **146 / 146** tests (`OK`), including all 7 tests in `test_phase5_dataset_preparer.py` (covering the `96,000`-sample Rwandan effective-duration boundary and fail-closed source SHA-256 mismatch).
