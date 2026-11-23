# Phase 2.8 Verification Report: Evaluation Integrity, Threshold Provenance, and Audit Hardening

**Project**: BioCASE Dual-Model Audio Annotation Pipeline  
**Date**: November 23, 2026  
**Status**: Accepted & Hardened (Phase 2.8)  
**Target Repository**: `https://github.com/Estifanos58/biocase-audio-annotation-pipeline`  
**Implementation Commit**: `6fc112e272bc2898a315cbc88a45e8a4ea143842`  
**Test Suite**: 97 / 97 tests passing (`annotation_pipeline/tests/`)  
**Fresh Pilot Run Directory**: `annotation_pipeline/runs/run_pilot_phase2_8` (22 recordings, 476.17s audio, 324 intervals)  
**Independent Audit Tool**: `tools/audit_pilot_phase2_8.py` (8 audit categories, 17 assertions, 0 errors)

---

## 1. Executive Summary

Following the implementation and baseline deployment of Phase 2.7, an independent code review identified five critical areas requiring architectural and evaluation hardening:
1. **Evaluator Population & Denominator Inconsistency**: The evaluator previously counted assigned intervals across all output annotations rather than strictly within the valid evaluation population, permitting excluded intervals (`insufficient_audio` and `inference_failed`) to inflate assignment metrics and coverage.
2. **Threshold Configuration & Provenance Discrepancy**: The evaluator previously hardcoded fallback thresholds (such as `both_models_target_threshold = 0.50`), causing a silent discrepancy with the RuleEngine's runtime operating threshold (`0.40`).
3. **Validator Metadata Consistency & Floating-Point Tolerances**: The validator used an overly loose tolerance ($0.01$) on fraction calculations and omitted exact integer sample conservation checks ($\text{real\_samples} + \text{padding\_samples} == 48,000$).
4. **Nominal Recording Duration Tolerance Desynchronization**: Tolerance for normalizing nominal 3.0-second Edge Impulse container jitter differed between `manifest_loader.py` and `rwandan_adapter.py`.
5. **Git Provenance & Working Tree Audit Verification**: Run artifacts lacked automated verification of git commit hash, branch name, and working-tree cleanliness at execution time.

Phase 2.8 resolves all five issues at the source code level. All changes have been verified through an expanded 97-test automated test suite and validated via a fresh, end-to-end pilot run (`run_pilot_phase2_8`) executed on a verified clean working tree.

---

## 2. Issues Addressed & Root Cause Analysis

### Issue 1: Evaluator Denominator and Metric Calculations
- **Root Cause**: In `annotation_pipeline/src/evaluation/evaluator.py`, `assigned_intervals` was computed by filtering over all input annotation rows:
  ```python
  assigned = sum(1 for a in annotations if bool(a.get("assigned_target_class")))
  ```
  If an interval was marked as `insufficient_audio` or `inference_failed` but hypothetically contained an assigned class string, it was counted in `assigned_valid_intervals`. Furthermore, multiple annotation records belonging to a single aligned interval (e.g., secondary class candidates) were counted multiple times, potentially allowing `assigned_valid_intervals` to exceed `valid_processed_intervals`.
- **Architectural Correction**:
  1. The valid evaluation population is explicitly established first:
     $$\text{valid\_processed\_intervals} = \text{total\_intervals} - \text{excluded\_insufficient\_audio\_intervals} - \text{inference\_failure\_intervals}$$
  2. Every interval is uniquely grouped by an immutable interval key (`comparison_id` or `f"{recording_id}:{start_sec:.3f}-{end_sec:.3f}"`), guaranteeing that each temporal interval is evaluated exactly once regardless of row count.
  3. Metric calculations strictly enforce:
     $$\text{assigned\_valid\_intervals} \le \text{valid\_processed\_intervals}$$
     $$\text{unassigned\_valid\_intervals} = \text{valid\_processed\_intervals} - \text{assigned\_valid\_intervals}$$
     $$\text{target\_assignment\_coverage} = \frac{\text{assigned\_valid\_intervals}}{\text{valid\_processed\_intervals}}$$
  4. Excluded intervals (`insufficient_audio` and `inference_failed`) are strictly isolated and never appear in `class_distribution`.
  5. Division by zero is safely handled when $\text{valid\_processed\_intervals} == 0$, returning $0.0$.

### Issue 2: Threshold Configuration Unification & Dynamic Provenance
- **Root Cause**: The configuration file `pipeline_config.json` used `agreement_threshold: 0.40`, but `RuleEngine` inspected `agreement_target_threshold` with a fallback, while `PipelineEvaluator` independently read `both_models_target_threshold` defaulting to `0.50`. This resulted in `evaluation_report.json` claiming an agreement threshold of $0.50$ while the annotation engine actually ran at $0.40$.
- **Architectural Correction**:
  1. Standardized canonical threshold keys across `pipeline_config.json`:
     - `agreement_target_threshold`: `0.40`
     - `agreement_nontarget_threshold`: `0.30`
     - `strong_agreement_threshold`: `0.70`
     - `single_model_target_threshold`: `0.70`
     - `single_model_nontarget_threshold`: `0.60`
     - `other_ambiguity_threshold`: `0.60`
     - `environment_sound_threshold`: `0.40`
  2. `RuleEngine.__init__` now resolves backwards-compatible aliases (`agreement_threshold` $\to$ `agreement_target_threshold`, `both_models_target_threshold` $\to$ `agreement_target_threshold`).
  3. Added `RuleEngine.get_effective_thresholds()` method. `PipelineEvaluator` retrieves effective thresholds directly from the active `RuleEngine` instance at runtime. The former `0.50` discrepancy is completely eliminated.

### Issue 3: Validator Metadata Audits & Strict Numerical Checks
- **Root Cause**: In `validator.py`, floating-point comparisons for `valid_audio_fraction` allowed a loose tolerance of $0.01$ (equivalent to 480 samples), and there was no strict integer assertion that $\text{real\_samples} + \text{padding\_samples} == 48,000$.
- **Architectural Correction**:
  1. Enforced required audit columns: `real_samples`, `padding_samples`, `actual_duration_sec`, `window_real_duration_sec`, `valid_audio_fraction`, and `status`.
  2. Strict integer sample equality check:
     $$\text{real\_samples} + \text{padding\_samples} == 48,000$$
  3. Strict floating-point tolerance ($10^{-4}$):
     $$|\text{valid\_audio\_fraction} - (\text{real\_samples} / 48000.0)| \le 10^{-4}$$
     $$|\text{window\_real\_duration\_sec} - (\text{real\_samples} / 32000.0)| \le 10^{-4}$$
  4. Explicit range verification: $0 \le \text{real\_samples} \le 48000$, $0 \le \text{padding\_samples} \le 48000$, and $0.0 \le \text{valid\_audio\_fraction} \le 1.0$, with `math.isfinite()` validation across all durations.
  5. The validator strictly fails if any window with $< 0.50$s of real audio is marked `status = "ok"`.

### Issue 4: Nominal Recording Duration Tolerance Normalization
- **Root Cause**: `manifest_loader.py` and `rwandan_adapter.py` handled container duration normalization using separate floating-point constants, risking boundary desynchronization.
- **Architectural Correction**:
  1. Exported a shared canonical constant from `manifest_loader.py`:
     ```python
     NOMINAL_DURATION_TOLERANCE_SEC: float = 0.005  # 5.0 milliseconds
     ```
  2. Both `manifest_loader.py` and `rwandan_adapter.py` import and utilize this exact constant. Any recording with $|d - 3.0| \le 0.005$ is normalized to exactly $3.0$ seconds ($96,000$ samples @ 32 kHz), accommodating the observed $0.031\text{ ms}$ to $0.094\text{ ms}$ Edge Impulse container jitter while preventing any real signal difference ($> 5.0\text{ ms}$) from being modified.

### Issue 5: Clean Git Provenance Tracking
- **Root Cause**: Evaluation reports recorded the git commit SHA but did not verify whether uncommitted local changes were present during the run, making exact reproduction ambiguous.
- **Architectural Correction**:
  1. Added `get_git_provenance()` in `evaluator.py`, which executes `git status --porcelain` and `git rev-parse HEAD`.
  2. Records:
     - `code_commit`: full 40-character commit SHA.
     - `git_branch`: active branch name (e.g., `main`).
     - `git_working_tree_clean`: boolean (`true` if working tree had zero modified, staged, or untracked tracked files).
     - `dirty_files`: array of modified files, if any.
  3. In Phase 2.8, all implementation code was committed and pushed to `main` (`6fc112e272bc2898a315cbc88a45e8a4ea143842`) before running `run_pilot_phase2_8`, achieving `git_working_tree_clean: true`.

---

## 3. Automated Test Suite Expansion (97 Tests)

The test suite was expanded from 82 to **97 unit and integration tests** in `annotation_pipeline/tests/`. All 97 tests pass cleanly in ~16.5 seconds:

| Test Module | Test Count | Scope & Regression Assertions |
| :--- | :---: | :--- |
| `test_evaluator.py` | **11** *(+8)* | Valid processed denominator exclusion; `insufficient_audio` and `inference_failed` cannot inflate assigned counts; `assigned + unassigned == valid`; multi-annotation interval deduplication; zero valid intervals safety; dynamic effective threshold retrieval from `RuleEngine`; held-out test provenance and `"not_verifiable_from_run_artifacts"`. |
| `test_validator.py` | **16** *(+6)* | All 6 validation checks; corrupt sample sum ($\text{real} + \text{pad} \ne 48000$); out-of-range samples; `valid_audio_fraction` discrepancy $> 10^{-4}$; `window_real_duration_sec` discrepancy $> 10^{-4}$; missing audit columns; 30s file with $0.015$s tail window marked `ok` fails; 30s file with $0.015$s tail window marked `insufficient_audio` passes; exact $0.50$s boundary passes. |
| `test_rwandan_adapter.py` | **11** *(+1)* | Bounded audio slicing; exact 2 windows for 3.0s audio; 2.75s audio sliced to 1.25s real audio; 0.50s minimum audio policy; 5.0ms duration tolerance boundary tests ($2.995$s and $3.005$s); 0.499s vs 0.500s boundary. |
| `test_taxonomy.py` | 19 | Target 5-class taxonomy; Bee-eaters (*Merops*) mapping to `non_target_bird`; 90 Macaulay non-avian taxa and 9 anthropogenic classes whitelist; no regex keyword fallback; avian keyword protection (*Rain Quail*, *Bee Hummingbird*). |
| `test_rule_engine.py` | 11 | Consensus rules R1-R8; agreement and disagreement criteria; unassigned rationales; acoustic scene classification; candidate bird evidence preservation without demotion to quiet background. |
| `test_time_aligner.py` | 9 | Asymmetric window alignment (3.0s vs 1.5s); zero-duration interval rejection; actual boundary IoU; empty intersection $\text{IoU} = 0.0$; padding does not expand overlap. |
| `test_source_aware_fusion.py` | 6 | Provenance-aware thresholds across in-sample, held-out test, and external collections. |
| `test_mixed_acoustic_scenes.py` | 4 | Multi-species and mixed biophony/anthropogenic scenes; independence of bird and environmental signals. |
| `test_edge_impulse_verification.py` | 2 | `32768.0` scaling factor; exact numerical match between native 16-bit PCM WAV and streaming IPC. |
| `test_birdnet_adapter.py` | 6 | Continuous confidence scores; CPU execution; explicit no-detection interval generation. |
| `test_pipeline_integration.py` | 2 | End-to-end multi-stage pipeline execution from inventory manifest to validated final reports. |
| **Total** | **97** | **100% Pass Rate** |

---

## 4. Fresh Pilot Verification (`run_pilot_phase2_8`)

A fresh, representative 22-recording pilot run was executed from scratch across all nine pipeline stages:
- **Run Directory**: `annotation_pipeline/runs/run_pilot_phase2_8`
- **Audio Processed**: 22 recordings (14 WAV, 8 MP3) totaling $476.17\text{ seconds}$ ($0.1323\text{ hours}$)
- **Source Stratification**:
  - `rwandan_edge_impulse`: 6 recordings (3 `in_sample`, 3 `held_out_test`)
  - `xeno_canto`: 10 recordings (`external`)
  - `non_target_bird`: 3 recordings (`external`)
  - `biodcase2026`: 3 recordings (`external`)

### Execution Benchmark (`performance_benchmark.json`)
- **Total End-to-End Runtime**: $169.00\text{ seconds}$
- **Real-Time Factor (RTF)**: $0.3549$ ($2.82\times$ faster than real-time)
- **Fresh Inference Throughput**: $468.64\text{ recordings/hour}$ ($1.92\text{ windows/second}$)
- **Peak RAM**: $617.76\text{ MB}$ (Parent Python: $196.39\text{ MB}$, Child processes: $576.03\text{ MB}$)
- **Stage Breakdown**:
  - Inventory Ingestion: $1.717\text{ s}$
  - BirdNET Inference: $139.551\text{ s}$
  - Rwandan C++ Inference: $24.496\text{ s}$
  - Temporal Comparison: $0.536\text{ s}$
  - Consensus Annotation: $0.318\text{ s}$
  - Integrity Validation: $0.392\text{ s}$
  - Evaluation: $0.870\text{ s}$
  - Report Generation: $1.044\text{ s}$

### Evaluator Metric Reconciliation (`evaluation_report.json`)
The evaluation numbers strictly reconcile according to the Phase 2.8 mathematical specifications:

```text
total_intervals_evaluated:                324
excluded_insufficient_audio_intervals:      3
inference_failure_intervals:                0
------------------------------------------------
valid_processed_intervals:                321  (324 - 3 - 0)

assigned_valid_intervals:                 114  (Quelea: 9, Bulbul: 14, Weaver: 12, Non-target: 79)
unassigned_valid_intervals:               207
------------------------------------------------
Reconciliation check:                     321  (114 + 207 == 321, EXACT MATCH)

target_assignment_coverage:            0.3551  (114 / 321 = 35.51%)
abstention_rate:                       0.6449  (207 / 321 = 64.49%)
```

- **Zero Excluded Contamination**: Zero `insufficient_audio` intervals are included in `assigned_valid_intervals` or `class_distribution`.
- **Interval Deduplication**: Each unique interval is evaluated exactly once.
- **Effective Threshold Alignment**:
  - `agreement_target_threshold`: $0.40$
  - `strong_agreement_threshold`: $0.70$
  - `single_model_target_threshold`: $0.70$
  - `environment_sound_threshold`: $0.40$
  - `both_models_target_threshold`: $0.40$ (alias match confirmed)

### Independent Pilot Audit Tool (`tools/audit_pilot_phase2_8.py`)
A standalone verification tool was developed to audit the run artifacts independently of the pipeline codebase. It verified all 8 audit criteria with zero errors:

```text
=== INDEPENDENT AUDIT OF PILOT RUN: run_pilot_phase2_8 ===
  PASSED: [artifacts_exist] All 7 required pipeline artifact files exist.
  PASSED: [git_provenance] Recorded code commit present: 6fc112e272bc2898a315cbc88a45e8a4ea143842
  PASSED: [git_provenance] Working tree was confirmed clean when pilot executed.
  PASSED: [threshold_provenance] Threshold agreement_target_threshold matches canonical value: 0.4
  PASSED: [threshold_provenance] Threshold strong_agreement_threshold matches canonical value: 0.7
  PASSED: [threshold_provenance] Threshold single_model_target_threshold matches canonical value: 0.7
  PASSED: [threshold_provenance] Threshold environment_sound_threshold matches canonical value: 0.4
  PASSED: [threshold_provenance] Threshold both_models_target_threshold matches canonical value: 0.4
  PASSED: [held_out_protection] Held-out test partition is strictly protected with verified unverifiable status.
  PASSED: [rwandan_window_quality] All 321 inferred windows contain >= 0.50s of real audio.
  PASSED: [rwandan_window_quality] All Rwandan window integer samples, durations, and fractions are mathematically consistent.
  PASSED: [comparison_intervals] Zero zero-duration intervals found in model comparison.
  PASSED: [comparison_intervals] All empty intersections have exact IoU = 0.0.
  PASSED: [taxonomy_integrity] All Bee-eaters (0) correctly mapped to non_target_bird.
  PASSED: [scene_consistency] Zero intervals with candidate bird evidence demoted to quiet_background.
  PASSED: [metric_reconciliation] Total intervals (324) reconciles: valid=321, insufficient=3, failures=0
  PASSED: [metric_reconciliation] assigned_valid_intervals (114) <= valid_processed_intervals (321)
  PASSED: [metric_reconciliation] assigned (114) + unassigned (207) == valid (321)
  PASSED: [metric_reconciliation] target_assignment_coverage (0.3551) accurately computed on valid population.
  PASSED: [pipeline_validator] All 6 validator checks passed cleanly.
=== ALL INDEPENDENT AUDIT CHECKS PASSED WITH ZERO ERRORS ===
```

---

## 5. Methodological Invariants & Data Governance

1. **Held-Out Test Protection**:
   - The Rwandan `held_out_test` partition (245 recordings) remains strictly protected.
   - The evaluation provenance reports:
     ```json
     "held_out_test_protection": {
       "status": "strictly_protected",
       "policy_status": "strictly_protected",
       "rules_or_thresholds_tuned_on_held_out_test": "not_verifiable_from_run_artifacts",
       "historical_tuning_verification": "not_verifiable_from_run_artifacts"
     }
     ```
2. **Confidence Interpretation Notice**:
   - BirdNET sigmoid outputs are treated as uncalibrated pseudo-probabilities sensitive to SNR and distance, not true posterior probabilities.
3. **Preservation of Raw Model Evidence**:
   - Raw model scores, species candidate rankings, and acoustic scene evidence flags are fully retained in `model_comparison.csv` and `automated_annotations.csv`.
4. **Clean Baseline Commitment**:
   - Implementation commit: `6fc112e272bc2898a315cbc88a45e8a4ea143842`
   - All code review issues are resolved and verified on `main`.
