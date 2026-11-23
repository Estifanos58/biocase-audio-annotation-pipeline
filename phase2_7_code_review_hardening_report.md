# Phase 2.7 Verification Report: Independent Code Review Hardening

**Project**: BioCASE Dual-Model Audio Annotation Pipeline  
**Date**: November 23, 2026  
**Status**: Accepted & Hardened  
**Target Repository**: `https://github.com/Estifanos58/biocase-audio-annotation-pipeline`  
**Test Suite**: 82 / 82 tests passing (`annotation_pipeline/tests/`)  
**Pilot Verification**: `annotation_pipeline/runs/run_pilot_phase2_7` (22 recordings across all exposure groups)

---

## 1. Executive Summary

Following an independent code review of the production baseline, four architectural and algorithmic vulnerabilities were identified in the audio processing, taxonomy mapping, quality validation, and provenance reporting layers. This report documents the exact root causes, technical fixes, verification tests, and pilot run findings implemented under Phase 2.7 hardening.

All fixes preserve the established pipeline architecture, source-aware fusion policies, raw evidence outputs, and strict protection of the Rwandan `held_out_test` partition.

---

## 2. Issues Addressed & Technical Implementations

### Issue 1: Rwandan Window Boundary Handling & Tail Windows

#### Root Cause
In `rwandan_adapter.py`, the window-generation loop previously iterated over decoded audio samples without enforcing an upper boundary derived from the manifest's declared recording duration. In container formats where audio files contained slightly more decoded samples than the manifest declared (or where Edge Impulse files had container jitter of a few milliseconds/samples, such as 96,001–96,003 samples instead of 96,000 for nominal 3.0s recordings), the adapter created an additional tail window containing only 1–3 samples. Furthermore, partial windows could erroneously incorporate samples beyond the recording's effective boundary.

#### Implemented Fix
1. **Effective Sample Boundary Clamping**:
   An explicit boundary is computed:
   $$\text{effective\_sample\_boundary} = \min(\text{decoded\_samples}, \text{manifest\_max\_samples})$$
   $$\text{manifest\_max\_samples} = \lfloor \text{effective\_duration\_sec} \times \text{target\_sr} + 0.5 \rfloor$$
   Input audio is strictly sliced to `audio[:effective_sample_boundary]`. Samples beyond this boundary never enter window generation or inference.
2. **Sub-millisecond Container Jitter Normalization**:
   In both `manifest_loader.py` and `rwandan_adapter.py`, if a recording's duration is within 5 ms of the nominal 3.0-second Edge Impulse duration ($|d - 3.0| < 0.005$), the duration is standardized to exactly $3.0$ seconds ($96,000$ samples @ 32 kHz).
3. **Deterministic Window Count**:
   A 3.0-second recording generates exactly two 1.5-second windows (48,000 samples each), never three. Windows are never started at or beyond the recording duration ($t_{\text{start}} \ge \text{duration}$).
4. **Per-Window Metadata Tracking**:
   Each window tracks:
   - `real_samples`: Exact number of genuine decoded samples in the window.
   - `padding_samples`: Number of zero-padding samples added to reach the 48,000-sample model input size.
   - `window_real_duration_sec`: $\text{real\_samples} / 32000.0$.
   - `valid_audio_fraction`: $\text{real\_samples} / 48000.0$.
5. **Minimum Usable-Audio Policy**:
   A minimum usable-audio threshold of **0.50 seconds** (16,000 samples, or $\text{valid\_audio\_fraction} \ge 0.333333$) is enforced. Incomplete windows with $< 0.50$s of real audio are marked `status = "insufficient_audio"`, with `top_class = "insufficient_audio"` and `confidence = 0.0`. They are completely excluded from model inference. Legitimate partial windows with $\ge 0.50$s of real audio are padded to 48,000 samples, inferred, and marked `status = "ok"`.

---

### Issue 2: Per-Window Minimum-Audio Validation

#### Root Cause
In `validator.py`, the validation check for minimum audio checked `actual_duration_sec`, which represents the entire recording's duration (e.g., 30.0s), against the 0.50s threshold. Consequently, a 30-second recording with a severely underfilled final tail window (e.g., 0.015s real audio) marked `status = "ok"` would erroneously pass validation because the recording duration (30.0s) exceeded 0.50s.

#### Implemented Fix
The validation audit in `_validate_rwandan_file` was refactored to inspect individual window attributes:
1. Validates that if a window contains `real_samples < 16,000` ($< 0.50$s) or `window_real_duration_sec < 0.50`, its status must be either `"insufficient_audio"` or `"inference_failed"`. If its status is `"ok"` or any other inference status, validation immediately fails.
2. Validates that legitimate partial windows ($\ge 0.50$s) marked `"ok"` pass validation.
3. Audits internal metadata consistency:
   - $\text{real\_samples} + \text{padding\_samples} == 48,000$
   - $|\text{valid\_audio\_fraction} - (\text{real\_samples} / 48000)| < 10^{-4}$
   - $|\text{window\_real\_duration\_sec} - (\text{real\_samples} / 32000)| < 10^{-4}$

---

### Issue 3: Elimination of Unsafe BirdNET Keyword Fallback

#### Root Cause
In `birdnet_adapter.py`, after checking exact whitelist matches, a regex loop (`NON_AVIAN_KEYWORDS = {"frog", "toad", "cricket", "katydid", "cicada", "insect", "mammal", "dog", "engine", "noise", "siren", "human", "wolf", "bee"}`) was used as a fallback to map any label containing those substrings to `("environment_sounds", False)`. This caused unsupported biological classes (such as non-avian animal calls not recognized by the pipeline) and potential edge cases to be classified as environmental noise without explicit taxonomy verification.

#### Implemented Fix
1. **Complete Removal of Regex Keyword Fallback**:
   The `NON_AVIAN_KEYWORDS` set and regex search loop were completely deleted.
2. **Explicit Taxonomy Whitelisting**:
   The environmental whitelist is composed exclusively of:
   - 9 supported active anthropogenic/domestic sound classes (`Engine_Engine`, `Dog_Dog`, `Fireworks_Fireworks`, `Gun_Gun`, `Human non-vocal`, `Human vocal`, `Human whistle`, `Power tools`, `Siren`).
   - 90 verified Macaulay non-avian taxa (prefixed `t-` in BirdNET 2024E, e.g., Gray Wolf *Canis lupus*, American Bullfrog, True Katydid).
3. **Strict Bee-eater & Avian Protection**:
   All Bee-eaters (*Merops*) and avian species map to `("non_target_bird", True)` unless they are explicitly one of the three target species.
4. **Unsupported Label Handling**:
   Any unknown, synthetic, or unsupported animal label (e.g., *Canis simensis*, *Dendrobates tinctorius*, *Cave Cricket*, synthetic tokens) maps strictly to `("", False)` (unassigned non-event), preventing corruption of environmental sound metrics.
5. **Avian Keyword Protection**:
   Avian species with misleading common names (*Rain Quail*, *Bee Hummingbird*, *Cricket Longtail*, *Green Catbird*, *Tawny Frogmouth*) remain protected as `non_target_bird`.

---

### Issue 4: Provenance-Based Held-Out Test Protection Reporting

#### Root Cause
In `evaluator.py`, the evaluation report previously emitted:
`rules_or_thresholds_tuned_on_held_out_test: false`
An evaluator running post-hoc on run artifacts cannot logically prove a universal negative regarding historical tuning without complete development provenance. Emitting an unverified `false` overstated the evaluator's verification capability.

#### Implemented Fix
1. **Truthful Status Reporting**:
   The evaluation report now outputs:
   ```json
   "held_out_test_protection": {
       "status": "strictly_protected",
       "policy_status": "strictly_protected",
       "rules_or_thresholds_tuned_on_held_out_test": "not_verifiable_from_run_artifacts",
       "historical_tuning_verification": "not_verifiable_from_run_artifacts",
       "provenance": {
           "run_identifier": "run_pilot_phase2_7",
           "code_commit": "d090f514ada60caaa7a34647e149f00cc7127967",
           "threshold_values": {
               "single_model_target_threshold": 0.70,
               "agreement_target_threshold": 0.50,
               "environment_confidence_threshold": 0.40
           },
           "configuration_snapshot": { ... }
       }
   }
   ```
2. **Policy Enforcement Maintained**:
   The strict invariant prohibiting threshold calibration, rule fitting, or training against the `held_out_test` partition remains actively enforced in code and policy.

---

## 3. Test Suite & Regression Coverage

The unit and integration test suite was expanded to **82 automated tests** across 11 modules (`annotation_pipeline/tests/`). All 82 tests pass cleanly.

| Module | Test Count | Key Invariants Verified |
| :--- | :---: | :--- |
| `test_taxonomy.py` | 19 | Whitelist matching, Bee-eaters (*Merops*) mapping, unsupported animal tokens remaining unassigned, misleading avian names remaining avian. |
| `test_rwandan_adapter.py` | 10 | Bounded audio slicing, 3.0s audio emitting exactly 2 windows, 2.75s manifest with 3.0s audio bound to 1.25s real audio, 0.50s minimum audio policy, boundary tests at 0.499s and 0.50s. |
| `test_validator.py` | 10 | Rejection of $< 0.50$s window marked `ok` on 30s file, acceptance of $< 0.50$s window marked `insufficient_audio`, metadata consistency ($\text{real} + \text{pad} == 48000$). |
| `test_evaluator.py` | 3 | Valid processed interval denominator calculation, held-out test provenance snapshot, and `"not_verifiable_from_run_artifacts"` status. |
| `test_time_aligner.py` | 9 | Asymmetric temporal alignment, zero-duration rejection, IoU calculation on actual bounds, empty intersection $\text{IoU} = 0.0$. |
| `test_rule_engine.py` | 11 | Consensus rules R1-R8, acoustic scene classification, preservation of candidate bird evidence without quiet background demotion. |
| `test_source_aware_fusion.py` | 6 | Provenance-aware thresholds across in-sample, held-out, and external collections. |
| `test_mixed_acoustic_scenes.py` | 4 | Multi-species and mixed biophony/anthropogenic scenes; independence of bird and environmental signals. |
| `test_edge_impulse_verification.py` | 2 | `32768.0` scaling factor and numerical equivalence to native WAV inference. |
| `test_birdnet_adapter.py` | 6 | Continuous confidence scores, CPU execution, explicit no-detection interval generation. |
| `test_pipeline_integration.py` | 2 | End-to-end multi-stage pipeline execution from inventory to final validated reports. |
| **Total** | **82** | **100% Pass Rate** |

---

## 4. Pilot Run Verification (`run_pilot_phase2_7`)

A fresh, representative 22-recording pilot run was executed across all nine pipeline stages:
`annotation_pipeline/runs/run_pilot_phase2_7`

### Audit Assertions & Results

1. **Rwandan Windowing & Boundary Audit**:
   - Total Rwandan Edge Impulse 3.0s recordings: 6
   - Total windows generated: 12 (exactly 2 windows per 3.0s recording, 0 tail windows).
   - BioDCASE 2.75s recordings: Window 0 contains 1.5s real audio; Window 1 contains exactly 1.25s (40,000 real samples, 8,000 padding).
   - Number of inferred windows with $< 0.50$s of real audio: **0**.
   - Number of insufficient audio windows: 3 (all correctly marked `status = "insufficient_audio"` with 0 model inference calls).
2. **Temporal Alignment & IoU Audit**:
   - Zero-duration intervals: **0**.
   - Empty intersections with $\text{IoU} > 0.0$: **0**.
3. **Taxonomy & Whitelist Audit**:
   - Bee-eaters (*Merops*) correctly mapped to `non_target_bird`: **100%**.
   - Environmental sounds correctly mapped to `environment_sounds`: **100%**.
   - No unknown labels mapped to environmental noise.
4. **Scene Consistency Audit**:
   - Demotions from `pure_bird` to `quiet_background`: **0**.
   - Total intervals with candidate bird evidence preserved: **188**.
5. **Validation & Evaluation Audit**:
   - `validator.py`: All 6 checks pass cleanly (`is_valid = True`).
   - `evaluator.py`: Total aligned intervals = 324; `valid_processed_intervals` = 321; `excluded_insufficient_audio` = 3; `inference_failures` = 0.
   - Held-out test protection status: `"strictly_protected"`, historical tuning: `"not_verifiable_from_run_artifacts"`, provenance snapshot fully populated.

---

## 5. Conclusion & Recommendations

The Phase 2.7 hardening successfully closes all code review issues without breaking existing functionality or modifying external thresholds. The pipeline is hardened, fully verified, and ready for production deployment.
