# Dual-Model Audio Annotation Pipeline (Phase 2.8)
## BirdNET-Analyzer & Rwandan Edge Impulse Model for Bioacoustic Monitoring

A reproducible, resource-efficient, offline audio annotation and consensus pipeline designed for bird and pest detection research (specifically **Red-billed Quelea**, **Village Weaver**, and **Common Bulbul**).

The pipeline compares independent predictions from two models:
1. **BirdNET-Analyzer (v2.4.0)**: Deep bioacoustic foundation model covering over 6,000 avian species globally.
2. **Rwandan FarmMonitoring Model (Edge Impulse Deployment v9)**: Non-quantized (float32) specialized edge classifier with built-in Mel-Frequency Energy (MFE) DSP.

---

## 1. Target Taxonomy

The annotation system maps all detections and recordings into a strict **5-class target taxonomy**:

| Class ID | Target Class Name | Scientific / Description | Included Sources / Species |
| :--- | :--- | :--- | :--- |
| 1 | `red_billed_quelea` | *Quelea quelea* | Primary agricultural pest target |
| 2 | `village_weaver` | *Ploceus cucullatus* | Agricultural pest target |
| 3 | `common_bulbul` | *Pycnonotus barbatus* | Co-occurring agricultural frugivore/pest target |
| 4 | `non_target_bird` | All other avian species | Chubbs cisticola, Common Waxbill, White-browed Robin-chat, Yellow-fronted Canary, European Bee-eater, Blue-cheeked Bee-eater, and all genuine *Aves* |
| 5 | `environment_sounds` | Recognized positive non-avian acoustic events | 90 verified Macaulay non-avian taxa (amphibians, insects, mammals in BirdNET 2024E) and 9 supported active anthropogenic/domestic events (Engine, Dog, Siren, Power tools, Fireworks, Gun, Human vocal, Human non-vocal, Human whistle) |

### Strict Classification Invariants
- **No Class Conflation**: Metadata flags like `present`, `absent`, or `uncertain` are **never** used as model classes.
- **Processing Status as Metadata**: Statuses such as `agreement`, `disagreement`, `no_detection`, `insufficient_audio`, and `inference_failed` are stored as metadata attributes, not class targets.
- **Rwandan `Other` Category**: The Rwandan model's `Other` class is a mixed background category that includes both non-target birds and environmental sounds. It is **never** automatically mapped to `environment_sounds` or `non_target_bird`.
- **Bee-Eater & Avian Protection**: All Bee-eaters (*Merops apiaster*, *Merops persicus*, *Merops orientalis*, etc.) and all known avian species map to `non_target_bird` unless they are explicitly among the three focal target species.
- **BirdNET Non-Event & Non-Avian Whitelist**:
  - **Auxiliary Training Classes (2 classes)**: `Noise_Noise` (index 3927, code `nocall`) and `Environmental_Environmental` (index 2152, code `envrnm`) are auxiliary background training tokens, **not** active model detectors for weather. They map to empty string `""` (unassigned/non-event) and never to `environment_sounds` or `non_target_bird`.
  - **Supported Active Non-Events (9 classes)**: `Dog_Dog`, `Engine_Engine`, `Fireworks_Fireworks`, `Gun_Gun`, `Human non-vocal`, `Human vocal`, `Human whistle`, `Power tools`, and `Siren` represent recognized positive sound events and map to `environment_sounds`.
  - **Verified Macaulay Non-Avian Taxa (90 classes)**: Exact mappings for verified non-avian animal vocalizations in BirdNET V2.4 (prefixed with `t-` in `eBird_taxonomy_codes_2024E.json`, e.g., Gray Wolf, American Bullfrog, Katydid) map to `environment_sounds`.
  - **No Substring/Keyword Fallback**: Broad substring or keyword matching (e.g. matching `frog`, `cricket`, `wolf`, `bee`) is strictly prohibited. Unsupported animal vocalizations and synthetic labels remain unassigned (`""`, `False`) rather than being incorrectly categorized as environmental noise.
  - **Avian Name Keyword Protection**: Birds with animal or environmental substrings in their English common names (e.g., *Rain Quail*, *Bee Hummingbird*, *Cricket Longtail*, *Green Catbird*, *Tawny Frogmouth*) are explicitly protected and mapped to `non_target_bird`.
- **Environment Sounds Decision Logic**:
  - Positive environmental detections with confidence $\ge 0.40$ in pure environmental scenes are assigned to `environment_sounds` (`RULE_POSITIVE_ENVIRONMENT_ASSIGNED`).
  - Environmental detections below threshold ($< 0.40$) remain unassigned (`RULE_ENVIRONMENT_BELOW_CONFIDENCE`).
  - Silence, `no_detection`, auxiliary tokens, and unassigned labels remain strictly unassigned (`RULE_NO_DETECTION`).
  - In mixed bird/environment scenes, bird activity is evaluated first and assigned as primary, while environmental condition metadata is preserved.

---

## 2. System Architecture & Directory Structure

```
Biocase_Dataset/
├── annotation_pipeline/
│   ├── config/
│   │   ├── pipeline_config.json          # Operational parameters (sample rates, thresholds, rules)
│   │   └── taxonomy_config.json          # Taxonomy definitions, mappings, and class schemas
│   ├── scripts/
│   │   └── run_pipeline.py               # Master CLI orchestrator (entry point)
│   ├── src/
│   │   ├── inventory/
│   │   │   └── manifest_loader.py        # Dataset manifest ingestion, duration standardization & exposure tagging
│   │   ├── birdnet/
│   │   │   └── birdnet_adapter.py        # BirdNET-Analyzer wrapper & explicit no-detection generator
│   │   ├── rwandan/
│   │   │   └── rwandan_adapter.py        # Bounded window slicing & IPC streaming adapter for Rwandan C++ runner
│   │   ├── comparison/
│   │   │   ├── time_aligner.py           # Temporal intersection, IoU & shorter-window coverage
│   │   │   └── model_comparator.py       # Pairwise window comparison & agreement classifier
│   │   ├── annotation/
│   │   │   └── rule_engine.py            # Configuration-driven consensus annotation engine (8 rules)
│   │   ├── evaluation/
│   │   │   └── evaluator.py              # Stratified coverage, abstention, ground truth & held-out provenance
│   │   ├── validation/
│   │   │   └── validator.py              # Schema, per-window audio duration, sample consistency & integrity verifier
│   │   └── reporting/
│   │       └── report_generator.py       # JSON metrics & Markdown summary report generator
│   ├── tests/                            # Comprehensive unit test suite (105 tests)
│   │   ├── test_taxonomy.py              # 19 tests: taxonomy, whitelisting, Bee-eaters, keyword protection
│   │   ├── test_time_aligner.py          # 9 tests: asymmetric window alignment, zero duration, IoU
│   │   ├── test_rule_engine.py           # 11 tests: consensus rules R1-R8, mixed scenes, scene preservation
│   │   ├── test_rwandan_adapter.py       # 11 tests: IPC streaming, bounded slicing, 5ms tolerance, minimum-audio policy
│   │   ├── test_edge_impulse_verification.py # 2 tests: 32768.0 scaling factor & MFE DSP verification
│   │   ├── test_birdnet_adapter.py       # 6 tests: BirdNET CPU inference, continuous scores, no-detection
│   │   ├── test_mixed_acoustic_scenes.py # 4 tests: multi-species & mixed biophony/anthropogenic scenes
│   │   ├── test_source_aware_fusion.py   # 6 tests: exposure-aware consensus rules across source splits
│   │   ├── test_validator.py             # 17 tests: schema, per-window sample & duration integrity, tail checks, malformed timestamps
│   │   ├── test_evaluator.py             # 13 tests: valid-processed denominator, non-inflation, deduplication, threshold provenance
│   │   ├── test_audit_script.py          # 5 tests: independent metric recalculation, Bee-eater status, expected commit
│   │   └── test_pipeline_integration.py  # 2 tests: end-to-end integration across all pipeline stages
│   └── runs/                             # Execution runs with full provenance
│       └── run_pilot_phase2_8/
│           ├── inventory/inventory.csv
│           ├── birdnet/birdnet_predictions.csv
│           ├── rwandan/rwandan_model_predictions.csv
│           ├── comparison/model_comparison.csv
│           ├── final/
│           │   ├── automated_annotations.csv
│           │   ├── validation_report.json
│           │   ├── evaluation_report.json
│           │   ├── performance_benchmark.json
│           │   ├── pipeline_run_summary.json
│           │   ├── pipeline_run_report.md
│           │   └── audit_summary.json
│           └── logs/pipeline.log
└── models/
    └── rwandan_farmmonitoring/
        ├── model-export-float32/         # Edge Impulse C++ SDK and float32 weights
        └── standalone-runner/
            ├── build/app.exe             # Compiled standalone C++ inference executable
            ├── Makefile                  # Build script with Windows response-file support
            └── source/main.cpp           # IPC binary-stream runner
```

---

## 3. Rwandan Model Windowing & Minimum Usable-Audio Policy

### Bounded Window Generation
- **Effective Sample Boundary**: Slices input audio strictly to `effective_sample_boundary = min(decoded_samples, manifest_max_samples)`. Extra samples resulting from container padding or decoded lengths exceeding manifest duration are never passed to inference.
- **3.0-Second Recordings**: Standardizes minor sub-millisecond container jitter ($< 5\text{ ms}$) via a shared canonical constant `NOMINAL_DURATION_TOLERANCE_SEC = 0.005` (5.0 ms) utilized identically across `manifest_loader.py` and `rwandan_adapter.py`. Exactly two full 1.5-second windows (48,000 samples each @ 32 kHz) are generated for a 3.0s recording, eliminating artificial 1-to-3-sample tail windows.
- **Per-Window Metadata Tracking**:
  - `real_samples`: Exact number of decoded audio samples from the bounded recording falling inside the window.
  - `padding_samples`: Number of zero-padding samples added to satisfy the 48,000-sample model input size.
  - `window_real_duration_sec`: Duration of real audio in the window ($\text{real\_samples} / 32000$).
  - `valid_audio_fraction`: Fraction of usable audio ($\text{real\_samples} / 48000$).
- **Minimum Usable-Audio Policy**:
  - A window requires at least **0.50 seconds** (16,000 samples) of genuine audio ($\text{valid\_audio\_fraction} \ge 0.333333$).
  - Incomplete final windows with $< 0.50$ seconds of real audio are explicitly marked with `status = "insufficient_audio"` and assigned `top_class = "insufficient_audio"`, `confidence = 0.0`. They are **never** passed to model inference or classified as successful predictions.
  - Legitimate partial windows containing $\ge 0.50$ seconds of usable audio are zero-padded to 48,000 samples, inferred, and marked with `status = "ok"`.

### Verification of the 16-Bit PCM Scaling Factor (`32768.0`)
- **Root Cause Analysis**: Edge Impulse audio DSP (`extract_mfe_features`) is designed for signed 16-bit integer PCM amplitudes $[-32768, 32767]$. In `speechpy/processing.hpp` (`mfe_normalization`), the energy is computed as $10 \log_{10}(\text{energy}) + 52$. When standard audio loaders return normalized floats in $[-1.0, 1.0]$, the calculated energy is reduced by $20 \log_{10}(32768) \approx 90.3\text{ dB}$, falling far below the $-52\text{ dB}$ noise floor and collapsing all predictions to `Other: 1.000`.
- **Scaling & Clipping**: Scaling normalized floats by `32768.0` and clipping to $[-32768.0, 32767.0]$ restores the expected dynamic range.
- **Numerical Equivalence Proof**: In automated test `test_edge_impulse_verification.py`, raw 8-class outputs were compared between native 16-bit PCM WAV mode and scaled streaming mode, yielding a maximum absolute difference of **0.00000000** (exact numerical match).

---

## 4. BirdNET-Analyzer Model Verification & Hardening

### Exact Model Weights Verification
- **Model File**: `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`
- **Model Version**: `2.4.0` (BirdNET Global 6K v2.4 FP32)
- **Model Size**: `51,726,412` bytes
- **SHA-256 Checksum**: `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c`
- **Execution**: CPU inference only, deterministic single-threaded batch execution.

### Taxonomy Hardening & Whitelist Policy
- **No Regex Keyword Fallback**: Broad substring searches across arbitrary tokens have been eliminated to prevent false classification of unknown biological sounds.
- **Verified Whitelist Mapping**: 90 verified Macaulay non-avian taxa (amphibians, insects, mammals) and 9 supported active anthropogenic events map to `environment_sounds`.
- **Bee-Eater Preservation**: All Bee-eater species (*Merops*) map to `non_target_bird`.
- **Unassigned Fallback**: All unrecognized, unsupported, or ambiguous labels map to `("", False)` (unassigned non-event), preventing synthetic or novel animal calls from polluting environmental sound metrics.

---

## 5. Dataset Inventory & Provenance Protections

The pipeline ingests the authoritative master dataset manifest:
`reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv` (2,851 total recordings).

### Provenance Splits & Exposure Flags
Every recording is assigned a strict `model_exposure` tag to safeguard evaluation integrity:

| Source | Count | Split | Model Exposure | Usage Restrictions |
| :--- | :--- | :--- | :--- | :--- |
| `rwandan_edge_impulse` | 992 | `training` | `in_sample` | Model was trained on this data. Predictions reflect training accuracy. |
| `rwandan_edge_impulse` | 245 | `testing` | `held_out_test` | **STRICTLY PROTECTED**. Never used for threshold calibration, rule tuning, or training. |
| `xeno_canto` | 545 | N/A | `external` | Independent global field recordings. Source labels treated as metadata. |
| `non_target_bird` | 869 | N/A | `external` | Negative controls. All 869 recordings retained without downsampling. |
| `biodcase2026` | 200 | N/A | `external` | Unverified aviary recordings. Processed without prior assumptions. |

---

## 6. Temporal Alignment & Comparison Hardening

Because BirdNET uses **3.0-second** windows and the Rwandan model uses **1.5-second** windows:
1. **Bounded Intersection & Overlap**:
   $$\text{overlap} = \max(0, \min(t_{1,\text{end}}, t_{2,\text{end}}) - \max(t_{1,\text{start}}, t_{2,\text{start}}))$$
   - Zero-duration and invalid intervals ($t_{\text{end}} \le t_{\text{start}}$) are strictly rejected.
   - Padded portions of windows are excluded from temporal intersection calculations.
2. **Intersection-over-Union (IoU)**:
   $$\text{IoU} = \frac{\text{overlap}}{\max(t_{1,\text{end}}, t_{2,\text{end}}) - \min(t_{1,\text{start}}, t_{2,\text{start}})}$$
   - Empty or zero-duration intersections strictly yield $\text{IoU} = 0.0$.
3. **Agreement Statistics Hardening**:
   - Windows marked with `status = "insufficient_audio"` or `status = "inference_failed"` are strictly excluded from model agreement denominators to prevent artificial deflation or inflation of concordance.

---

## 7. Consensus Rule Engine & Acoustic Scene Logic

The consensus engine evaluates aligned predictions using 8 explicit, deterministic rules:

| Rule ID | Name | Criteria | Assigned Class | Status Metadata |
| :--- | :--- | :--- | :--- | :--- |
| `R1` | `rule_both_target_agree` | Both models predict the same target species with score $\ge$ threshold | `red_billed_quelea`, `village_weaver`, `common_bulbul` | `agreement` |
| `R2` | `rule_both_nontarget_agree` | Both models indicate a non-target bird species | `non_target_bird` | `agreement` |
| `R3` | `rule_target_disagreement` | Model A predicts Target 1, Model B predicts Target 2 | `unassigned` | `disagreement` |
| `R4` | `rule_target_vs_nontarget_disagreement` | One model predicts a target bird, other predicts non-target bird | `unassigned` | `disagreement` |
| `R5` | `rule_bird_vs_mixed_other` | One model predicts bird, Rwandan model predicts mixed `Other` | Conditional (`unassigned` if BirdNET score $< 0.50$) | `single_model_support` |
| `R6` | `rule_single_model_support` | Only one model has high confidence; the other has no detection | Conditional based on strict single-model threshold ($> 0.70$) | `single_model_support` |
| `R7` | `rule_neither_detection` | Neither model detects any avian vocalization | `unassigned` (reason: `neither_model_detected_birds`) | `no_detection` |
| `R8` | `rule_inference_failure` | Audio decoding or inference runtime error | `unassigned` (reason: `inference_error`) | `inference_failed` |

### Acoustic Scene Semantics & Evidence Preservation
- `bird_activity_detected` (bool): Accepted bird detection meeting consensus or single-model thresholds.
- `environmental_noise_detected` (bool): Accepted environmental sound meeting confidence threshold ($\ge 0.40$).
- `has_bird_evidence` (bool): True if any model emitted bird candidate evidence, regardless of whether it was accepted into final classification.
- `acoustic_scene_type`: Categorical acoustic scene descriptor (`pure_bird`, `pure_environment`, `mixed_bird_environment`, `quiet_background`, `uninformative_noise`).
- **Evidence Preservation**: Low-confidence bird evidence never triggers demotion to `quiet_background`. If bird evidence is present, the scene remains classified according to candidate evidence, preserving uncertainty.

---

## 8. Quantitative Evaluation & Held-Out Test Protection

The evaluation module (`PipelineEvaluator` in `src/evaluation/evaluator.py`) produces `evaluation_report.json`:
- **Denominator Discipline & Population Integrity**:
  - Establishes the valid evaluation population explicitly:
    $$\text{valid\_processed\_intervals} = \text{total\_intervals} - \text{excluded\_insufficient\_audio\_intervals} - \text{inference\_failure\_intervals}$$
  - Intervals marked as `insufficient_audio` or `inference_failed` are strictly excluded from denominators and never counted as assigned or in `class_distribution`.
  - Enforces strict mathematical reconciliation:
    $$\text{assigned\_valid\_intervals} \le \text{valid\_processed\_intervals}$$
    $$\text{unassigned\_valid\_intervals} = \text{valid\_processed\_intervals} - \text{assigned\_valid\_intervals}$$
    $$\text{target\_assignment\_coverage} = \frac{\text{assigned\_valid\_intervals}}{\text{valid\_processed\_intervals}}$$
  - Deduplicates intervals by unique interval key (`comparison_id` or `recording_id:start-end`), ensuring multi-row annotations are counted exactly once.
- **Dynamic Threshold Provenance**:
  - Thresholds are retrieved directly from the initialized `RuleEngine` via `get_effective_thresholds()`. Canonical threshold keys (`agreement_target_threshold: 0.40`) are unified across configuration, engine, and evaluator, eliminating silent hardcoded discrepancies.
- **Git Provenance & Working-Tree Cleanliness**:
  - Evaluator captures full git provenance: `code_commit`, `git_branch`, `git_working_tree_clean`, and `dirty_files`.
- **Held-Out Test Protection & Provenance**:
  - The evaluator cannot establish negative historical facts from run artifacts alone; it reports:
    - `"status": "strictly_protected"`
    - `"rules_or_thresholds_tuned_on_held_out_test": "not_verifiable_from_run_artifacts"`
    - `"historical_tuning_verification": "not_verifiable_from_run_artifacts"`
  - Continues strict enforcement prohibiting threshold tuning or rule adjustments against `held_out_test`.

---

## 9. Comprehensive Validation Checks

The validator (`PipelineValidator` in `src/validation/validator.py`) runs 6 automated integrity audits:
1. **Schema & Types**: Required columns present and properly typed across all CSV artifacts.
2. **Taxonomy Integrity**: 100% adherence to 5 valid target taxonomy classes.
3. **Timestamp Validity**: Non-negative, chronologically ordered, and bounded by recording duration ($0 \le t_{\text{start}} < t_{\text{end}} \le \text{duration}$).
4. **Per-Window Audio & Sample Quality**: Inspects per-window `real_samples`, `padding_samples`, `window_real_duration_sec`, `valid_audio_fraction`, and `status`.
   - Exact integer conservation check: $\text{real\_samples} + \text{padding\_samples} == 48,000$.
   - Strict floating-point tolerance ($10^{-4}$): $|\text{valid\_audio\_fraction} - (\text{real\_samples} / 48000)| \le 10^{-4}$ and $|\text{window\_real\_duration\_sec} - (\text{real\_samples} / 32000)| \le 10^{-4}$.
   - Rejects windows with $< 0.50$s real audio marked `status = "ok"`.
   - Confirms windows with $< 0.50$s marked `status = "insufficient_audio"` pass validation.
5. **Temporal Intersection Integrity**: Verifies zero-duration intervals are rejected and empty intersections have $\text{IoU} = 0.0$.
6. **Cross-Stage Consistency**: Verifies interval consistency between comparison outputs and final annotations.

---

## 10. CLI Usage Guide

The master CLI is located at `annotation_pipeline/scripts/run_pipeline.py`.

### 1. Inspect Models & Configuration
```bash
python annotation_pipeline/scripts/run_pipeline.py inspect-model
```

### 2. Run Comprehensive Unit Tests (105 Tests)
```bash
python -m unittest discover -s annotation_pipeline/tests -p "test_*.py"
```

### 3. Run Stratified Representative Pilot Workflow (Phase 2.8)
```bash
python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2_8 --count-per-group 3
```

### 4. Resume or Idempotent Cached Verification
```bash
python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2_8 --count-per-group 3 --resume
```

### 5. Run Independent Evaluation
```bash
python annotation_pipeline/scripts/run_pipeline.py evaluate --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

### 6. Generate Run Reports
```bash
python annotation_pipeline/scripts/run_pipeline.py report --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

### 7. Run Independent Pilot Audit Tool
```bash
python tools/audit_pilot_phase2_8.py --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

---

## 11. Deliverable Files Specification

Each run directory contains complete output artifacts:
1. `inventory/inventory.csv`: Complete recording list with validated `effective_duration_sec` and `model_exposure` tags.
2. `birdnet/birdnet_predictions.csv`: BirdNET detections with timestamps, species names, raw scores, and target mappings.
3. `rwandan/rwandan_model_predictions.csv`: 1.5s windows with all 8 raw probabilities, `real_samples`, `padding_samples`, `window_real_duration_sec`, `valid_audio_fraction`, winning class, and execution timing.
4. `comparison/model_comparison.csv`: Temporally aligned window pairs with intersection duration, IoU, shorter-window coverage, candidate bird evidence, and agreement status.
5. `final/automated_annotations.csv`: Final machine-annotated segments with assigned classes, acoustic scene types, independent bird/environmental flags, supporting rules, and explicit unassigned rationales.
6. `final/validation_report.json`: Automated validation checking taxonomy compliance, timestamp bounds, per-window sample consistency, and schema integrity.
7. `final/evaluation_report.json`: Quantitative coverage, abstention rates, stratified metrics, held-out test provenance snapshot, and ground-truth assessments.
8. `final/performance_benchmark.json`: Total runtime, CPU usage, peak RAM, and throughput (recordings/hour).
9. `final/pipeline_run_summary.json`: Quantitative summary metrics.
10. `final/pipeline_run_report.md`: Formatted Markdown report detailing run results.
