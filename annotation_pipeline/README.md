# Dual-Model Audio Annotation Pipeline (Phase 2.3)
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
| 4 | `non_target_bird` | All other avian species | Chubbs cisticola, Common Waxbill, White-browed Robin-chat, Yellow-fronted Canary, etc. |
| 5 | `environment_sounds` | Recognized positive non-avian acoustic events | Recognized positive non-avian biophony (amphibians, insects, mammals) and 9 supported active anthropogenic/domestic events (Engine, Dog, Siren, Power tools, Fireworks, Gun, Human vocal, Human non-vocal, Human whistle) |

### Strict Classification Invariants
- **No Class Conflation**: Metadata flags like `present`, `absent`, or `uncertain` are **never** used as model classes.
- **Processing Status as Metadata**: Statuses such as `agreement`, `disagreement`, `no_detection`, and `inference_failed` are stored as metadata attributes, not class targets.
- **Rwandan `Other` Category**: The Rwandan model's `Other` class is a mixed background category that includes both non-target birds and environmental sounds. It is **never** automatically mapped to `environment_sounds` or `non_target_bird`.
- **BirdNET 11 Non-Event Classes Split**:
  - **Auxiliary Training Classes (2 classes)**: `Noise_Noise` (index 3927, code `nocall`) and `Environmental_Environmental` (index 2152, code `envrnm`) are auxiliary background training tokens, **not** active model detectors for wind, rain, or thunder. They map to empty string `""` (unassigned/non-event) and never to `environment_sounds` or `non_target_bird`.
  - **Supported Active Non-Events (9 classes)**: `Dog_Dog` (1949), `Engine_Engine` (2143), `Fireworks_Fireworks` (2325), `Gun_Gun` (2609), `Human non-vocal` (2818), `Human vocal` (2819), `Human whistle` (2820), `Power tools` (4862), and `Siren` (5560) represent recognized positive sound events and map to `environment_sounds`.
- **Environment Sounds Decision Logic**:
  - Positive environmental detections with confidence $\ge 0.40$ in pure environmental scenes are assigned to `environment_sounds` (`RULE_POSITIVE_ENVIRONMENT_ASSIGNED`).
  - Environmental detections below threshold ($< 0.40$) remain unassigned (`RULE_ENVIRONMENT_BELOW_CONFIDENCE`).
  - Silence, `no_detection`, auxiliary tokens, and unknown labels remain strictly unassigned (`RULE_NO_DETECTION`).
  - In mixed bird/environment scenes, bird activity is evaluated first and assigned as primary, while environmental condition metadata is preserved.
- **Avian Name Protection**: Birds with animal or environmental substrings in their names (e.g., Rain Quail, Squirrel Cuckoo, Cricket Longtail, Green Catbird, Frogmouth) are protected and mapped to `non_target_bird`.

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
│   │   │   └── manifest_loader.py        # Authoritative dataset manifest ingestion & exposure tagging
│   │   ├── birdnet/
│   │   │   └── birdnet_adapter.py        # BirdNET-Analyzer wrapper & explicit no-detection generator
│   │   ├── rwandan/
│   │   │   └── rwandan_adapter.py        # IPC streaming adapter for the Rwandan C++ runner
│   │   ├── comparison/
│   │   │   ├── time_aligner.py           # Temporal intersection, IoU & shorter-window coverage
│   │   │   └── model_comparator.py       # Pairwise window comparison & agreement classifier
│   │   ├── annotation/
│   │   │   └── rule_engine.py            # Configuration-driven consensus annotation engine (8 rules)
│   │   ├── evaluation/
│   │   │   └── evaluator.py              # Stratified coverage, abstention, and ground truth evaluator
│   │   ├── validation/
│   │   │   └── validator.py              # Schema, timestamp, taxonomy, and integrity verifier
│   │   └── reporting/
│   │       └── report_generator.py       # JSON metrics & Markdown summary report generator
│   ├── tests/                            # Comprehensive unit test suite (27 tests)
│   │   ├── test_taxonomy.py
│   │   ├── test_time_aligner.py
│   │   ├── test_rule_engine.py
│   │   ├── test_rwandan_adapter.py
│   │   ├── test_edge_impulse_verification.py
│   │   └── test_evaluator.py
│   └── runs/                             # Execution runs with full provenance
│       └── run_pilot_phase2/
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
│           │   └── pipeline_run_report.md
│           └── logs/pipeline.log
└── models/
    └── rwandan_farmmonitoring/
        ├── model-export-float32/         # Edge Impulse C++ SDK and float32 weights
        └── standalone-runner/
            ├── build/app.exe             # Compiled standalone C++ inference executable
            ├── Makefile                  # Build script with Windows response-file support
            └── source/main.cpp           # IPC binary-stream runner (original preserved at main.cpp.original)
```

---

## 3. Rwandan Edge Impulse Model Verification & Scaling

### Model Specifications
- **Project**: `FarmMonitoring_2024_Cloned` (Project ID: `1165018`, Deployment: `v9`)
- **Format**: Float32 (`quantized = 0`)
- **Input Dimensions**: 32,000 Hz, mono, 48,000 samples (1.5 seconds)
- **Built-in DSP**: Mel-Frequency Energy (MFE)
  - Frame length: 20 ms (640 samples)
  - Frame stride: 10 ms (320 samples)
  - Mel filters: 40
  - FFT length: 512
  - Noise floor: -52 dB
- **Classifier Output Classes (8 classes in exact order)**:
  `0: Bulbul`, `1: Chubbs_cis`, `2: ComWaxbill`, `3: Other`, `4: RedBilledQuelea`, `5: VillageWeaver`, `6: WBRchat`, `7: Yellow-fronted Canary`

### Verification of the 16-Bit PCM Scaling Factor (`32768.0`)
- **Root Cause Analysis**: Edge Impulse audio DSP (`extract_mfe_features`) is designed for signed 16-bit integer PCM amplitudes `[-32768, 32767]`. In `speechpy/processing.hpp` (`mfe_normalization`), the energy is computed as $10 \log_{10}(\text{energy}) + 52$. When standard audio loaders return normalized floats in `[-1.0, 1.0]`, the calculated energy is reduced by $20 \log_{10}(32768) \approx 90.3\text{ dB}$, falling far below the $-52\text{ dB}$ noise floor and collapsing all predictions to `Other: 1.000`.
- **Scaling & Clipping**: Scaling normalized floats by `32768.0` and clipping to `[-32768.0, 32767.0]` restores the expected dynamic range.
- **Numerical Equivalence Proof**: In automated test `test_edge_impulse_verification.py`, raw 8-class outputs were compared between:
  1. `app.exe --wav` (reading native 16-bit PCM integer samples directly from the WAV container)
  2. `RwandanAdapter` (loading float audio via soundfile, scaling by `32768.0`, clipping, and streaming binary float32 samples)
  - **Result**: Max absolute difference across all 8 classes is **0.00000000** (exact numerical match).

---

## 4. BirdNET-Analyzer Model Verification & Hardening

### Exact Model Weights Verification
- **Model File**: `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`
- **Model Version**: `2.4.0` (BirdNET Global 6K v2.4 FP32)
- **Model Size**: `51,726,412` bytes
- **SHA-256 Checksum**: `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c`
- **Execution**: CPU inference only, single-threaded per worker.

### Taxonomy Hardening
- **Non-Avian Prevention**: BirdNET includes non-avian sound classes (frogs, toads, crickets, katydids, mammals, dogs, engines, noise, sirens, human vocalizations). The adapter uses word-boundary matching to guarantee these never map to `non_target_bird`. They map to `environment_sounds`.
- **Avian Name Exceptions**: Birds whose English common names contain non-avian keywords (e.g. `Rain Quail`, `Squirrel Cuckoo`, `Cricket Longtail`, `Green Catbird`, `Tawny Frogmouth`) are explicitly protected and correctly mapped to `non_target_bird`.
- **Confidence Preservation**: Raw continuous BirdNET confidence scores (`0.0` to `1.0`) are preserved without calibration distortion.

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

## 6. Temporal Alignment & Multi-Candidate Matching

Because BirdNET uses **3.0-second** windows and the Rwandan model uses **1.5-second** windows:
1. **Intersection Calculation**:
   $$\text{overlap\_start} = \max(t_{1,\text{start}}, t_{2,\text{start}}), \quad \text{overlap\_end} = \min(t_{1,\text{end}}, t_{2,\text{end}})$$
2. **Intersection-over-Union (IoU)**:
   $$\text{IoU} = \frac{\max(0, \text{overlap\_end} - \text{overlap\_start})}{\max(t_{1,\text{end}}, t_{2,\text{end}}) - \min(t_{1,\text{start}}, t_{2,\text{start}})}$$
3. **Shorter-Window Coverage**:
   $$\text{Coverage}_{\text{shorter}} = \frac{\max(0, \text{overlap\_end} - \text{overlap\_start})}{\min(d_1, d_2)}$$
   For a 1.5s window fully contained in a 3.0s window, coverage is exactly $1.0$ (100%), and IoU is $0.50$.
4. **Deduplication Strategy**: When multiple candidate detections overlap a Rwandan window:
   - Priority 1: Candidate whose mapped target class agrees with the Rwandan prediction.
   - Priority 2: Highest-confidence candidate in the overlapping window.
   - Detections are **never duplicated** across multiple comparison rows for the same acoustic window.

---

## 7. Rule-Based Annotation Engine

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

---

## 8. Quantitative Evaluation & Ground-Truth Handling

The evaluation module (`PipelineEvaluator` in `src/evaluation/evaluator.py`) produces `evaluation_report.json`:
- **Overall Coverage & Abstention**:
  $$\text{Coverage} = \frac{N_{\text{assigned}}}{N_{\text{total}}}, \quad \text{Abstention Rate} = \frac{N_{\text{unassigned}}}{N_{\text{total}}}$$
- **Stratified Exposure Reporting**: Evaluates coverage and class distributions independently for `in_sample`, `held_out_test`, and `external`.
- **Ground Truth Assessment**:
  - The corpus currently lacks independently verified, human-annotated 1.5-second segment labels.
  - Aviary metadata (BioDCASE) and crowd-sourced labels (Xeno-canto) are recording-level metadata and cannot be treated as verified ground truth.
  - **Explicit Declaration**: When segment-level verified ground truth is absent, the system explicitly reports that formal test accuracy cannot yet be definitively established, preventing false claims of model validation.
  - **Strict Test Set Protection**: Verifies that the official Rwandan testing set (`held_out_test`) was never used for tuning thresholds or fitting decision rules.

---

## 9. CLI Usage Guide

The master CLI is located at `annotation_pipeline/scripts/run_pipeline.py`.

### 1. Inspect Models
```bash
python annotation_pipeline/scripts/run_pipeline.py inspect-model
```

### 2. Run Comprehensive Unit Tests (46 Tests)
```bash
python -m unittest discover -s annotation_pipeline/tests -p "test_*.py"
```

### 3. Run Stratified 21-Recording Pilot Workflow (Phase 2.3)
```bash
python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2_3 --count-per-group 3
```

### 4. Resume or Idempotent Cached Verification
```bash
python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2_3 --count-per-group 3 --resume
```

### 5. Run Independent Evaluation
```bash
python annotation_pipeline/scripts/run_pipeline.py evaluate --run-dir annotation_pipeline/runs/run_pilot_phase2_3
```

### 6. Generate Run Reports
```bash
python annotation_pipeline/scripts/run_pipeline.py report --run-dir annotation_pipeline/runs/run_pilot_phase2_3
```

---

## 10. Deliverable Files Specification

Each run directory contains complete output artifacts:
1. `inventory/inventory.csv`: Complete recording list with validated `effective_duration_sec` and `model_exposure` tags.
2. `birdnet/birdnet_predictions.csv`: BirdNET detections with timestamps, species names, raw scores, and target mappings.
3. `rwandan/rwandan_model_predictions.csv`: 1.5s windows with all 8 raw probabilities, winning class, and execution timing.
4. `comparison/model_comparison.csv`: Temporally aligned window pairs with intersection duration, IoU, shorter-window coverage, and agreement status.
5. `final/automated_annotations.csv`: Final machine-annotated segments with assigned classes, supporting rules, and explicit unassigned rationales.
6. `final/validation_report.json`: Automated validation checking taxonomy compliance, timestamp bounds, and schema integrity.
7. `final/evaluation_report.json`: Quantitative coverage, abstention rates, stratified metrics, and ground-truth assessments.
8. `final/performance_benchmark.json`: Total runtime, CPU usage, peak RAM, and throughput (recordings/hour).
9. `final/pipeline_run_summary.json`: Quantitative summary metrics.
10. `final/pipeline_run_report.md`: Formatted Markdown report detailing run results.
