# BioCASE Audio Annotation Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![BirdNET-Analyzer v2.4](https://img.shields.io/badge/BirdNET--Analyzer-v2.4-brightgreen.svg)](https://github.com/kahst/BirdNET-Analyzer)
[![Edge Impulse v9](https://img.shields.io/badge/Edge%20Impulse-v9%20(float32)-orange.svg)](https://edgeimpulse.com/)

A reproducible, high-throughput, offline audio annotation and consensus pipeline engineered for bioacoustic monitoring and agricultural pest detection. The pipeline provides dual-model consensus inference for focal bird pest species—specifically **Red-billed Quelea** (*Quelea quelea*), **Village Weaver** (*Ploceus cucullatus*), and **Common Bulbul** (*Pycnonotus barbatus*)—while strictly distinguishing non-target avifauna and environmental soundscapes.

The pipeline combines predictions from two independent machine learning systems:
1. **BirdNET-Analyzer (v2.4.0)**: Deep bioacoustic foundation model spanning 6,522 global acoustic classes (6,511 avian species + 11 environmental/non-avian classes).
2. **Rwandan FarmMonitoring Model (Edge Impulse v9, float32)**: Specialized edge classifier featuring custom Mel-Frequency Energy (MFE) DSP running on 32 kHz mono audio.

---

## Table of Contents

- [1. Target Taxonomy & Invariants](#1-target-taxonomy--invariants)
- [2. System Architecture](#2-system-architecture)
- [3. Pipeline Stages](#3-pipeline-stages)
- [4. Model Specifications & DSP Scaling](#4-model-specifications--dsp-scaling)
- [5. Repository Directory Structure](#5-repository-directory-structure)
- [6. Installation & Prerequisites](#6-installation--prerequisites)
- [7. Rwandan C++ Runner Compilation](#7-rwandan-c-runner-compilation)
- [8. Command-Line Interface (CLI) Usage](#8-command-line-interface-cli-usage)
- [9. Test Suite & Verification](#9-test-suite--verification)
- [10. Technical Reports & Provenance](#10-technical-reports--provenance)
- [11. Repository Policy & Excluded Artifacts](#11-repository-policy--excluded-artifacts)

---

## 1. Target Taxonomy & Invariants

The pipeline maps all detections and recording segments into a canonical **5-class target taxonomy**:

| Class ID | Target Class Name | Scientific / Description | Included Sources / Species |
| :---: | :--- | :--- | :--- |
| **1** | `red_billed_quelea` | *Quelea quelea* | Primary agricultural pest target |
| **2** | `village_weaver` | *Ploceus cucullatus* | Major agricultural pest target |
| **3** | `common_bulbul` | *Pycnonotus barbatus* | Co-occurring agricultural frugivore/pest target |
| **4** | `non_target_bird` | All other avian species | Chubb's Cisticola, Common Waxbill, White-browed Robin-Chat, Yellow-fronted Canary, European Bee-eater, Blue-cheeked Bee-eater, and all genuine *Aves* |
| **5** | `environment_sounds` | Recognized positive non-avian acoustic events | 90 verified Macaulay non-avian taxa (amphibians, insects, mammals in BirdNET 2024E) and 9 supported active anthropogenic/domestic sound events |

### Strict Classification Invariants

- **No Status Conflation**: Operational flags such as `agreement`, `disagreement`, `single_model_support`, `no_detection`, `insufficient_audio`, and `inference_failed` are stored strictly as **metadata attributes**, never as target class labels.
- **Rwandan `Other` Background Class**: The Rwandan Edge Impulse model's `Other` class is a mixed background category encompassing both non-target birds and background noise. It is **never** automatically mapped to `environment_sounds` or `non_target_bird`.
- **Bee-Eater & Avian Protection**: All Bee-eater species (*Merops apiaster*, *Merops persicus*, *Merops orientalis*, etc.) and all known avian species map to `non_target_bird` unless they are explicitly among the three focal target species.
- **BirdNET Explicit Whitelist & Non-Avian Handling**:
  - **Auxiliary Training Classes (2 classes)**: `Noise_Noise` (index 3927, code `nocall`) and `Environmental_Environmental` (index 2152, code `envrnm`) are auxiliary background training tokens. They map to empty string `""` (unassigned/non-event) and never to `environment_sounds` or `non_target_bird`.
  - **Supported Active Non-Events (9 classes)**: `Dog_Dog` (1949), `Engine_Engine` (2143), `Fireworks_Fireworks` (2325), `Gun_Gun` (2609), `Human non-vocal` (2818), `Human vocal` (2819), `Human whistle` (2820), `Power tools` (4862), and `Siren` (5560) represent recognized positive acoustic events and map to `environment_sounds`.
  - **Verified Macaulay Non-Avian Taxa (90 classes)**: Exact mappings for verified non-avian animal vocalizations in BirdNET V2.4 (prefixed with `t-` in `eBird_taxonomy_codes_2024E.json`, e.g., Gray Wolf, American Bullfrog, Katydid) map to `environment_sounds`.
  - **No Substring/Keyword Matching**: Broad keyword regex matching has been eliminated. Unsupported animal vocalizations and synthetic labels remain unassigned (`""`, `False`) rather than being incorrectly categorized as environmental noise.
  - **Avian Name Keyword Protection**: Birds with animal or environmental substrings in their English common names (e.g., *Rain Quail*, *Bee Hummingbird*, *Cricket Longtail*, *Green Catbird*, *Tawny Frogmouth*) are explicitly protected and mapped to `non_target_bird`.
- **Environment Sound Decision Logic**:
  - Positive environmental detections with confidence $\ge 0.40$ in purely environmental scenes are assigned to `environment_sounds` (`RULE_POSITIVE_ENVIRONMENT_ASSIGNED`).
  - Environmental detections below threshold ($< 0.40$) remain unassigned (`RULE_ENVIRONMENT_BELOW_CONFIDENCE`).
  - Silence, uninformative noise, auxiliary tokens, and unassigned labels remain strictly unassigned (`RULE_NO_DETECTION`).
  - In mixed bird/environment scenes, bird activity takes precedence as the primary class, while environmental metadata is preserved.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Audio Recording Manifest (master_dataset_manifest)"] --> B["1. Manifest Ingestion & Duration Standardization"]
    B --> C["Audio Windowing & Bounded Preprocessing"]
    
    C --> D1["BirdNET-Analyzer Adapter<br/>(3.0s Windows, 48 kHz, CPU Inference)"]
    C --> D2["Rwandan Standalone C++ Runner<br/>(1.5s Windows, 32 kHz, 16-bit PCM Scaling)"]
    
    D1 --> E1["BirdNET Predictions CSV"]
    D2 --> E2["Rwandan Predictions CSV<br/>(Real Samples, Padding, Durations)"]
    
    E1 --> F["Temporal Alignment & IoU Aligner<br/>(Bounded Intersections, Zero-Overlap Guard)"]
    E2 --> F
    
    F --> G["Model Comparator<br/>(Pairwise Window Concordance & Evidence Retention)"]
    G --> H["Rule-Based Annotation Engine<br/>(8 Deterministic Rules R1-R8)"]
    
    H --> I["Automated Annotations CSV<br/>(Scene Types, Independent Bird & Noise Flags)"]
    I --> J["Pipeline Validator<br/>(6 Audits: Schema, Timestamps, Per-Window Samples, Taxonomy)"]
    I --> K["Stratified Evaluator<br/>(Valid-Processed Denominator, Held-Out Provenance)"]
    I --> L["Report Generator<br/>(Markdown & JSON Reports)"]
```

---

## 3. Pipeline Stages

1. **Manifest Ingestion (`src/inventory/manifest_loader.py`)**:
   - Reads dataset manifests with validated `effective_duration_sec`.
   - Normalizes minor sub-millisecond container jitter around 3.0s nominal duration using a shared constant `NOMINAL_DURATION_TOLERANCE_SEC: float = 0.005` (5.0 ms).
   - Enforces strict `model_exposure` tags:
     - `in_sample`: Rwandan training recordings (992 files).
     - `held_out_test`: Official Rwandan held-out evaluation test set (245 files) — **strictly protected**, never used for threshold calibration or rule tuning.
     - `external`: Independent recordings (545 Xeno-canto, 869 negative control non-target birds, 200 BioDCASE aviary recordings).

2. **BirdNET Inference Adapter (`src/birdnet/birdnet_adapter.py`)**:
   - Sliding 3.0-second analysis windows with CPU execution.
   - Deterministic single-threaded CPU control to ensure reproducible results.
   - Exact whitelist taxonomy matching for 90 verified Macaulay non-avian taxa and 9 anthropogenic classes.
   - Generates explicit `no_detection` records for silent or sub-threshold intervals.

3. **Rwandan Edge Impulse Adapter (`src/rwandan/rwandan_adapter.py`)**:
   - Bounded audio slicing: `effective_sample_boundary = min(decoded_samples, manifest_max_samples)`. Samples beyond manifest effective duration are never passed to inference.
   - A 3.0-second recording generates exactly two 1.5-second windows (48,000 samples @ 32 kHz), eliminating artificial tail windows.
   - Tracks per-window `real_samples`, `padding_samples`, `valid_audio_fraction`, and `window_real_duration_sec`.
   - Minimum usable-audio policy: Incomplete final windows with $< 0.50$s (16,000 samples) of real audio are explicitly marked `status = "insufficient_audio"` and rejected from model inference.
   - Streams 1.5-second audio windows into the standalone C++ binary (`app.exe`) over high-throughput stdin/stdout IPC pipes.
   - Scales float32 samples by `32768.0` and clips to $[-32768.0, 32767.0]$ to match signed 16-bit PCM expected by Edge Impulse MFE DSP.

4. **Temporal Alignment & Comparison (`src/comparison/time_aligner.py` & `src/comparison/model_comparator.py`)**:
   - Calculates temporal overlap between 3.0s BirdNET windows and 1.5s Rwandan windows using actual bounded audio time boundaries:
     $$\text{overlap} = \max(0, \min(t_{1,\text{end}}, t_{2,\text{end}}) - \max(t_{1,\text{start}}, t_{2,\text{start}}))$$
     $$\text{IoU} = \frac{\text{overlap}}{\max(t_{1,\text{end}}, t_{2,\text{end}}) - \min(t_{1,\text{start}}, t_{2,\text{start}})}$$
   - Rejects zero-duration intervals and returns $\text{IoU} = 0.0$ for empty intersections.
   - Excludes insufficient-audio windows from model agreement statistics.

5. **Consensus Rule Engine (`src/annotation/rule_engine.py`)**:
   - Evaluates window pairs using 8 deterministic rules:
     - `R1 (rule_both_target_agree)`: Both models detect the same target species $\ge$ agreement threshold $\rightarrow$ Assigned target class (`agreement`).
     - `R2 (rule_both_nontarget_agree)`: Both models identify non-target bird $\rightarrow$ Assigned `non_target_bird` (`agreement`).
     - `R3 (rule_target_disagreement)`: Conflicting target species $\rightarrow$ `unassigned` (`disagreement`).
     - `R4 (rule_target_vs_nontarget_disagreement)`: Target vs non-target conflict $\rightarrow$ `unassigned` (`disagreement`).
     - `R5 (rule_bird_vs_mixed_other)`: Target bird vs Rwandan `Other` $\rightarrow$ Conditional based on BirdNET confidence.
     - `R6 (rule_single_model_support)`: High confidence in one model, silence in the other $\rightarrow$ Conditional on strict single-model threshold ($> 0.70$).
     - `R7 (rule_neither_detection)`: Neither model detects bird activity $\rightarrow$ `unassigned` (`no_detection`).
     - `R8 (rule_inference_failure)`: Audio decoding or process failure $\rightarrow$ `unassigned` (`inference_failed`).
   - Distinguishes raw candidate evidence from accepted detections. Preserves low-confidence bird candidates without demoting scenes to `quiet_background`.
   - Maintains `bird_activity_detected` and `environmental_noise_detected` as independent acoustic signals.

6. **Validation & Auditing (`src/validation/validator.py`)**:
   - 6 automated validation audits: schema integrity, taxonomy compliance, timestamp bounds, per-window audio duration and sample consistency ($\text{real\_samples} + \text{padding\_samples} == 48,000$, float tolerances $\le 10^{-4}$), temporal intersection integrity, and cross-stage consistency.
   - Rejects windows containing $< 0.50$s of real audio if classified as successfully inferred.

7. **Stratified Evaluation (`src/evaluation/evaluator.py`)**:
   - Computes coverage and abstention over the valid evaluation population:
     $$\text{valid\_processed\_intervals} = \text{total\_intervals} - \text{excluded\_insufficient\_audio\_intervals} - \text{inference\_failure\_intervals}$$
   - Enforces mathematical consistency: $\text{assigned} \le \text{valid}$, $\text{assigned} + \text{unassigned} == \text{valid}$, $\text{coverage} = \text{assigned} / \text{valid}$. Excluded intervals never inflate assigned counts or appear in class distributions. Multi-row annotations per interval are deduplicated.
   - Retrieves canonical operating thresholds dynamically from initialized `RuleEngine` (`agreement_target_threshold: 0.40`), eliminating provenance discrepancies.
   - Captures complete git provenance: commit hash, active branch, and working-tree cleanliness.
   - Generates independent metrics stratified across `in_sample`, `held_out_test`, and `external` splits.
   - Reports held-out test protection status with provenance (`run_identifier`, `code_commit`, `threshold_values`, and `configuration_snapshot`). Evaluator records `rules_or_thresholds_tuned_on_held_out_test: "not_verifiable_from_run_artifacts"`, maintaining strict policy enforcement.

---

## 4. Model Specifications & DSP Scaling

### Rwandan Edge Impulse Model (v9, Float32)

- **Project ID**: `1165018` (`FarmMonitoring_2024_Cloned`)
- **Model Format**: Non-quantized float32 (`quantized = 0`)
- **Input Parameters**: 32,000 Hz, mono, 48,000 samples (1.5 seconds)
- **Mel-Frequency Energy (MFE) DSP**:
  - Frame length: 20 ms (640 samples)
  - Frame stride: 10 ms (320 samples)
  - Mel filters: 40 | FFT length: 512 | Noise floor: -52 dB
- **Native Classes (8 classes in order)**:
  `0: Bulbul`, `1: Chubbs_cis`, `2: ComWaxbill`, `3: Other`, `4: RedBilledQuelea`, `5: VillageWeaver`, `6: WBRchat`, `7: Yellow-fronted Canary`

#### Mathematical Proof of the 16-Bit PCM Scaling Factor (`32768.0`)

The Edge Impulse audio DSP pipeline (`extract_mfe_features`) is designed for signed 16-bit integer PCM values $[-32768, 32767]$. In `speechpy/processing.hpp` (`mfe_normalization`), energy is calculated as:
$$\text{Energy}_{\text{dB}} = 10 \log_{10}(\text{energy}) + 52$$

When standard Python audio libraries (e.g., `soundfile`, `librosa`) load audio as normalized floating-point values in $[-1.0, 1.0]$, the energy calculation drops by:
$$20 \log_{10}(32768) \approx 90.31\text{ dB}$$

This falls far below the $-52\text{ dB}$ noise floor threshold, collapsing all predictions to `Other: 1.0000`.

Multiplying floating-point samples by `32768.0` and clipping to $[-32768.0, 32767.0]$ perfectly restores the required dynamic range. In automated tests (`test_edge_impulse_verification.py`), output probabilities between native 16-bit PCM WAV mode and scaled streaming mode exhibit an exact numerical difference of **0.00000000**.

### BirdNET-Analyzer Model (v2.4.0)

- **Model Checkpoint**: `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`
- **Model Size**: 51,726,412 bytes
- **SHA-256 Checksum**: `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c`
- **Output Classes**: 6,522 classes (via `BirdNET_GLOBAL_6K_V2.4_Labels.txt`)
- **Confidence Output**: Uncalibrated sigmoid output (pseudo-probability $[0.0, 1.0]$) sensitive to background noise and SNR.

---

## 5. Repository Directory Structure

```
biocase-audio-annotation-pipeline/
├── .gitignore                                # Excludes audio, weights, runs, caches, and manifests
├── requirements.txt                          # Python dependency specifications
├── README.md                                 # Master architecture and technical documentation
├── 04_build_dataset_manifest.py              # Authoritative audio inventory manifest builder
├── phase2_verification_report.md             # Phase 2.0 verification and scaling fix report
├── phase2_1_verification_report.md           # Phase 2.1 idempotent caching and resume report
├── phase2_2_final_verification_report.md     # Phase 2.2 final architecture and rule validation
├── phase2_3_dataset_readiness_report.md      # Phase 2.3 taxonomy hardening and pilot verification
├── phase2_4_final_acceptance_report.md       # Phase 2.4 acceptance, batching and environmental tests
├── phase2_5_preproduction_report.md          # Phase 2.5 preproduction verification and fusion
├── phase2_7_code_review_hardening_report.md  # Phase 2.7 code review and audit hardening report
├── annotation_pipeline/
│   ├── README.md                             # Pipeline-specific technical guide
│   ├── config/
│   │   ├── pipeline_config.json              # Operational thresholds, windowing, and runtime params
│   │   └── taxonomy_config.json              # 5-class taxonomy, label mappings, and class schemas
│   ├── scripts/
│   │   └── run_pipeline.py                   # Central CLI orchestrator and entry point
│   ├── src/
│   │   ├── __init__.py
│   │   ├── annotation/
│   │   │   ├── __init__.py
│   │   │   └── rule_engine.py                # 8-rule consensus annotation engine
│   │   ├── birdnet/
│   │   │   ├── __init__.py
│   │   │   └── birdnet_adapter.py            # BirdNET-Analyzer wrapper & no-detection generator
│   │   ├── comparison/
│   │   │   ├── __init__.py
│   │   │   ├── model_comparator.py           # Pairwise window comparison & agreement classifier
│   │   │   └── time_aligner.py               # Temporal intersection, IoU & coverage calculation
│   │   ├── evaluation/
│   │   │   ├── __init__.py
│   │   │   └── evaluator.py                  # Stratified coverage, abstention & exposure metrics
│   │   ├── inventory/
│   │   │   ├── __init__.py
│   │   │   └── manifest_loader.py            # Dataset manifest loader & model exposure tagger
│   │   ├── reporting/
│   │   │   ├── __init__.py
│   │   │   └── report_generator.py           # Markdown summary & JSON metric report generator
│   │   ├── rwandan/
│   │   │   ├── __init__.py
│   │   │   └── rwandan_adapter.py            # IPC streaming adapter for Rwandan C++ runner
│   │   └── validation/
│   │       ├── __init__.py
│   │       └── validator.py                  # Schema, timestamp, and taxonomy integrity verifier
│   └── tests/                                # Comprehensive test suite (105 unit & integration tests)
│       ├── test_audit_script.py
│       ├── test_birdnet_adapter.py
│       ├── test_edge_impulse_verification.py
│       ├── test_evaluator.py
│       ├── test_mixed_acoustic_scenes.py
│       ├── test_pipeline_integration.py
│       ├── test_rule_engine.py
│       ├── test_rwandan_adapter.py
│       ├── test_source_aware_fusion.py
│       ├── test_taxonomy.py
│       ├── test_time_aligner.py
│       ├── test_validator.py
│       └── fixtures/                         # Environmental sound fixture scripts and benchmarks
│           ├── download_fixtures.py
│           ├── validate_environmental_sounds.py
│           └── environmental_results/
│               └── environmental_validation_report.json
├── models/
│   └── rwandan_farmmonitoring/
│       └── standalone-runner/
│           ├── Makefile                      # C++ build file with Windows response file support
│           ├── build.bat                     # Windows MinGW-W64 build script
│           ├── build.sh                      # POSIX Linux/macOS build script
│           ├── README.md                     # Runner documentation
│           ├── LICENSE                       # Runner license
│           └── source/
│               ├── main.cpp                  # Custom IPC binary streaming inference runner
│               └── main.cpp.original         # Original Edge Impulse reference runner
└── tools/
    ├── audit_pilot_phase2_8.py               # Standalone pilot audit tool verifying 8 core integrity assertions
    ├── benchmark_birdnet_threads.py          # Benchmark BirdNET thread and batch configurations
    ├── compare_pilot_predictions.py          # Prediction concordance and numerical verification
    └── validate_environmental_mixtures.py    # Multi-SNR synthetic mixture validation tool
```

---

## 6. Installation & Prerequisites

### System Requirements

- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS 12+
- **Python**: 3.10, 3.11, 3.12, 3.13, or 3.14
- **C++ Compiler**: GCC / MinGW-W64 (`g++` supporting C++11) or Clang (required for compiling the Rwandan runner)

### Step 1: Clone Repository

```bash
git clone https://github.com/Estifanos58/biocase-audio-annotation-pipeline.git
cd biocase-audio-annotation-pipeline
```

### Step 2: Install Python Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 7. Rwandan C++ Runner Compilation

The Rwandan Edge Impulse inference adapter connects to a compiled standalone C++ executable via binary streaming IPC.

### On Windows (MinGW-W64)

Ensure `g++` and `mingw32-make` (or `make`) are on your `PATH`:

```cmd
cd models/rwandan_farmmonitoring/standalone-runner
build.bat
```

Alternatively, run make directly:
```cmd
cd models/rwandan_farmmonitoring/standalone-runner
mingw32-make -j4
```

### On Linux / macOS

```bash
cd models/rwandan_farmmonitoring/standalone-runner
make -j4
```

The compiled binary will be placed at `models/rwandan_farmmonitoring/standalone-runner/build/app.exe` (or `app` on Unix).

---

## 8. Command-Line Interface (CLI) Usage

The master pipeline CLI is located at `annotation_pipeline/scripts/run_pipeline.py`.

### 1. Inspect Models & Configuration

Displays model metadata, taxonomy mappings, audio window sizes, and operational parameters:

```bash
python annotation_pipeline/scripts/run_pipeline.py inspect-model
```

### 2. Run Comprehensive Unit & Integration Tests

Executes all 105 automated unit and integration tests:

```bash
python -m unittest discover -s annotation_pipeline/tests -p "test_*.py"
```

### 3. Run Stratified Pilot Workflow (Phase 2.8)

Runs an end-to-end pilot workflow on a representative subset of recordings:

```bash
python annotation_pipeline/scripts/run_pipeline.py pilot \
    --run-dir annotation_pipeline/runs/run_pilot_phase2_8 \
    --count-per-group 3
```

### 4. Resume an Interrupted Run

Idempotently skips already computed predictions and resumes remaining pipeline stages:

```bash
python annotation_pipeline/scripts/run_pipeline.py pilot \
    --run-dir annotation_pipeline/runs/run_pilot_phase2_8 \
    --resume
```

### 5. Validate Output Annotations

Validates schemas, taxonomy classes, per-window audio duration, and timestamp constraints on an existing run directory:

```bash
python annotation_pipeline/scripts/run_pipeline.py validate \
    --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

### 6. Generate Quantitative Reports

Generates `pipeline_run_report.md` and `pipeline_run_summary.json` for a run:

```bash
python annotation_pipeline/scripts/run_pipeline.py report \
    --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

### 7. Run Independent Pilot Audit Tool

Audits pipeline run artifacts independently across 8 core integrity assertions:

```bash
python tools/audit_pilot_phase2_8.py \
    --run-dir annotation_pipeline/runs/run_pilot_phase2_8
```

### 8. Run Full Pipeline

Runs full pipeline execution over target recordings:

```bash
python annotation_pipeline/scripts/run_pipeline.py all \
    --run-dir annotation_pipeline/runs/production_run
```

---

## 9. Test Suite & Verification

The test suite in `annotation_pipeline/tests/` verifies every pipeline component independently across 105 automated tests:

| Test Module | Coverage Scope |
| :--- | :--- |
| `test_taxonomy.py` (19 tests) | Validates exact 5-class target taxonomy, ensures forbidden classes are rejected, verifies Bee-eaters (*Merops*) map to `non_target_bird`, tests 90 Macaulay non-avian taxa and 9 anthropogenic classes whitelist, verifies unsupported labels remain unassigned, and tests avian common name keyword protection. |
| `test_edge_impulse_verification.py` (2 tests) | Verifies `32768.0` scaling factor, MFE parameters, and exact numerical match between native 16-bit PCM WAV mode and streaming mode. |
| `test_rwandan_adapter.py` (11 tests) | Verifies bounded audio slicing, exact 2 windows for 3.0s audio, 5.0ms duration tolerance boundary tests, 0.50s minimum usable-audio policy, metadata extraction (`real_samples`, `padding_samples`, `window_real_duration_sec`, `valid_audio_fraction`), silent window inference, and boundary conditions (0.499s vs 0.50s). |
| `test_birdnet_adapter.py` (6 tests) | Verifies BirdNET adapter instantiation, confidence preservation, exact whitelist label mapping, and explicit no-detection generation. |
| `test_time_aligner.py` (9 tests) | Verifies asymmetric temporal window alignment (3.0s vs 1.5s), zero-duration interval rejection, actual boundary IoU calculation, empty intersection IoU = 0.0, and multi-candidate deduplication. |
| `test_rule_engine.py` (11 tests) | Tests all 8 consensus rules (`R1` through `R8`), agreement criteria, disagreement handling, unassigned rationales, scene classification, and candidate bird evidence preservation. |
| `test_source_aware_fusion.py` (6 tests) | Verifies provenance-aware consensus rules across distinct source collections and exposure groups. |
| `test_mixed_acoustic_scenes.py` (4 tests) | Validates multi-species and mixed biophony/anthropogenic acoustic scene resolution, environmental triage, and evidence retention. |
| `test_validator.py` (17 tests) | Audits all 6 validation checks: schema integrity, target taxonomy, timestamp bounds, per-window sample consistency (`real_samples + padding_samples == 48000`), float tolerances $\le 10^{-4}$, rejecting $< 0.50$s windows marked `ok`, passing $< 0.50$s windows marked `insufficient_audio`, cross-stage consistency, and graceful malformed timestamp validation. |
| `test_evaluator.py` (13 tests) | Tests coverage and abstention rate calculations over `valid_processed_intervals`, denominator exclusion of insufficient-audio and failures, interval deduplication, canonical threshold provenance, unavailable threshold reporting without hardcoded fallbacks, and held-out test provenance snapshot (`"not_verifiable_from_run_artifacts"`). |
| `test_audit_script.py` (5 tests) | Verifies independent pilot audit execution: raw annotation metric recalculation and mismatch detection, Bee-eater status reporting (`not_exercised` vs `passed` vs `failed`), and Git commit SHA validation. |
| `test_pipeline_integration.py` (2 tests) | End-to-end integration test creating synthetic inventories and verifying complete execution flow to output artifacts. |

---

## 10. Technical Reports & Provenance

The repository includes complete engineering reports documenting the iterative design, scaling correction, taxonomy hardening, preproduction verification, and code review hardening phases:

- [`phase2_verification_report.md`](phase2_verification_report.md): Initial verification report identifying the Edge Impulse $-52\text{ dB}$ MFE noise floor collapse and proving the `32768.0` scaling factor correction.
- [`phase2_1_verification_report.md`](phase2_1_verification_report.md): Implementation of idempotent execution, checkpoint resuming, and execution benchmarking.
- [`phase2_2_final_verification_report.md`](phase2_2_final_verification_report.md): Final verification phase, architectural invariants, and rule-based decision trees.
- [`phase2_3_dataset_readiness_report.md`](phase2_3_dataset_readiness_report.md): Hardening of environmental sound taxonomy, non-avian keyword isolation, and stratified 21-recording pilot.
- [`phase2_4_final_acceptance_report.md`](phase2_4_final_acceptance_report.md): Acceptance testing, species diagnostic profiles, BirdNET batch benchmarks, and environmental validation fixtures.
- [`phase2_5_preproduction_report.md`](phase2_5_preproduction_report.md): Preproduction validation, source-aware model fusion, BirdNET directory batching, and multi-SNR environmental mixture validation.
- [`phase2_7_code_review_hardening_report.md`](phase2_7_code_review_hardening_report.md): Follow-up code review hardening report detailing Rwandan bounded audio slicing, minimum usable-audio policy, validator window quality checks, BirdNET taxonomy whitelist refactoring, and evaluation provenance.
- [`phase2_8_evaluation_and_audit_hardening_report.md`](phase2_8_evaluation_and_audit_hardening_report.md): Comprehensive evaluation integrity and audit hardening report documenting valid evaluation population denominator reconciliation, dynamic threshold provenance, strict validator audits, unified 5.0ms duration tolerance, 97-test suite expansion, and independent pilot audit verification.
- [`phase2_8_1_final_audit_report.md`](phase2_8_1_final_audit_report.md): Final audit corrections report detailing independent evaluator metric recalculation directly from raw annotation records, Bee-eater unexercised status reporting, removal of misleading threshold fallbacks, malformed timestamp validation resilience, and 105-test suite expansion.

---

## 11. Repository Policy & Excluded Artifacts

In compliance with repository hygiene, open-source best practices, and data governance:

1. **Audio Datasets**: Raw audio recordings (`corpus/`, `raw_source/`, `Old/`, `*.wav`, `*.mp3`, `*.flac`) are excluded from version control via `.gitignore`.
2. **Model Weights & Binaries**: External model weights (`*.tflite`, Edge Impulse export zip archives, `*.bin`, `*.exe`, `*.o`) are excluded. The repository contains the C++ runner source code and build recipes required to compile the executable locally.
3. **Production Runs & Intermediate Caches**: Execution run directories (`annotation_pipeline/runs/`), logs (`*.log`), and temporary reports (`reports/`) are ignored to keep the repository lightweight and focused on reviewable code.
4. **No Secrets**: No API keys, credentials, or private user directories are committed.

## 12. Phase 6B Audio Baseline Training

The Phase 6B baseline is configured in `annotation_pipeline/config/training_config.json` and can use CPU or CUDA. `training.device` accepts `auto` (CUDA when available, otherwise CPU), `cpu`, or `cuda` (fails with an error if CUDA is unavailable). The CLI also accepts `--device` to override the JSON setting. The strict Phase 6A manifest contract is enabled by default; do not disable it for the 5,856-sample baseline.

### Kaggle GPU procedure

1. Attach the Phase 5 dataset and the Phase 6A preparation artifacts to the Kaggle notebook. Enable a GPU accelerator in Notebook Settings.
2. Clone or copy this repository to `/kaggle/working/biocase-audio-annotation-pipeline`.
3. Install only the non-PyTorch training dependencies:

   ```bash
   %pip install -r /kaggle/working/biocase-audio-annotation-pipeline/requirements-training-kaggle.txt
   ```

   This file intentionally omits `torch`; retain Kaggle's preinstalled PyTorch build. Check the environment before running:

   ```python
   import torch

   print("PyTorch:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   if torch.cuda.is_available():
       print("GPU:", torch.cuda.get_device_name(0))
   ```

   If CUDA is unavailable, check the selected Kaggle accelerator. Do not install a CPU-only PyTorch wheel in this workflow.
4. Set the absolute paths for the manifest, Phase 5 dataset root, cache, runs, and reports in a local copy of `annotation_pipeline/config/training_config.json`. For example:

   ```json
   {
     "baseline_manifest_path": "/kaggle/input/biocase-phase6a/reports/phase6_training_preparation/baseline_candidate_manifest.csv",
     "phase5_run_dir": "/kaggle/input/biocase-phase5/run_phase5_dataset_preparation_002",
     "feature_cache_dir": "/kaggle/working/phase6b_feature_cache",
     "runs_root": "/kaggle/working/phase6b_runs",
     "reports_dir": "/kaggle/working/phase6b_reports",
     "training": {
       "device": "auto",
       "batch_size": 32,
       "num_workers": 0
     }
   }
   ```

   Keep the other feature, model, taxonomy, and training settings from the checked-in config unchanged for the baseline. The cache is namespaced by its feature settings and librosa version.
5. Run from a notebook cell or shell:

   ```bash
   %cd /kaggle/working/biocase-audio-annotation-pipeline
   !python annotation_pipeline/scripts/train_phase6b_baseline.py \
     --config /kaggle/working/biocase-audio-annotation-pipeline/annotation_pipeline/config/training_config.json \
     --project-root /kaggle/working/biocase-audio-annotation-pipeline \
     --device auto
   ```

The same CLI and JSON configuration work locally on Windows. Install CPU training dependencies from `requirements-training.txt` as documented there, or use an existing compatible PyTorch installation. Reports record the selected device and GPU name when CUDA is used. Do not run training on the protected held-out recordings; the baseline script validates the 5,856-row Phase 6A manifest and verifies each WAV checksum and metadata before feature extraction.
