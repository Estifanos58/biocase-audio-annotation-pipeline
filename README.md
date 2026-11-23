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
| **4** | `non_target_bird` | All other avian species | Chubb's Cisticola, Common Waxbill, White-browed Robin-Chat, Yellow-fronted Canary, and all other genuine *Aves* |
| **5** | `environment_sounds` | Recognized positive non-avian acoustic events | Recognized positive non-avian biophony (amphibians, insects, mammals) and 9 supported active anthropogenic/domestic sound events |

### Strict Classification Invariants

- **No Status Conflation**: Operational flags such as `agreement`, `disagreement`, `single_model_support`, `no_detection`, and `inference_failed` are stored strictly as **metadata attributes**, never as target class labels.
- **Rwandan `Other` Background Class**: The Rwandan Edge Impulse model's `Other` class is a mixed background category encompassing both non-target birds and background noise. It is **never** automatically mapped to `environment_sounds` or `non_target_bird`.
- **BirdNET 11 Non-Event Classes Split**:
  - **Auxiliary Training Classes (2 classes)**: `Noise_Noise` (index 3927, code `nocall`) and `Environmental_Environmental` (index 2152, code `envrnm`) are auxiliary background training tokens. They map to empty string `""` (unassigned/non-event) and never to `environment_sounds` or `non_target_bird`.
  - **Supported Active Non-Events (9 classes)**: `Dog_Dog` (1949), `Engine_Engine` (2143), `Fireworks_Fireworks` (2325), `Gun_Gun` (2609), `Human non-vocal` (2818), `Human vocal` (2819), `Human whistle` (2820), `Power tools` (4862), and `Siren` (5560) represent recognized positive acoustic events and map to `environment_sounds`.
- **Avian Name Protection**: Avian species whose common English names contain environmental or animal keywords (e.g., *Rain Quail*, *Squirrel Cuckoo*, *Cricket Longtail*, *Green Catbird*, *Tawny Frogmouth*) are explicitly protected by word-boundary lookup and mapped to `non_target_bird`.
- **Environment Sound Decision Logic**:
  - Positive environmental detections with confidence $\ge 0.40$ in purely environmental scenes are assigned to `environment_sounds` (`RULE_POSITIVE_ENVIRONMENT_ASSIGNED`).
  - Environmental detections below threshold ($< 0.40$) remain unassigned (`RULE_ENVIRONMENT_BELOW_CONFIDENCE`).
  - Silence, uninformative noise, auxiliary tokens, and no-detection windows remain strictly unassigned (`RULE_NO_DETECTION`).
  - In mixed bird/environment scenes, bird activity takes precedence as the primary class, while environmental metadata is preserved.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Audio Recording Manifest (master_dataset_manifest)"] --> B["1. Manifest Ingestion & Provenance Tagging"]
    B --> C["Audio Windowing & Preprocessing"]
    
    C --> D1["BirdNET-Analyzer Adapter<br/>(3.0s Windows, 48 kHz, CPU Inference)"]
    C --> D2["Rwandan Standalone C++ Runner<br/>(1.5s Windows, 32 kHz, 16-bit PCM Scaling)"]
    
    D1 --> E1["BirdNET Predictions CSV"]
    D2 --> E2["Rwandan Predictions CSV"]
    
    E1 --> F["Temporal Alignment & IoU Aligner"]
    E2 --> F
    
    F --> G["Model Comparator<br/>(Pairwise Window Concordance)"]
    G --> H["Rule-Based Annotation Engine<br/>(8 Deterministic Rules R1-R8)"]
    
    H --> I["Automated Annotations CSV"]
    I --> J["Pipeline Validator<br/>(Schema, Timestamp, Taxonomy)"]
    I --> K["Stratified Evaluator<br/>(Coverage, Abstention, Exposure)"]
    I --> L["Report Generator<br/>(Markdown & JSON Reports)"]
```

---

## 3. Pipeline Stages

1. **Manifest Ingestion (`src/inventory/manifest_loader.py`)**:
   - Reads dataset manifests with validated `effective_duration_sec`.
   - Enforces strict `model_exposure` tags:
     - `in_sample`: Rwandan training recordings (992 files).
     - `held_out_test`: Official Rwandan held-out evaluation test set (245 files) — **strictly protected**, never used for threshold calibration or rule tuning.
     - `external`: Independent recordings (545 Xeno-canto, 869 negative control non-target birds, 200 BioDCASE aviary recordings).

2. **BirdNET Inference Adapter (`src/birdnet/birdnet_adapter.py`)**:
   - Sliding 3.0-second analysis windows with CPU execution.
   - Batch directory execution and single-threaded CPU control to ensure deterministic results.
   - Word-boundary taxonomy parsing matching scientific and common names.
   - Generates explicit `no_detection` records for silent or sub-threshold intervals.

3. **Rwandan Edge Impulse Adapter (`src/rwandan/rwandan_adapter.py`)**:
   - Streams 1.5-second audio windows (48,000 samples @ 32,000 Hz) into the standalone C++ binary (`app.exe`) over high-throughput stdin/stdout IPC pipes.
   - Multiplies float32 samples by `32768.0` and clips to $[-32768.0, 32767.0]$ to match signed 16-bit PCM expected by Edge Impulse MFE DSP.
   - Returns all 8 raw output class probabilities and DSP/classification latency timings.

4. **Temporal Alignment & Deduplication (`src/comparison/time_aligner.py`)**:
   - Calculates temporal overlap between 3.0s BirdNET windows and 1.5s Rwandan windows:
     $$\text{overlap} = \max(0, \min(t_{1,\text{end}}, t_{2,\text{end}}) - \max(t_{1,\text{start}}, t_{2,\text{start}}))$$
     $$\text{IoU} = \frac{\text{overlap}}{\max(t_{1,\text{end}}, t_{2,\text{end}}) - \min(t_{1,\text{start}}, t_{2,\text{start}})}$$
     $$\text{Coverage}_{\text{shorter}} = \frac{\text{overlap}}{\min(d_1, d_2)}$$
   - For a 1.5s Rwandan window fully enclosed in a 3.0s BirdNET window, shorter-window coverage is exactly $1.0$ (100%), and IoU is $0.50$.
   - Multi-candidate resolution prioritizes agreements, followed by highest confidence.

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

6. **Validation & Auditing (`src/validation/validator.py`)**:
   - Verifies 100% adherence to the 5 target taxonomy classes.
   - Ensures no forbidden classes (`present`, `absent`, `uncertain`, `other`) appear as targets.
   - Audits timestamp boundaries: $0 \le t_{\text{start}} < t_{\text{end}} \le \text{duration}$.

7. **Stratified Evaluation (`src/evaluation/evaluator.py`)**:
   - Calculates coverage ($\frac{N_{\text{assigned}}}{N_{\text{total}}}$) and abstention rate ($\frac{N_{\text{unassigned}}}{N_{\text{total}}}$).
   - Generates independent metrics stratified across `in_sample`, `held_out_test`, and `external` splits.
   - Explicitly records the absence of segment-level human-verified ground truth to prevent false claims of model validation.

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
│   └── tests/                                # Comprehensive test suite (51 unit & integration tests)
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

Executes all 51 automated unit and integration tests:

```bash
python -m unittest discover -s annotation_pipeline/tests -p "test_*.py"
```

### 3. Run Stratified Pilot Workflow

Runs an end-to-end pilot workflow on a representative subset of recordings:

```bash
python annotation_pipeline/scripts/run_pipeline.py pilot \
    --run-dir annotation_pipeline/runs/pilot_run \
    --count-per-group 3
```

### 4. Resume an Interrupted Run

Idempotently skips already computed predictions and resumes remaining pipeline stages:

```bash
python annotation_pipeline/scripts/run_pipeline.py pilot \
    --run-dir annotation_pipeline/runs/pilot_run \
    --resume
```

### 5. Validate Output Annotations

Validates schemas, taxonomy classes, and timestamp constraints on an existing run directory:

```bash
python annotation_pipeline/scripts/run_pipeline.py validate \
    --run-dir annotation_pipeline/runs/pilot_run
```

### 6. Generate Quantitative Reports

Generates `pipeline_run_report.md` and `pipeline_run_summary.json` for a run:

```bash
python annotation_pipeline/scripts/run_pipeline.py report \
    --run-dir annotation_pipeline/runs/pilot_run
```

### 7. Run Full Pipeline

Runs full pipeline execution over target recordings:

```bash
python annotation_pipeline/scripts/run_pipeline.py all \
    --run-dir annotation_pipeline/runs/production_run
```

---

## 9. Test Suite & Verification

The test suite in `annotation_pipeline/tests/` verifies every pipeline component independently:

| Test Module | Coverage Scope |
| :--- | :--- |
| `test_taxonomy.py` | Validates exact 5-class target taxonomy, ensures forbidden classes (`present`, `absent`, `uncertain`, `other`) are rejected, and tests avian exception matching. |
| `test_edge_impulse_verification.py` | Verifies `32768.0` scaling factor, MFE parameters, and exact numerical match between native 16-bit PCM WAV mode and streaming mode. |
| `test_rwandan_adapter.py` | Verifies binary streaming IPC protocol, metadata extraction, silent window inference, and output formats. |
| `test_birdnet_adapter.py` | Verifies BirdNET adapter instantiation, confidence preservation, word-boundary label mapping, and explicit no-detection generation. |
| `test_time_aligner.py` | Verifies asymmetric temporal window alignment (3.0s vs 1.5s), IoU calculations, shorter-window coverage, and multi-candidate deduplication. |
| `test_rule_engine.py` | Tests all 8 consensus rules (`R1` through `R8`), agreement criteria, disagreement handling, and unassigned status rationales. |
| `test_source_aware_fusion.py` | Verifies provenance-aware consensus rules across distinct source collections and exposure groups. |
| `test_mixed_acoustic_scenes.py` | Validates multi-species and mixed biophony/anthropogenic acoustic scene resolution and environmental triage. |
| `test_evaluator.py` | Tests coverage and abstention rate calculations, stratified reporting, and test set protection. |
| `test_pipeline_integration.py` | End-to-end integration test creating synthetic inventories and verifying complete execution flow to output artifacts. |

---

## 10. Technical Reports & Provenance

The repository includes complete engineering reports documenting the iterative design, scaling correction, taxonomy hardening, and preproduction verification phases:

- [`phase2_verification_report.md`](phase2_verification_report.md): Initial verification report identifying the Edge Impulse $-52\text{ dB}$ MFE noise floor collapse and proving the `32768.0` scaling factor correction.
- [`phase2_1_verification_report.md`](phase2_1_verification_report.md): Implementation of idempotent execution, checkpoint resuming, and execution benchmarking.
- [`phase2_2_final_verification_report.md`](phase2_2_final_verification_report.md): Final verification phase, architectural invariants, and rule-based decision trees.
- [`phase2_3_dataset_readiness_report.md`](phase2_3_dataset_readiness_report.md): Hardening of environmental sound taxonomy, non-avian keyword isolation, and stratified 21-recording pilot.
- [`phase2_4_final_acceptance_report.md`](phase2_4_final_acceptance_report.md): Acceptance testing, species diagnostic profiles, BirdNET batch benchmarks, and environmental validation fixtures.
- [`phase2_5_preproduction_report.md`](phase2_5_preproduction_report.md): Preproduction validation, source-aware model fusion, BirdNET directory batching, and multi-SNR environmental mixture validation.

---

## 11. Repository Policy & Excluded Artifacts

In compliance with repository hygiene, open-source best practices, and data governance:

1. **Audio Datasets**: Raw audio recordings (`corpus/`, `raw_source/`, `Old/`, `*.wav`, `*.mp3`, `*.flac`) are excluded from version control via `.gitignore`.
2. **Model Weights & Binaries**: External model weights (`*.tflite`, Edge Impulse export zip archives, `*.bin`, `*.exe`, `*.o`) are excluded. The repository contains the C++ runner source code and build recipes required to compile the executable locally.
3. **Production Runs & Intermediate Caches**: Execution run directories (`annotation_pipeline/runs/`), logs (`*.log`), and temporary reports (`reports/`) are ignored to keep the repository lightweight and focused on reviewable code.
4. **No Secrets**: No API keys, credentials, or private user directories are committed.
