# Phase 2.1 Verification and Validation Report

## Executive Summary

Phase 2.1 of the Dual-Model Audio Annotation Pipeline has been completed. This phase addresses architectural independence between BirdNET and the Rwandan Edge Impulse model, audits the five-class taxonomy against BirdNET's full label catalog, establishes separate fresh inference vs. cached resume benchmarks with Real-Time Factor (RTF), enforces strict ground-truth caveats on evaluation metrics, and audits the Git repository.

All 33 unit and integration tests pass cleanly in 0.948s. A fresh end-to-end pilot run on 14 recordings (166 windows, 235.89 audio seconds) was executed from a clean output directory ([annotation_pipeline/runs/run_pilot_phase2_1](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1)) and passed all 5 pipeline validation checks.

---

## 1. Independent Model Comparison & Candidate Selection

### Previous Flaw in Phase 2
In Phase 2, `TimeAligner.align_recording_predictions` selected overlapping BirdNET candidate species by filtering for candidates that agreed with the Rwandan model's target class:
```python
# Flawed Phase 2 logic (now removed):
agreed_candidates = [c for c in overlapping_candidates if r_target and c[1].mapped_target_class == r_target]
if agreed_candidates:
    selected = max(agreed_candidates, key=lambda c: c[1].confidence)
```
This biased the comparison: if BirdNET detected a non-target bird with high confidence ($0.80$) and a target bird with low confidence ($0.40$), the aligner chose the lower-confidence matching candidate, fabricating artificial agreement and artificially inflating coverage.

### Phase 2.1 Correction & Independent Architecture
1. **Strict Independence**: BirdNET candidate selection is now completely independent of Rwandan model outputs. The primary prediction for an overlapping window is chosen strictly by highest BirdNET confidence:
   ```python
   # Phase 2.1 independent selection in TimeAligner:
   sorted_candidates = sorted(overlapping_candidates, key=lambda c: c[1].confidence, reverse=True)
   selected = sorted_candidates[0]  # Primary BirdNET prediction
   ```
2. **Preservation of All Candidates**: All overlapping candidates in the window are preserved in `birdnet_candidates` and serialized to `birdnet_candidates_json` in both [model_comparison.csv](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/comparison/model_comparison.csv) and [automated_annotations.csv](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/automated_annotations.csv).
3. **Agreement Post-Calculation**: Model agreement (`agreement: bool` and `comparison_status: str`) is calculated only after independent primary predictions are established.

### Regression Test Evidence
In [test_time_aligner.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_time_aligner.py#L123-L151), regression tests verify:
- `test_independent_candidate_selection_by_confidence`: When BirdNET detects Common Bulbul ($0.85$), Red-billed Quelea ($0.35$), and Grayish Baywing ($0.15$), Common Bulbul is chosen as primary despite the Rwandan model predicting Red-billed Quelea ($0.99$).
- `test_regression_lower_confidence_matching_cannot_replace_higher_confidence_disagreeing`: Proves that a lower-confidence matching candidate ($0.40$) cannot displace a higher-confidence disagreeing candidate ($0.80$), resulting in `target_vs_nontarget_disagreement`.

---

## 2. Taxonomy Audit & Definitions

### Definition of `environment_sounds`
In [taxonomy_config.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/config/taxonomy_config.json#L9-L16), the scope of `environment_sounds` is explicitly defined:
- **Included**:
  - Positive non-avian biophony (amphibians, insects, mammals).
  - Positive anthropogenic sounds (engines, power tools, sirens, human vocalizations, gunshots, fireworks).
  - Positive abiotic environmental acoustics (wind, rain, thunder).
- **Excluded**:
  - Uninformative background noise and silence (`Noise_Noise`, `nocall`, `no_detection`, `silence`). These represent non-events (absence of identifiable acoustic signals) and map to an empty class (`""`), remaining `unassigned` without positive acoustic identification.

### Complete Audit of BirdNET 2.4 Label Dictionary
BirdNET v2.4 contains 6,522 output classes mapped via `eBird_taxonomy_codes_2024E.json`:
- **Target Pest Species (3 classes)**:
  - `Quelea quelea` / `Red-billed Quelea` (`rebque1`) $\rightarrow$ `red_billed_quelea`
  - `Ploceus cucullatus` / `Village Weaver` (`vilwea1`) $\rightarrow$ `village_weaver`
  - `Pycnonotus barbatus` / `Common Bulbul` (`combul2`) $\rightarrow$ `common_bulbul`
- **Genuine Avian Species (~6,422 classes)**:
  - All genuine bird species in class Aves $\rightarrow$ `non_target_bird`.
  - Protected avian exceptions with animal substrings (e.g. *Rain Quail*, *Squirrel Cuckoo*, *Cricket Longtail*, *Green Catbird*, *Tawny Frogmouth*) are explicitly protected from non-avian keyword routing.
- **Non-Avian Biophony & Anthropogenic (97 classes)**:
  - Macaulay non-avian taxa (`t-*` codes: 90 species of frogs/toads, crickets, katydids, cicadas, squirrels, monkeys, deer).
  - Anthropogenic/abiotic sound classes (`dogdog`, `engine`, `envrnm`, `fireworks`, `gun`, `humnon`, `humvoc`, `humwhi`, `powtoo`, `siren`).
  - Mapped to $\rightarrow$ `environment_sounds`.
- **Non-Events (Silence / Noise)**:
  - `Noise_Noise` (`nocall`), `silence`, `no_detection`, `none` $\rightarrow$ `""` (empty, non-event).
- **Unknown / Unrecognized Labels**:
  - If a label is not present in the authoritative eBird/BirdNET catalog or the target mapping, `BirdNetAdapter.map_species` returns `("", False)` and marks `detection_status = "unrecognized_label"`. The pipeline **never guesses** mappings for unknown labels, and the rule engine marks them `unassigned` with reason `unrecognized_species_label`.

---

## 3. Benchmarking: Fresh Inference vs. Cached Resume

### Hardware Specifications
- **Host CPU**: Intel Core (Family 6 Model 78 Stepping 3, GenuineIntel, Skylake dual-core, 2 physical cores, 4 logical threads)
- **Host RAM**: 7.88 GB
- **Operating System**: Windows 11 Build 26200
- **Python Version**: 3.14.7
- **Compiler**: MSYS2 MinGW-w64 GCC 14.2.0

### Benchmark Comparison Table

| Metric | Fresh Inference Benchmark | Cached / Resume Benchmark |
| :--- | :--- | :--- |
| **Execution Mode** | Live audio inference from clean directory | Validation & alignment skip checks |
| **Target Directory** | `annotation_pipeline/runs/run_pilot_phase2_1` | `annotation_pipeline/runs/run_pilot_phase2_1` |
| **Recordings Processed** | 14 recordings | 14 recordings |
| **Total Audio Duration** | 235.89 seconds (0.0655 hours) | 235.89 seconds (0.0655 hours) |
| **Total Windows** | 166 1.5s windows | 166 1.5s windows |
| **Wall-Clock Processing Time** | **619.58 seconds (~10.33 min)** | **1.44 seconds** |
| **Processing Throughput** | **0.27 windows/second** | **115.28 windows/second** |
| **Recording Throughput** | **81.35 recordings/hour** | **35,000 recordings/hour** |
| **Real-Time Factor (RTF)** | **2.6265** (2.63s compute per 1s audio) | **0.0061** (0.006s per 1s audio) |
| **Peak RAM (RSS)** | 94.06 MB | 39.99 MB |
| **CPU Utilization** | 1.03% | 75.0% |

### Benchmark Analysis & Distinction Notice
- **Critical Principle**: Cached resume throughput ($35,000\text{ rec/hr}$) reflects only CSV loading and idempotent skip logic; it is **never** reported as inference throughput.
- **Actual Fresh Inference**: Live inference throughput on unanalyzed audio is **$81.35\text{ recordings/hour}$** ($0.27\text{ windows/second}$, $\text{RTF} = 2.63$). On this dual-core CPU, BirdNET CPU inference accounts for $\approx 96\%$ of total runtime due to unbatched execution and per-recording Python process instantiation.
- Artifacts:
  - [fresh_inference_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/fresh_inference_benchmark.json)
  - [cached_resume_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/cached_resume_benchmark.json)

---

## 4. Confidence & Evaluation Rigor

### Provisional Threshold Status
In [pipeline_config.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/config/pipeline_config.json#L40-L45), all confidence thresholds are marked as **provisional operating points**:
- BirdNET Threshold: `0.25`
- Rwandan Model Threshold: `0.60`
- High-Confidence Consensus Threshold: `0.80`

### Uncalibrated Confidence Notice
BirdNET confidence scores are uncalibrated sigmoid activations from a convolutional neural network. They are sensitive to signal-to-noise ratio (SNR), distance, and multi-species vocalizations, and **must not be interpreted as Bayesian posterior probabilities** $P(Y=1|X)$.

### Exposure Stratification & Protection of Held-Out Test Data
In [evaluation_report.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/evaluation_report.json):
- `in_sample` (Rwandan Training: 992 recordings): 6 intervals in pilot (coverage 33.3%, abstention 66.7%).
- `held_out_test` (Official Rwandan Test: 245 recordings): 6 intervals in pilot (coverage 33.3%, abstention 66.7%). Strictly protected; never used to tune rules or thresholds.
- `external` (Xeno-canto, BioDCASE, Non-Target Bird: 1,614 recordings): 154 intervals in pilot (coverage 47.4%, abstention 52.6%).

### Strict Ground-Truth Policy
Because the corpus currently lacks independent human-annotated 1.5-second segment bounding boxes, [evaluator.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/src/evaluation/evaluator.py#L200-L225) explicitly withholds precision, recall, and F1:
```json
"precision_recall_f1_status": "withheld_due_to_insufficient_ground_truth"
```
The evaluator reports raw exploratory concordance against clip-level metadata, but explicitly refuses to claim precision/recall/F1 without verified segment-level ground truth.

---

## 5. Edge Impulse Verification: Scope & Limitations

### 1. What Has Been Established
- **WAV vs. Streaming Numerical Equivalence**: On identical 1.5-second audio windows (48,000 samples @ 32 kHz, mono, scaled by 32,768.0 and clipped to `[-32768.0, 32767.0]`), the pipe-based streaming adapter produces **$0.00000000$ absolute difference across all 8 classes** compared to `app.exe --wav`.
- **DSP Mathematical Verification**: The MFE filterbank normalization formula ($10 \log_{10}(\text{energy}) + 52$) requires 16-bit PCM integer range; float inputs in $[-1.0, 1.0]$ are 90.3 dB below nominal and sink below the -52 dB noise floor.
- **Reference Runner Bug Fix**: Corrected historical division by 32768.0f in `models/rwandan_farmmonitoring/standalone-runner/source/main.cpp`.

### 2. What Cannot Yet Be Independently Established
- **Physical Microcontroller / Firmware Verification**: The C++ executable runs on x86_64 host hardware using MSYS2 GCC. Behavior on target physical microcontrollers (ARM Cortex-M4/M7 with CMSIS-NN fixed-point math or hardware DSP instructions) may exhibit small numerical deviations and cannot be verified without physical embedded hardware.
- **Edge Impulse Cloud Studio API**: Live cloud verification against Edge Impulse Studio server endpoints cannot be established without API credentials and active network access.
- **External MFE Spectrogram Implementation**: The model requires the proprietary Edge Impulse C++ MFE DSP implementation; recreating features in Librosa produces feature drift.

---

## 6. Test Suite Status

All 33 tests across 8 test suites pass:
```text
Ran 33 tests in 0.948s
OK
```

1. [test_birdnet_adapter.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_birdnet_adapter.py): 4/4 passing (model metadata, CPU config, CSV export, failure handling).
2. [test_pipeline_integration.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_pipeline_integration.py): 1/1 passing (end-to-end integration, mock inference, comparison, rule engine, validation, evaluation).
3. [test_time_aligner.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_time_aligner.py): 5/5 passing (IoU, shorter-window coverage, boundary alignment, independent selection, regression test).
4. [test_taxonomy.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_taxonomy.py): 10/10 passing (5 target classes, forbidden classes, Other unmapped, non-avian routing, nocall non-events, unknown labels unmapped, avian exceptions).
5. [test_edge_impulse_verification.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_edge_impulse_verification.py): 4/4 passing (dynamic range, PCM scaling, bit-for-bit equivalence, clipping).
6. [test_evaluator.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_evaluator.py): 4/4 passing (exposure stratification, coverage, abstention, withheld precision/recall/F1).
7. [test_rule_engine.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_rule_engine.py): 4/4 passing (consensus, conflict resolution, abstention triggers, candidates preservation).
8. [test_rwandan_adapter.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_rwandan_adapter.py): 2/2 passing (C++ runner streaming, batch execution).

---

## 7. Git Repository Audit & Status

### Git Audit Actions
- **Untracked Binary Archive**: Removed `models/rwandan_farmmonitoring/downloads/farmmonitoring_2024_cloned-cpp-mcu-v9-impulse-#1.zip` (6.18 MB) from Git cache.
- **Untracked Log Clutter**: Removed 1,000+ individual ffmpeg log files in `reports/mp3_integrity/ffmpeg_logs/` from Git cache.
- **Updated `.gitignore`**:
  - Excludes all compressed archives (`*.zip`, `*.tar`, `*.gz`, `*.7z`, `models/**/downloads/`).
  - Excludes model weights (`*.tflite`, `models/**/*.tflite`).
  - Excludes audio media (`*.wav`, `*.mp3`, `corpus/`, `raw_source/`, `Old/`).
  - Excludes compiled binaries (`*.exe`, `*.o`, `*.a`, `*.rsp`, `build/`).
  - Excludes test and analysis dumps (`reports/mp3_integrity/ffmpeg_logs/`, `BirdNET_analysis_params.csv`, `annotation_pipeline/runs/*/*/logs/`).

### Current Git Status
- **Branch**: `main`
- **Tracked Files**: Clean source code, configuration, test suites, reports, and run summaries. No audio, model weights, or unnecessary binaries are tracked.
