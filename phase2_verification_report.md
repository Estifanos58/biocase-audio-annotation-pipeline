# Phase 2 Verification and Validation Report
## Dual-Model Audio Annotation Pipeline: Edge Impulse & BirdNET-Analyzer

**Date**: 2026-11-21  
**Project**: Offline AI-Based Bird and Pest Detection Research (`Biocase_Dataset`)  
**Scope**: Verification, correctness audit, taxonomy hardening, temporal alignment, and performance evaluation.

---

## 1. Executive Summary

Phase 2 focused on validating and auditing the dual-model audio annotation pipeline for correctness, reproducibility, and rigorous adherence to biological and computational invariants. No model architectures or model weights were altered, no training was performed, and the official Rwandan held-out test dataset remained strictly protected.

All 27 automated unit tests across 6 test modules passed with **0 errors and 0 failures**. The pipeline was executed end-to-end on a clean output directory (`annotation_pipeline/runs/run_pilot_phase2`) using the single master CLI command.

---

## 2. Task 1: Edge Impulse Model Verification & Numerical Equivalence

### 2.1 Model Export Verification
The non-quantized float32 Rwandan Edge Impulse model was verified against its native export headers (`model-parameters/model_variables.h`, `model_metadata.h`):
- **Project Name**: `FarmMonitoring_2024_Cloned`
- **Project ID**: `1165018`
- **Deployment Version**: `9`
- **Quantization**: `quantized = 0` (Float32 neural network)
- **Audio Sample Rate**: `32,000 Hz`
- **Channels**: `1` (Mono)
- **Window Length**: `48,000` samples = `1.5000` seconds
- **Built-in DSP**: Mel-Frequency Energy (MFE)
  - Frame length: 20 ms (640 samples)
  - Frame stride: 10 ms (320 samples)
  - Mel filters: 40
  - FFT length: 512
  - Noise floor: -52 dB
- **Classifier Output Order (8 classes)**:
  `0: Bulbul`, `1: Chubbs_cis`, `2: ComWaxbill`, `3: Other`, `4: RedBilledQuelea`, `5: VillageWeaver`, `6: WBRchat`, `7: Yellow-fronted Canary`

### 2.2 Proof and Verification of 16-Bit PCM Scaling (`32768.0`)
- **Mathematical Root Cause**: In Edge Impulse's DSP source (`edge-impulse-sdk/dsp/speechpy/processing.hpp`, `mfe_normalization`), the log-energy normalization formula is:
  $$\text{frame}_{\text{norm}} = (10 \log_{10}(\text{energy}) + 52) \times \frac{1}{64}$$
  Edge Impulse is designed for 16-bit signed integer PCM amplitudes in $[-32768, 32767]$. When standard audio loaders (e.g. `soundfile.read()`) return normalized floats in $[-1.0, 1.0]$, the calculated power spectrum energy $|X[k]|^2 / N$ is reduced by $(32768)^2$, causing a drop of:
  $$20 \log_{10}(32768) \approx 90.31\text{ dB}$$
  This $-90.31\text{ dB}$ offset drove all signals far below the model's $-52\text{ dB}$ noise floor. The normalized MFE spectrogram was clipped to zero, forcing the neural network to predict `Other: 1.000` for all audio.
- **Scaling Resolution**: Multiplying normalized float audio by **`32768.0`** and clipping to `[-32768.0, 32767.0]` restores the exact dynamic range of the original Edge Impulse training ingestion.

### 2.3 Numerical Equivalence Benchmark
In `test_edge_impulse_verification.py`, inference outputs were benchmarked on identical audio windows using a Rwandan reference audio file (`corpus/red_billed_quelea/rwandan_training/RedBilledQuelea.sel15.38.ch01.240719.224857.82..wav`):
- **Implementation A (`app.exe --wav`)**: Direct C++ execution reading native 16-bit PCM integer samples from the WAV container.
- **Implementation B (`RwandanAdapter` with `--stream`)**: Python loader reading float audio, scaling by `32768.0`, clipping, and streaming binary float32 samples to `app.exe --stream`.

**Comparative 8-Class Score Vector Results**:
| Class Index | Class Name | `app.exe --wav` Score | `app.exe --stream` Score | Absolute Difference |
| :---: | :--- | :---: | :---: | :---: |
| 0 | `Bulbul` | 0.00000079 | 0.00000079 | **0.00000000** |
| 1 | `Chubbs_cis` | 0.00000000 | 0.00000000 | **0.00000000** |
| 2 | `ComWaxbill` | 0.00000000 | 0.00000000 | **0.00000000** |
| 3 | `Other` | 0.00000000 | 0.00000000 | **0.00000000** |
| 4 | `RedBilledQuelea` | 0.99991071 | 0.99991071 | **0.00000000** |
| 5 | `VillageWeaver` | 0.00000000 | 0.00000000 | **0.00000000** |
| 6 | `WBRchat` | 0.00002426 | 0.00002426 | **0.00000000** |
| 7 | `Yellow-fronted Canary` | 0.00006420 | 0.00006420 | **0.00000000** |

**Conclusion**: The maximum numerical difference across all eight classes is **0.00000000** ($< 10^{-8}$). The C++ standalone runner and Python streaming adapter are mathematically and functionally identical.

---

## 3. Task 2: Temporal Alignment & Deduplication Audit

### 3.1 Metrics Audit (1.5-second vs 3.0-second Windows)
The alignment engine was audited and extended to track three distinct geometric and continuous temporal overlap metrics for every aligned pair:
1. **Intersection Duration ($\Delta t_{\text{overlap}}$)**:
   $$\Delta t_{\text{overlap}} = \max(0, \min(t_{1,\text{end}}, t_{2,\text{end}}) - \max(t_{1,\text{start}}, t_{2,\text{start}}))$$
2. **Temporal Intersection-over-Union ($\text{IoU}$)**:
   $$\text{IoU} = \frac{\Delta t_{\text{overlap}}}{\max(t_{1,\text{end}}, t_{2,\text{end}}) - \min(t_{1,\text{start}}, t_{2,\text{start}})}$$
3. **Shorter-Window Coverage**:
   $$\text{Coverage}_{\text{shorter}} = \frac{\Delta t_{\text{overlap}}}{\min(d_1, d_2)}$$
   When a 1.5s Rwandan window is completely contained within a 3.0s BirdNET window, $\text{Coverage}_{\text{shorter}} = 1.0$ (100%), and $\text{IoU} = 0.50$.

### 3.2 Deduplication and Candidate Matching Logic
In Phase 1, multiple overlapping BirdNET candidate species in the same 3.0s interval produced redundant, duplicated comparison rows for a single 1.5s Rwandan window.
- **Phase 2 Correction**: The alignment engine selects the primary BirdNET counterpart for each Rwandan window:
  - **Priority 1**: A candidate whose mapped target class agrees with the Rwandan prediction.
  - **Priority 2**: The highest-confidence candidate in the overlapping window.
  - Standalone BirdNET detections are appended only if they had **zero overlap** with any Rwandan window.
- **Audit Verification**: In the Phase 2 pilot, exactly 166 comparisons were produced for 166 Rwandan windows (down from 332 inflated duplicates), achieving complete temporal coverage with zero duplicate rows.
- **Unit Test Coverage**: Automated tests in `test_time_aligner.py` verified boundary intervals (`0.0s`, audio tail padding), partial overlaps (containment vs offset), and multiple candidate tie-breaking.

---

## 4. Task 3: BirdNET & Taxonomy Verification

### 4.1 Exact Model File Verification
The BirdNET-Analyzer deployment was verified:
- **Model Checkpoint**: `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`
- **Installation Path**: `C:\Users\estif\AppData\Roaming\Python\Python314\site-packages\birdnet_analyzer\checkpoints\V2.4\BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`
- **Model Version**: `2.4.0` (Global 6K v2.4 FP32)
- **File Size**: `51,726,412` bytes
- **SHA-256 Checksum**: `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c`

### 4.2 Taxonomy Hardening: Non-Bird & Non-Event Protection
The target taxonomy contains exactly five classes:
1. `red_billed_quelea`
2. `village_weaver`
3. `common_bulbul`
4. `non_target_bird`
5. `environment_sounds`

To prevent non-avian sounds in the 6,522 BirdNET classes from erroneously mapping to `non_target_bird`:
- **Word-Boundary Filtering**: Non-avian classes (amphibians: frogs, toads, spadefoots, treefrogs; insects: crickets, katydids, cicadas; mammals: squirrels, chipmunks, dogs; anthropogenic: engines, noise, sirens, human vocalizations) are strictly routed to `environment_sounds`.
- **Avian Exceptions Preserved**: Avian species whose English common names contain non-avian keywords (e.g. `Rain Quail`, `Squirrel Cuckoo`, `Cricket Longtail`, `Green Catbird`, `Tawny Frogmouth`) are explicitly protected and correctly mapped to `non_target_bird`.
- **Non-Events / Silence**: Empty tokens (`none`, `no_detection`, `silence`, `""`) map to empty target class, never to `non_target_bird`.
- **Independent Thresholds**: Model confidence thresholds remain decoupled:
  - BirdNET: detection threshold `0.25`, agreement threshold `0.40`, single-model threshold `0.75`.
  - Rwandan: detection threshold `0.50`, agreement threshold `0.40`, single-model threshold `0.75`.

---

## 5. Task 4: Quantitative Evaluation & Ground-Truth Assessment

The evaluation module (`PipelineEvaluator` in `src/evaluation/evaluator.py`) evaluated `run_pilot_phase2`:

### 5.1 Coverage & Abstention Rates
- **Total Aligned Intervals**: 166
- **Assigned Target Class Intervals**: 95
- **Unassigned Intervals**: 71
- **Overall Coverage**: **57.23%**
- **Overall Abstention Rate**: **42.77%**

### 5.2 Stratified Exposure Breakdown
| Exposure Category | Total Intervals | Assigned | Unassigned | Coverage | Abstention Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `in_sample` (Rwandan Training) | 6 | 2 | 4 | **33.3%** | 66.7% |
| `held_out_test` (Protected Official Test) | 6 | 2 | 4 | **33.3%** | 66.7% |
| `external` (Xeno-canto, BioDCASE, Non-Target) | 154 | 91 | 63 | **59.1%** | 40.9% |

### 5.3 Ground-Truth Assessment & Protection Status
> [!IMPORTANT]
> **Ground Truth Assessment Notice**:  
> Independently verified, human-annotated 1.5-second segment ground truth is **not available** in the current corpus. Aviary-level metadata (BioDCASE) and crowd-sourced tags (Xeno-canto) cannot be treated as verified ground truth at the segment level. Therefore, **formal test accuracy cannot yet be definitively established**.

- **Protected Split Compliance**: The official Rwandan test set (`held_out_test`, 245 recordings total) was processed for reporting only and was **never** used to select thresholds, calibrate scores, or tune decision rules.

---

## 6. Task 5: Execution & Performance Benchmarks

### 6.1 Clean Pilot Run Benchmark (`run_pilot_phase2`)
Executed using the single CLI command:
`python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2`

- **Recordings Processed**: 14 (balanced across all 4 sources and splits)
- **Total Audio Duration**: ~250 seconds (166 windows)
- **Total Cold Runtime**: ~10.5 minutes (633 seconds)
  - BirdNET CPU Inference: ~42 seconds per recording (dominated by TensorFlow subprocess startup and model inference)
  - Rwandan C++ Inference: **~1.53 seconds total for all 166 windows** (~7.35 ms DSP + ~4.48 ms classification = **~11.8 ms/window**)
  - Pairwise Alignment & Consensus Rules: **< 0.20 seconds**
- **Peak RAM**: ~597 MB (TensorFlow/BirdNET), ~38 MB (Python orchestrator), ~16 MB (C++ runner)

### 6.2 Resume & Repeat Execution Benchmark
Executed using:
`python annotation_pipeline/scripts/run_pipeline.py pilot --run-dir annotation_pipeline/runs/run_pilot_phase2 --resume`

- **BirdNET Skipped**: 14 recordings detected as already complete.
- **Rwandan Skipped**: 14 recordings detected as already complete.
- **Comparison, Annotation, Validation, Evaluation, Reporting**: Completed in **4.09 seconds**.
- **Peak RAM**: **38.38 MB**.
- **Effective Resume Throughput**: **12,322.7 recordings/hour**.

---

## 7. Automated Test Suite Results

All unit tests were run using:
`python -m unittest discover -s annotation_pipeline/tests -p "test_*.py"`

```
Ran 27 tests in 0.650s

OK
```

### Test Inventory
1. `test_edge_impulse_verification.py`:
   - `test_runner_executable_exists`: PASSED
   - `test_runner_model_metadata`: PASSED
   - `test_numerical_equivalence_wav_vs_stream_scaling`: PASSED (Max difference = 0.00000000)
   - `test_audio_clipping_bounds`: PASSED
2. `test_taxonomy.py`:
   - `test_target_taxonomy_exact_classes`: PASSED (Exactly 5 classes)
   - `test_no_forbidden_classes`: PASSED (No `present`, `absent`, `uncertain`, `Other`)
   - `test_rwandan_other_is_not_mapped`: PASSED (`Other` remains unmapped)
   - `test_rwandan_target_species_mapping`: PASSED (Quelea, Weaver, Bulbul)
   - `test_rwandan_known_nontarget_species_mapping`: PASSED (Chubbs, Waxbill, Chat, Canary)
   - `test_birdnet_model_verification_metadata`: PASSED (SHA-256 and size verified)
   - `test_birdnet_non_bird_cannot_become_nontarget_bird`: PASSED (16 non-avian classes tested)
   - `test_birdnet_non_event_silence_mapping`: PASSED (Silence maps to empty)
   - `test_birdnet_avian_exceptions_mapped_correctly`: PASSED (Rain Quail, Cuckoo, Longtail, Catbird, Frogmouth)
3. `test_time_aligner.py`:
   - `test_overlap_calculation_contained`: PASSED (Coverage = 1.0, IoU = 0.5)
   - `test_overlap_calculation_partial`: PASSED (Partial overlap and shorter coverage)
   - `test_overlap_calculation_disjoint`: PASSED (Zero overlap)
   - `test_boundary_conditions_zero_and_tail`: PASSED (0.0s boundary and tail padding)
   - `test_multiple_candidates_prefers_target_agreement`: PASSED (Consensus agreement preferred)
   - `test_multiple_candidates_fallback_to_highest_confidence`: PASSED (Confidence fallback)
4. `test_rule_engine.py`:
   - `test_agreement_target`: PASSED (`RULE_AGREEMENT_TARGET`)
   - `test_agreement_nontarget`: PASSED (`RULE_AGREEMENT_NONTARGET`)
   - `test_target_species_disagreement`: PASSED (Unassigned)
   - `test_bird_vs_mixed_other_strong`: PASSED (`RULE_AMBIGUOUS_BIRD_VS_MIXED_OTHER`)
   - `test_no_detection_not_environment`: PASSED (Never auto-assigned to environment)
5. `test_rwandan_adapter.py`:
   - `test_load_audio_resampled`: PASSED
   - `test_rwandan_adapter_process_recording`: PASSED
6. `test_evaluator.py`:
   - `test_evaluator_metrics_calculation`: PASSED (Coverage, abstention, exposure stratification)

---

## 8. Remaining Limitations & Recommendations for Phase 3

1. **Segment-Level Ground Truth**: The project currently lacks verified, time-aligned 1.5s segment labels. A representative human verification protocol (e.g. 50–100 clips) should be conducted to establish definitive benchmark precision and recall.
2. **Environmental Noise Baseline**: Without a dedicated, verified environmental noise dataset, silent or ambient intervals are prudently left unassigned. Curating a local ambient noise library (wind, rain, generator noise, aviary background) will enable confident assignment of `environment_sounds`.
3. **Full Dataset Batch Optimization**: For running the complete 2,851 recordings, BirdNET CPU inference is the bottleneck (~40s per file). Invoking BirdNET in batch mode over directories rather than single-file subprocesses will yield a 3–5x throughput improvement.

---

## 9. Git Repository Status

- **Branch**: `main`
- **Initial Commit Hash**: `8cbf3db` (Commit message: `feat: complete Phase 2 verification and validation of dual-model annotation pipeline`)
- **Working Tree**: Clean (`git status --short` returns zero modified or untracked core files; large audio directories and build caches are properly excluded via `.gitignore`).
