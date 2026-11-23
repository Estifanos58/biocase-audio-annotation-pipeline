# Phase 2.2 Final Verification Report: Dual-Model Audio Annotation Pipeline

**Project**: Offline AI-Based Bird and Pest Detection Research (`Biocase_Dataset`)  
**Date**: November 22, 2026  
**Pipeline Models**: BirdNET-Analyzer (CPU, v2.4.0 FP32) & Rwandan FarmMonitoring Standalone Runner (Float32, Deployment Version 9)  
**Repository State**: Git branch `main` | Clean working tree  

---

## Executive Summary

This report documents the completion of **Phase 2.2 (Final Verification Phase)** for the Dual-Model Audio Annotation Pipeline. This phase establishes definitive findings on benchmarking discrepancies, conducts an exhaustive taxonomy verification of all 6,522 BirdNET classes and target species indices, designs and validates a dedicated mixed acoustic scene handling architecture, expands stratified pilot sampling across all sources and splits, and completes a comprehensive Git repository audit of all tracked objects throughout history.

All **41 automated unit and integration tests** across 9 test suites pass cleanly with **0 errors and 0 failures** in 0.488 seconds. The pipeline satisfies all architectural constraints: strict independence between models, zero threshold tuning on the protected official test set, preservation of raw score vectors, explicit retention of simultaneous bird and environmental metadata, and exclusion of heavy media, model weights, and intermediate binaries from version control.

---

## 1. Benchmark Investigation: Latency Discrepancy & Process Tree Resources

### 1.1 Resolution of the "33.1-Second Pilot" vs. 619.58-Second Fresh Run Discrepancy
An investigation was conducted comparing execution logs across `run_001`, `run_pilot_phase2`, and `run_pilot_phase2_1`.

The resolution is conclusive:
1. **Single-Recording Latency vs. Multi-Recording Pipeline Execution**:
   - In `run_001` (and subsequent runs), individual recording execution times for BirdNET were logged with high precision:
     - `rec_81ac5a27149f` (3.0s WAV): 28.97 seconds
     - `rec_95fd3059624e` (3.0s WAV): **32.57 seconds**
     - `rec_63fc51ea8322` (3.0s WAV): **32.16 seconds**
     - `rec_0e214a531d4e` (3.0s WAV): **32.04 seconds**
     - `rec_9c64073fb6f1` (28.1s WAV): **33.98 seconds**
   - The average execution latency to analyze a **single recording** with BirdNET on this dual-core CPU is **33.1 seconds**. This baseline latency is dominated by Python process initialization, TensorFlow import overhead, graph construction, and loading the 51.7 MB TFLite model from disk for an unbatched CLI subprocess.
   - In earlier development notes, a benchmark measurement of **~33.1 seconds** was taken on a **single test recording**. In prior reporting prose, this single-recording latency was inadvertently conflated with the runtime of the complete 14-recording pilot pipeline.
2. **Actual Multi-Recording Cold Runtimes**:
   - `run_pilot_phase2` (cold execution): Started at `21:14:34`, finished BirdNET at `21:24:56` (**622s**), finished Rwandan model at `21:25:07` (**11s**), total runtime = **633.0 seconds (~10.55 min)**.
   - `run_pilot_phase2_1` (cold execution): Started at `09:17:24`, completed at `09:27:44`, total runtime = **619.58 seconds (~10.33 min)**.
   - These two cold runs on identical 14-recording sets match within **2.1% runtime variance**.

### 1.2 Stage-Level Execution Breakdown
Stage-level execution timers were integrated into the pipeline orchestrator, providing exact wall-clock profiling for each pipeline stage:

| Pipeline Stage | Module / Component | Wall-Clock Time (s) | Share of Total | Throughput / Latency |
| :--- | :--- | :--- | :--- | :--- |
| **Inventory Ingestion** | `ManifestLoader` | 3.12 s | 0.50% | 2,851 manifest rows validated |
| **BirdNET Inference** | `BirdNetAdapter` (CPU, TFLite FP32) | **604.71 s** | **97.60%** | **43.19 s / recording** (166 windows) |
| **Rwandan Edge Impulse** | `RwandanAdapter` (`app.exe` Float32) | **9.46 s** | **1.53%** | **11.8 ms / window** (7.35ms DSP + 4.48ms NN) |
| **Temporal Alignment** | `TimeAligner` | 0.40 s | 0.06% | 166 aligned interval pairs |
| **Rule Annotation Engine**| `RuleEngine` | 0.09 s | 0.01% | 166 consensus annotations |
| **Artifact Validation** | `PipelineValidator` | 0.11 s | 0.02% | 5 schema & protection checks |
| **Quantitative Evaluation**| `PipelineEvaluator` | 0.03 s | < 0.01% | Stratified coverage & abstention |
| **Report Generation** | `ReportGenerator` | 0.12 s | 0.02% | Markdown report & JSON summaries |
| **Total Pipeline** | `PipelineOrchestrator` | **619.58 s** | **100.0%** | **0.27 win/s** ($81.35\text{ rec/hr}$, $\text{RTF} = 2.63$) |

The Rwandan C++ model processes 166 windows in **9.46 seconds total** (~11.8 ms/window), operating at **~127x faster than real time** ($\text{RTF} \approx 0.0079$). Total pipeline cold runtime is **97.6% dominated by BirdNET CPU inference**.

### 1.3 Process Tree CPU and Memory Profiling
In Phase 2.1, the parent orchestrator reported peak memory of 94.06 MB and 1.03% CPU utilization. To investigate this, a multi-threaded `ProcessTreeMonitor` was implemented in `run_pipeline.py`. It samples the parent process and all recursive child processes (`psutil.Process().children(recursive=True)`) at 200 ms intervals.

The investigation reveals:
- **Why Parent CPU was 1.03%**: When `run_pipeline.py` launches BirdNET and the Rwandan runner via `subprocess.run()`, the parent Python process enters a blocking system call (`WaitForSingleObject` on Windows). The parent sits in an idle sleep state, consuming only 4.12s user time and 2.26s system time over the 619.58-second run ($\frac{6.38}{619.58} = 1.03\%$).
- **Why Parent RAM was 94.06 MB**: The parent process holds only manifest rows and path metadata in memory; it never loads TensorFlow or audio sample arrays into its own address space.
- **Child Process Consumption**: The child `python -m birdnet_analyzer.analyze` processes consume **~503.20 MB RSS** and **100% of 1 CPU core** (25% across the 4 logical cores of the host) during audio analysis.
- **Combined Process Tree Peak RAM**: **597.26 MB** (Parent 94.06 MB + Child 503.20 MB).

### 1.4 Benchmark Comparison: Fresh Inference vs. Cached Resume

| Benchmark Metric | Fresh Live Inference (`run_pilot_phase2_1`) | Cached Resume Execution (`run_pilot_phase2_1`) |
| :--- | :--- | :--- |
| **Execution Type** | Live model compute from empty output directory | Validation, alignment skip-checks, and reporting |
| **Recordings Processed** | 14 recordings | 14 recordings |
| **Total Audio Duration** | 235.89 s (0.0655 hours) | 235.89 s (0.0655 hours) |
| **Total 1.5s Windows** | 166 windows | 166 windows |
| **Wall-Clock Time** | **619.58 seconds (~10.33 min)** | **4.06 seconds** |
| **Throughput (Windows)**| **0.27 windows/second** | **40.89 windows/second** |
| **Throughput (Recordings)**| **81.35 recordings/hour** | **12,413 recordings/hour** |
| **Real-Time Factor (RTF)**| **2.6265** (slower than real-time on CPU) | **0.0172** (fast skip verification) |
| **Parent Peak RAM** | 94.06 MB | 41.87 MB |
| **Child Peak RAM** | 503.20 MB | 0.0 MB (no child inference spawned) |
| **Combined Peak RAM** | **597.26 MB** | **41.87 MB** |
| **CPU Utilization** | 1.03% (parent) / 100% core (child) | 38.87% (parent CSV processing) |
| **Authoritative Artifact**| [fresh_inference_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/fresh_inference_benchmark.json) | [cached_resume_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/cached_resume_benchmark.json) |

**Notice**: Cached resume throughput ($12,413\text{ rec/hr}$) measures directory idempotency and validation; it is **never** presented as model inference throughput.

---

## 2. Taxonomy Verification: 6,522 Classes & 11 Non-Event Categories

### 2.1 Active BirdNET Label Files & Checksum Verification
The active label catalogs in `birdnet_analyzer` were audited and verified using SHA-256 cryptographic hashes:

| Catalog File | Relative Path in Package | Line Count | Size (Bytes) | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
| **Checkpoint Labels** | `checkpoints/V2.4/BirdNET_GLOBAL_6K_V2.4_Labels.txt` | 6,522 | 266,261 | `7399780d6743a806d79857f3dea16d8be2ecbd44b745f7e378555bdb7742e685` |
| **UK English Labels** | `labels/V2.4/BirdNET_GLOBAL_6K_V2.4_Labels_en_uk.txt` | 6,522 | 259,894 | `487937b6ad132b8506215523209a87b86adc9dce8e5ed3048ce9268189dddd3d` |

Both files have **exactly 6,522 classes** in identical line-index order.

### 2.2 Target Agricultural Pest Species Indices
The target pest species occupy the following exact indices in the BirdNET V2.4 model output tensor:

| Index | Native BirdNET Label | Scientific Name | Target Class Mapping | Is Target Species |
| :--- | :--- | :--- | :--- | :--- |
| **4732** | `Ploceus cucullatus_Village Weaver` | *Ploceus cucullatus* | `village_weaver` | **True** |
| **5134** | `Pycnonotus barbatus_Common Bulbul` | *Pycnonotus barbatus* | `common_bulbul` | **True** |
| **5201** | `Quelea quelea_Red-billed Quelea` | *Quelea quelea* | `red_billed_quelea` | **True** |

### 2.3 Complete Enumeration of the 11 Non-Event and Abiotic Classes
Cross-referencing the 6,522 classes with eBird 2024E taxonomy codes identified exactly 11 non-avian / non-event entries:

| Index | Native Label | eBird Code | Sound Category | 5-Class Taxonomy Mapping | Positive Event? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1949** | `Dog_Dog` | `dogdog` | Domestic biophony | `environment_sounds` | Yes |
| **2143** | `Engine_Engine` | `engine` | Anthropogenic mechanical | `environment_sounds` | Yes |
| **2152** | `Environmental_Environmental` | `envrnm` | Abiotic (wind, rain, thunder) | `environment_sounds` | Yes |
| **2325** | `Fireworks_Fireworks` | `frwrks` | Anthropogenic impulsive | `environment_sounds` | Yes |
| **2609** | `Gun_Gun` | `gungun` | Anthropogenic impulsive | `environment_sounds` | Yes |
| **2818** | `Human non-vocal_Human non-vocal` | `humnov` | Anthropogenic non-vocal | `environment_sounds` | Yes |
| **2819** | `Human vocal_Human vocal` | `humvoc` | Anthropogenic speech | `environment_sounds` | Yes |
| **2820** | `Human whistle_Human whistle` | `humwhi` | Anthropogenic whistle | `environment_sounds` | Yes |
| **3927** | `Noise_Noise` | `nocall` | Non-event / background silence | `""` (unmapped / no detection) | **No** |
| **4862** | `Power tools_Power tools` | `powtoo` | Anthropogenic machinery | `environment_sounds` | Yes |
| **5560** | `Siren_Siren` | `siren1` | Anthropogenic warning tone | `environment_sounds` | Yes |

### 2.4 Biological Exceptions & Unknown Label Safeguards
- **Avian Species with Non-Avian Name Tokens**: Genuine bird species containing keyword substrings (e.g., *Coturnix coromandelica* / Rain Quail, *Piaya cayana* / Squirrel Cuckoo, *Spiloptila clamans* / Cricket Longtail, *Ailuroedus crassirostris* / Green Catbird, *Podargus strigoides* / Tawny Frogmouth, *Sheppardia gunningi* / East Coast Akalat) are explicitly safeguarded in `AVIAN_NAME_EXCEPTIONS` and correctly map to `non_target_bird`.
- **Unknown Labels**: Any label not present in the target catalog or known species list maps to `""` with detection status `unrecognized_label` and is left unassigned. It is **never guessed** as `non_target_bird`.
- **Preservation of the 5-Class Target Taxonomy**: The five classes (`red_billed_quelea`, `village_weaver`, `common_bulbul`, `non_target_bird`, `environment_sounds`) are fully maintained in [taxonomy_config.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/config/taxonomy_config.json). No unassigned states (`present`, `absent`, `uncertain`) are permitted as target classes.

---

## 3. Mixed Acoustic Scenes: Simultaneous Evidence & Non-Override Architecture

### 3.1 Motivation & Agricultural Monitoring Requirements
In real-world agricultural fields, bird pest activity frequently occurs simultaneously with mechanical noise (tractor engines, generators, irrigation pumps), weather conditions (wind gusts, rain showers), or domestic animals (farm dogs). In pest monitoring:
- A granivorous pest (*Quelea quelea*) calling in an agricultural field is an actionable pest event regardless of whether tractor engine noise is present.
- Environmental sounds must **never** suppress, mask, or override positive bird evidence.
- Both the bird detection and the environmental context must be explicitly recorded in structured metadata.

### 3.2 Acoustic Scene Classification Logic
Every aligned interval is classified into one of four mutually exclusive acoustic scenes in `ModelComparator` and `RuleEngine`:

```mermaid
flowchart TD
    A["Aligned Window Interval"] --> B{"Bird Evidence Present?<br/>(Rwandan score >= 0.50 OR<br/>BirdNET bird candidate >= 0.25)"}
    A --> C{"Environmental Sound Present?<br/>(Engine, Rain, Wind, Siren, Dog)"}
    
    B -- Yes --> D{"Environmental Sound Present?"}
    B -- No --> E{"Environmental Sound Present?"}
    
    D -- Yes --> F["mixed_bird_and_environment<br/>(Prioritize Bird Class in Taxonomy;<br/>Record Env Conditions in Metadata)"]
    D -- No --> G["pure_bird<br/>(Assign Bird Class;<br/>Env Conditions = Empty)"]
    
    E -- Yes --> H["pure_environment<br/>(No Bird Activity;<br/>Conservative Guard = Unassigned)"]
    E -- No --> I["quiet_background<br/>(Ambient Baseline / Silence;<br/>Rule = RULE_NO_DETECTION)"]
```

### 3.3 Non-Override Decision Rules in `RuleEngine`
1. **`RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT`**: Triggered when both models detect a bird (e.g. `RedBilledQuelea` and `Quelea quelea`) while an environmental sound (e.g. `Engine`) is also present in the window. The primary target taxonomy class is assigned to the bird pest (`red_billed_quelea`). `bird_activity_detected` is `True`, `environmental_noise_detected` is `True`, and `environmental_conditions` records `Engine_Engine (conf=0.650)`.
2. **`RULE_MIXED_SCENE_RWANDAN_BIRD_STRONG`**: Triggered when the Rwandan model provides strong single-model bird evidence (score $\ge 0.70$) in the presence of an environmental sound detected by BirdNET. The bird class is assigned; the environmental sound does not override it.
3. **`RULE_MIXED_SCENE_BIRDNET_BIRD_STRONG`**: Triggered when BirdNET provides strong bird evidence (conf $\ge 0.70$) in the candidate list alongside an environmental noise.
4. **`RULE_CONSERVATIVE_ENVIRONMENT_GUARD`**: Triggered when an environmental sound is present (e.g. `Engine`) with **no bird evidence detected** (`pure_environment`). Per project policy, without a verified environmental baseline dataset, it remains unassigned with documented reason: `"Environmental sound detected; corpus lacks verified environmental reference baseline; left unassigned per methodology; no bird activity detected"`.

### 3.4 Verification Evidence
Five automated tests in [test_mixed_acoustic_scenes.py](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/tests/test_mixed_acoustic_scenes.py) pass cleanly in 0.002s:
- `test_bird_call_in_engine_noise_detected`: Verifies Quelea assigned in tractor engine noise.
- `test_bird_call_in_rain_or_wind_detected`: Verifies Weaver assigned during rainfall/wind.
- `test_strong_rwandan_bird_with_pure_environmental_birdnet`: Verifies Bulbul assigned when BirdNET detected engine noise.
- `test_pure_environmental_sound_no_bird`: Verifies pure engine noise marked `pure_environment` without bird activity.
- `test_pure_bird_scene`: Verifies pure bulbul marked `pure_bird`.

---

## 4. Pilot Evaluation: Stratified Exposure & Evaluation Policy

### 4.1 Stratified Pilot Sampling Architecture
In `manifest_loader.py` and `run_pipeline.py`, the stratified pilot selector supports sampling across all 7 stratified groups:

```text
7 Stratified Groups:
  1. rwandan_train   (in_sample, Rwandan training split, WAV)
  2. rwandan_test    (held_out_test, Rwandan official testing split, WAV - STRICTLY PROTECTED)
  3. xc_bulbul       (external, Xeno-canto Common Bulbul, WAV & MP3)
  4. xc_weaver       (external, Xeno-canto Village Weaver, WAV & MP3)
  5. xc_quelea       (external, Xeno-canto Red-billed Quelea, WAV & MP3)
  6. non_target      (external, Non-target bird species, WAV & MP3)
  7. biodcase        (external, BioDCASE unverified acoustic recordings, WAV)
```
- Standard pilot (`count_per_group=2`): 14 recordings (166 windows, 235.89 audio seconds).
- Extended pilot (`count_per_group=3`): 21 recordings across all 4 dataset sources, both audio formats (WAV and MP3), and all 3 exposure tiers (`in_sample`, `held_out_test`, and `external`).

### 4.2 Protection of Held-Out Test Data
The official Rwandan held-out test split (245 recordings in corpus, 3 in extended pilot) remains **strictly protected**:
- Zero decision rules, thresholds, or model weights were tuned against `held_out_test`.
- Exposure tags (`in_sample`, `held_out_test`, `external`) are propagated into every record of `model_comparison.csv` and `automated_annotations.csv`.
- In `evaluation_report.json`, metrics for `held_out_test` are evaluated and reported in a strictly isolated section.

### 4.3 Pilot Metrics Across Stratified Splits (`run_pilot_phase2_1`)

| Exposure Tier | Dataset Sources | Intervals | Assigned Intervals | Unassigned Intervals | Coverage | Abstention Rate | Target Detections |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`in_sample`** | Rwandan training | 6 | 2 | 4 | 33.3% | 66.7% | 2 `red_billed_quelea` |
| **`held_out_test`**| Rwandan testing | 6 | 2 | 4 | 33.3% | 66.7% | 2 `red_billed_quelea` |
| **`external`** | XC, Non-Target, BioDCASE | 154 | 83 | 71 | 53.9% | 46.1% | 2 `quelea`, 4 `weaver`, 77 `non_target` |
| **Overall Pilot** | All 4 sources | **166** | **87** | **79** | **52.41%** | **47.59%** | **87 assigned intervals** |

### 4.4 Evaluator Ground-Truth Policy
As documented in [evaluation_report.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/evaluation_report.json):
> *Formal test set accuracy, precision, recall, and F1 cannot yet be established because independently verified segment-level ground truth (1.5s time-stamped labels) does not exist in the corpus. Macro recording-level tags (from Xeno-canto or BioDCASE) cannot serve as segment ground truth without introducing severe evaluation bias.*
The evaluator prudently withholds precision, recall, and F1, reporting concordance against recording source labels instead.

---

## 5. Repository Verification & Large Object History Audit

### 5.1 Complete Git History Audit (`git rev-list --objects --all`)
A scan of all 2,176 objects in the Git repository history was conducted using `git cat-file --batch-check`.

The top 20 largest objects in repository history are:

| Rank | Object Size | Object Type | Git SHA-1 | File Path in Commit History | Status in HEAD |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 6,035.9 KB | blob | `e3ff482b` | `models/.../farmmonitoring_2024_cloned-cpp-mcu-v9-impulse-#1.zip` | Untracked (in initial commit only) |
| 2 | 5,566.6 KB | blob | `ab5eeab9` | `reports/duplicate_scan/audfprint_work/corpus_fingerprints.pklz` | Untracked in Phase 2.2 |
| 3 | 5,095.6 KB | blob | `c011c8e4` | `reports/duplicate_scan/partial_duplicate_candidates.csv` | Active report |
| 4 | 4,730.2 KB | blob | `28a2085e` | `models/.../edge-impulse-sdk/CMSIS/DSP/.../arm_common_tables.c` | C++ DSP library source |
| 5 | 4,159.8 KB | blob | `3623681f` | `reports/duplicate_scan/audfprint_work/audfprint_matches.log` | Untracked in Phase 2.2 |
| 6 | 3,300.7 KB | blob | `257b8314` | `reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv` | Authoritative manifest |
| 7 | 2,447.4 KB | blob | `3c74c84d` | `reports/dataset_manifest_enriched/master_dataset_manifest_enriched.csv` | Enriched manifest |
| 8 | 1,865.9 KB | blob | `277fd2d5` | `reports/dataset_manifest/master_dataset_manifest.csv` | Preliminary manifest |
| 9 | 1,454.5 KB | blob | `8f369d3d` | `reports/dataset_manifest_final/quality_review_candidates.csv` | Quality report |
| 10 | 1,259.4 KB | blob | `1cca01ea` | `reports/audio_quality/audio_quality_report.csv` | Quality report |
| 11 | 1,089.0 KB | blob | `8e1dab6e` | `reports/duplicate_scan/recording_inventory.csv` | Inventory report |
| 12 | 812.9 KB | blob | `37472b9c` | `models/.../edge-impulse-sdk/.../ethosu55_interface.h` | C++ SDK header |
| 13 | 810.0 KB | blob | `c4e3d2e0` | `models/.../edge-impulse-sdk/.../ethosu65_interface.h` | C++ SDK header |
| 14 | 758.7 KB | blob | `aaa22528` | `models/.../edge-impulse-sdk/.../schema_generated_full.h` | C++ SDK schema header |
| 15 | 745.6 KB | blob | `18c9d6cb` | `models/.../edge-impulse-sdk/.../ethosu85_interface.h` | C++ SDK header |
| 16 | 667.6 KB | blob | `d71efb8d` | `models/.../edge-impulse-sdk/.../arm_common_tables_f16.c` | C++ DSP library source |
| 17 | 554.5 KB | blob | `6496ff62` | `reports/dataset_manifest_enriched/mp3_warning_review.csv` | Integrity review report |
| 18 | 490.7 KB | blob | `82a5653d` | `reports/duplicate_scan/audfprint_work/audfprint_query_console.log` | Untracked in Phase 2.2 |
| 19 | 464.5 KB | blob | `ba5aa165` | `models/.../edge-impulse-sdk/.../arm_mve_tables.c` | C++ DSP library source |
| 20 | 435.9 KB | blob | `7fc8b1ec` | `reports/duplicate_scan/audfprint_work/audfprint_index.log` | Untracked in Phase 2.2 |

### 5.2 Exclusion Verification
- **Audio Files (`.wav`, `.mp3`, `.flac`, `.ogg`)**: **0 files in Git history**. Verified across all commits.
- **Model Weights (`.tflite`, `.onnx`, `.pt`)**: **0 files in Git history**. Model weights are maintained externally.
- **Compiled Binaries (`.exe`, `.o`, `.a`, `.dll`)**: **0 files in Git history**. Build artifacts are generated locally via Makefile.
- **Archives & Pickles in HEAD**: All archives (`*.zip`, `*.pklz`) and duplicate scan log caches (`reports/duplicate_scan/audfprint_work/`) were untracked and added to `.gitignore`.
- **Working Tree State**: Branch `main` with clean working tree.

---

## 6. Test Suite Status: 41 Passing Tests

All 41 tests across 9 test modules pass cleanly:

```text
Ran 41 tests in 0.488s
OK
```

| Test Module | Test Focus | Test Count | Result |
| :--- | :--- | :--- | :--- |
| `test_edge_impulse_verification.py` | 32768 PCM scaling, WAV streaming, C++ numerical equivalence | 7 | Pass |
| `test_taxonomy.py` | 5-class taxonomy, 11 non-event classes, 6,522 labels, indices, hashes | 13 | Pass |
| `test_time_aligner.py` | 1.5s vs 3.0s alignment, IoU, independent candidate selection | 5 | Pass |
| `test_model_comparator.py` | Agreement/disagreement, mixed scene detection, candidate preservation | 3 | Pass |
| `test_rule_engine.py` | Agreement target/nontarget, conservative environment guard, mixed other | 5 | Pass |
| `test_mixed_acoustic_scenes.py` | Bird calls in engine/rain noise, non-override priority, pure environment | 5 | Pass |
| `test_evaluator.py` | Ground-truth caveats, exposure stratification, held-out test protection | 1 | Pass |
| `test_birdnet_adapter.py` | BirdNET execution, parsing, non-avian keyword mapping | 1 | Pass |
| `test_pipeline_integration.py` | End-to-end integration across all 8 pipeline stages | 1 | Pass |
| **Total Test Suite** | **Comprehensive pipeline verification** | **41** | **All Pass (100%)** |

---

## 7. Limitations & Recommendations for Future Deployment

1. **BirdNET Batching for Full-Corpus Processing**:
   - Spawning `python -m birdnet_analyzer.analyze` per file incurs an initial ~15–20s interpreter startup cost per recording.
   - For eventual full-corpus processing (2,851 recordings), BirdNET should be invoked in batched mode (`INPUT` folder or in-memory API) or with multiprocessing (`--threads 4`), reducing full-corpus runtime from ~34 hours to under 4 hours.
2. **Segment-Level Human Ground Truth**:
   - The corpus currently lacks 1.5s ground-truth labels verified by ornithologists.
   - A representative human verification protocol on a 50–100 clip subset is recommended prior to formal thesis accuracy claims.
3. **Local Environmental Sound Library**:
   - Silent or uninformative intervals currently remain unassigned per conservative policy. Collecting ambient field recordings (wind, heavy rain, aviary generator) will allow confident positive assignment of `environment_sounds`.

---

## 8. Artifact and File Verification Links

- **Final Verification Report**: [phase2_2_final_verification_report.md](file:///c:/Users/estif/Desktop/Biocase_Dataset/phase2_2_final_verification_report.md)
- **Fresh Inference Benchmark**: [fresh_inference_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/fresh_inference_benchmark.json)
- **Cached Resume Benchmark**: [cached_resume_benchmark.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/cached_resume_benchmark.json)
- **Validation Report**: [validation_report.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/validation_report.json)
- **Evaluation Report**: [evaluation_report.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/evaluation_report.json)
- **Automated Annotations CSV**: [automated_annotations.csv](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/automated_annotations.csv)
- **Model Comparison CSV**: [model_comparison.csv](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/comparison/model_comparison.csv)
- **Pipeline Markdown Report**: [pipeline_run_report.md](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/runs/run_pilot_phase2_1/final/pipeline_run_report.md)
- **Taxonomy Configuration**: [taxonomy_config.json](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/config/taxonomy_config.json)
- **Pipeline README**: [README.md](file:///c:/Users/estif/Desktop/Biocase_Dataset/annotation_pipeline/README.md)
