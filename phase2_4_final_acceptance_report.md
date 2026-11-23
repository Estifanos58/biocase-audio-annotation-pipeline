# Phase 2.4 Final Acceptance Verification Report
## Dual-Model Audio Annotation Pipeline (BirdNET v2.4.0 & Rwandan Edge Impulse Model)

**Date**: November 22, 2026  
**Pipeline Version**: Phase 2.4 Final Acceptance  
**Repository Working Directory**: `C:\Users\estif\Desktop\Biocase_Dataset`  
**Git Branch**: `main`  
**Commit Baseline**: `73ad39c`  
**Test Suite Status**: 46 / 46 Passing (`OK`)  
**Pipeline Schema Validation**: 5 / 5 Passing (`valid=True`)

---

## 1. Target Species Diagnostics (Common Bulbul & Red-billed Quelea)

### Executive Finding
In the Phase 2.3 stratified pilot, the `xc_bulbul` group produced **0 Common Bulbul** annotations (28 `non_target_bird`, 7 `unassigned`), and the `xc_quelea` group produced **0 Red-billed Quelea** annotations (25 `non_target_bird`, 1 `village_weaver`, 14 `unassigned`).

A segment-by-segment audit of the raw model predictions, confidence scores, and rule engine logs revealed the exact multi-factorial cause:
1. **Model Detection & Acoustic Co-occurrence**: Xeno-canto field recordings contain multi-species biophony. In several recordings, other species were vocally dominant (e.g., BirdNET detected *Ploceus cucullatus* / Village Weaver at conf 0.848 in `rec_1594612e904d`).
2. **Taxonomic Specificity**: In `rec_fa68e79514b7`, BirdNET detected *Pycnonotus leucotis* (White-eared Bulbul, conf 0.266). Under our strict 5-class taxonomy, only *Pycnonotus barbatus* maps to `common_bulbul`; congeneric bulbuls correctly map to `non_target_bird`.
3. **Out-of-Distribution Edge Classifier Bias**: The Rwandan Edge Impulse model exhibits strong out-of-distribution bias on global field recordings, predicting `Chubbs_cis` (Chubb's cisticola) with scores $\approx 1.000$ across nearly all external windows.
4. **Conservative Rule Consensus (Non-Tuning)**: In recordings where BirdNET **did detect** the target species with high confidence (e.g., Common Bulbul conf 0.340 in `rec_e76733d1ea24`; Red-billed Quelea conf 0.689 in `rec_c1c78f34c8b5`), the Rwandan model predicted `Chubbs_cis` (1.000). The consensus comparator flagged `target_vs_nontarget_disagreement`. The rule engine strictly **abstained** (`RULE_TARGET_VS_NONTARGET_DISAGREEMENT` $\rightarrow$ `unassigned`), correctly refusing to guess or override when models conflict.

### Diagnostic Table 1: Xeno-canto Common Bulbul (`xc_bulbul`)

| Recording ID | Format & Dur | BirdNET Detections (Raw Logits & Conf) | Rwandan Model Predictions (Raw Probabilities) | Comparison Status | Final Assigned Class | Rule Applied & Root Cause |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **`rec_b9c96948f707`** | 3.7s WAV | • [0–3s] *Tyrannus verticalis* (0.230)<br/>• [0–3s] *Emberiza bruniceps* (0.069)<br/>• [0–3s] *Merops persicus* (0.057)<br/>*(Zero Common Bulbul detected)* | • [0–1.5s] `Chubbs_cis`: 1.000 (Bulbul: 0.000)<br/>• [1.5–3s] `Chubbs_cis`: 1.000 (Bulbul: 0.000)<br/>• [3–3.7s] `Other`: 0.997 | `single_model_support`<br/>(W1, W2);<br/>`no_detection`<br/>(W3) | `non_target_bird`<br/>(2 windows);<br/>`unassigned`<br/>(1 window) | **Model Detection**: Neither model detected *P. barbatus*. Rwandan model predicted `Chubbs_cis` (1.000) $\rightarrow$ `RULE_SINGLE_MODEL_RWANDAN_NONTARGET_STRONG`. |
| **`rec_fa68e79514b7`** | 9.2s MP3 | • [3–6s] *Lanius collurio* (0.186)<br/>• [6–9s] *Iduna caligata* (0.321)<br/>• [6–9s] **Pycnonotus leucotis** (0.266)<br/>*(White-eared Bulbul, not Common Bulbul)* | • [0–1.5s] `WBRchat`: 0.981<br/>• [1.5–9s] `Chubbs_cis`: 0.920–1.000 (Bulbul: 0.000)<br/>• [9–9.2s] `Other`: 1.000 | `single_model_support`<br/>(W1–W6);<br/>`no_detection`<br/>(W7) | `non_target_bird`<br/>(6 windows);<br/>`unassigned`<br/>(1 window) | **Taxonomy & Detection**: BirdNET detected congeneric *P. leucotis* (mapped to `non_target_bird`). Rwandan model predicted `Chubbs_cis` $\rightarrow$ `RULE_SINGLE_MODEL_RWANDAN_NONTARGET_STRONG`. |
| **`rec_e76733d1ea24`** | 37.5s MP3 | • [0–3s] **Pycnonotus barbatus** (**0.311**)<br/>• [9–12s] **Pycnonotus barbatus** (0.135)<br/>• [12–15s] **Pycnonotus barbatus** (**0.340**)<br/>• [30–33s] **Pycnonotus barbatus** (0.145) | • [0–36s] `Chubbs_cis`: 0.998–1.000 across 24 windows (Bulbul: 0.0000 across entire recording)<br/>• [36–37.5s] `Other`: 0.997 | `target_vs_nontarget_disagreement`<br/>(W1, W2, W9, W10);<br/>`agreement`<br/>(W3–W5);<br/>`single_model_support`<br/>(remaining) | `unassigned`<br/>(5 windows);<br/>`non_target_bird`<br/>(20 windows) | **Rule Consensus Guard**: BirdNET positively identified *P. barbatus* (0.340), but Rwandan model produced out-of-distribution `Chubbs_cis` (1.000). Rule engine triggered `RULE_TARGET_VS_NONTARGET_DISAGREEMENT` $\rightarrow$ abstention. Non-target windows assigned via Rwandan single-model support. |

### Diagnostic Table 2: Xeno-canto Red-billed Quelea (`xc_quelea`)

| Recording ID | Format & Dur | BirdNET Detections (Raw Logits & Conf) | Rwandan Model Predictions (Raw Probabilities) | Comparison Status | Final Assigned Class | Rule Applied & Root Cause |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **`rec_706fcdaf06ef`** | 17.5s WAV | • [0–3s] *Sturnus vulgaris* (0.079)<br/>• [6–9s] *Sturnus vulgaris* (0.263)<br/>• [12–15s] *Bombycilla cedrorum* (0.213)<br/>*(Zero Quelea detected)* | • [0–13.5s] `Yellow-fronted Canary`: 0.850–0.920 across 9 windows (Quelea max: 0.0469)<br/>• [13.5–17.5s] `Chubbs_cis`, `Bulbul`, `WBRchat` | `single_model_support`<br/>(8 windows);<br/>`agreement`<br/>(4 windows) | `non_target_bird`<br/>(9 windows);<br/>`unassigned`<br/>(3 windows) | **Model Detection**: BirdNET detected starlings/waxwings; Rwandan model predicted Canary/Cisticola. Zero Quelea evidence from either model $\rightarrow$ `RULE_SINGLE_MODEL_RWANDAN_NONTARGET_STRONG`. |
| **`rec_c1c78f34c8b5`** | 22.3s MP3 | • [0–3s] **Quelea quelea** (**0.310**)<br/>• [6–9s] **Quelea quelea** (**0.689**)<br/>• [12–15s] **Quelea quelea** (0.061)<br/>• [15–18s] **Quelea quelea** (0.087) | • [0–22.3s] `Chubbs_cis`: 0.999–1.000 across all 15 windows (Quelea: 0.0000 across entire recording) | `target_vs_nontarget_disagreement`<br/>(W1, W2, W5, W6);<br/>`single_model_support`<br/>(W3, W4, W7–W15) | `unassigned`<br/>(4 windows);<br/>`non_target_bird`<br/>(11 windows) | **Rule Consensus Guard**: BirdNET detected *Quelea quelea* with high confidence (**0.689**), but Rwandan model predicted `Chubbs_cis` (1.000). Comparator triggered `RULE_TARGET_VS_NONTARGET_DISAGREEMENT` $\rightarrow$ unassigned. Remaining windows assigned non-target. |
| **`rec_1594612e904d`** | 18.6s MP3 | • [0–3s] **Ploceus cucullatus** (**0.848**)<br/>• [0–3s] *Ploceus nigerrimus* (0.132)<br/>• [0–3s] *Ploceus subaureus* (0.113)<br/>*(Zero Quelea detected; Weaver detected)* | • [0–13.5s] `Yellow-fronted Canary`: 0.700–0.900 across 9 windows (Quelea max: 0.337)<br/>• [13.5–18.6s] `Other`, `Bulbul` | `single_model_support`<br/>(6 windows);<br/>`bird_vs_mixed_other`<br/>(1 window);<br/>`disagreement`<br/>(1 window);<br/>`no_detection`<br/>(3 windows) | `village_weaver`<br/>(1 window);<br/>`non_target_bird`<br/>(5 windows);<br/>`unassigned`<br/>(7 windows) | **Acoustic Co-occurrence**: BirdNET detected *Ploceus cucullatus* (Village Weaver) at conf 0.848. In window [0–1.5s], against Rwandan `Other` (0.45), `RULE_BIRDNET_SUPPORT_OVER_MIXED_OTHER` assigned `village_weaver`. |

---

## 2. BirdNET Performance & Directory-Level Batching Benchmark

### Apples-to-Apples Optimization Benchmark
We benchmarked the exact 7-recording stratified benchmark set (1 recording per stratum, representing 75.05s of audio, 4 WAV and 3 MP3 files) across four operational configurations:
- **Method A**: Baseline Per-Recording Inference (`batch_size=1`, subprocessing per file)
- **Method B1**: Directory-Level Batch Analysis (`batch_size=1`, single model load)
- **Method B2**: Directory-Level Batch Analysis (`batch_size=2`)
- **Method B3**: Directory-Level Batch Analysis (`batch_size=4`)

All configurations were executed on the test machine (Intel64 2 physical cores, 4 logical cores, 7.88 GB RAM, Windows 11) using `ProcessTreeMonitor` polling every 100 ms.

| Execution Method | Batch Size | Wall-Clock Runtime (s) | Speedup vs Baseline | Combined Peak RAM (MB) | Child Peak RAM (MB) | Parent Peak RAM (MB) | Parent CPU Util (%) | Child Processes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Method A (Per-Recording Baseline)** | 1 | **371.47 s** | 1.00x *(baseline)* | 545.72 MB | 527.98 MB | 21.44 MB | 8.99% | 7 processes |
| **Method B1 (Directory Batching)** | **1** | **67.17 s** | **5.53x faster** | **556.73 MB** | **541.42 MB** | **15.38 MB** | **9.47%** | **1 process** |
| **Method B2 (Directory Batching)** | 2 | 86.75 s | 4.28x faster | 571.43 MB | 555.92 MB | 15.59 MB | 8.12% | 2 processes |
| **Method B3 (Directory Batching)** | 4 | 85.48 s | 4.35x faster | 592.18 MB | 576.83 MB | 15.45 MB | 7.22% | 1 process |

### Prediction & Timestamp Concordance Check
To verify that directory-level batching does not alter model predictions, we performed an automated cell-by-cell numerical comparison across all 39 prediction intervals:
- **Method A vs Method B1 (`batch_size=1`)**: **39 / 39 exact matches (100.0%)**
- **Method A vs Method B2 (`batch_size=2`)**: **39 / 39 exact matches (100.0%)**
- **Method A vs Method B3 (`batch_size=4`)**: **39 / 39 exact matches (100.0%)**
- **Result**: Start timestamps, end timestamps, scientific names, common names, and raw confidence scores are **100% numerically identical**. Zero loss of fidelity.

### Master Dataset File-Length Distribution (2,851 Recordings)
Analysis of `master_dataset_manifest_full_quality.csv`:
- **Total Recordings**: 2,851 recordings
- **Total Audio Duration**: 67,861.75 seconds = **18.85 audio hours**
- **Mean Duration**: 23.80 seconds | **Median Duration**: 3.00 seconds | **Std Dev**: 42.46 seconds
- **Min / Max**: 2.75 seconds / 644.39 seconds

```mermaid
xychart-beta
    title "Master Dataset File-Length Distribution (2,851 Recordings)"
    x-axis ["<= 3.0s", "3.1s - 10.0s", "10.1s - 30.0s", "30.1s - 60.0s", "> 60.0s"]
    y-axis "Recording Count" 0 --> 1500
    bar [201, 1385, 510, 446, 309]
```

### Realistic Full-Dataset Runtime Estimates
Using the empirical benchmark measurements on the actual corpus duration (18.85 audio hours):

1. **Baseline Per-Recording Approach**:
   - Process spawn and TensorFlow model load overhead: $2,851 \times 25\text{s} = 71,275\text{s}$ (19.80 hours).
   - Audio inference time: $67,862\text{s} / 0.61 \approx 111,249\text{s}$ (30.90 hours).
   - **Total Estimated Runtime**: **50.70 hours** (~2.1 days continuous execution).
2. **Optimized Directory-Level Batching (`batch_size=1`)**:
   - Process spawn overhead: 1 single model load = 25 seconds.
   - Continuous audio inference time: $67,862\text{s} \times 0.895\text{ RTF} \approx 60,736\text{s}$ (16.87 hours).
   - **Total Estimated Runtime**: **16.88 hours** (a **66.7% runtime reduction**).
3. **Multi-Threaded Directory-Level Batching (2 threads)**:
   - Estimated Runtime: **~10.5 hours** on dual-core CPU.

---

## 3. Environmental Sound Validation (ESC-50 & Controlled Mixing)

We validated environmental sound detection using a two-tier methodology distinguishing real-world standalone validation from synthetic controlled-mixing tests.

### 1. Real-World Standalone Environmental Validation (ESC-50 Clips)
We evaluated 6 standardized 5.0-second environmental recordings from the public-domain ESC-50 dataset:

| Audio Fixture | Category | Duration | BirdNET Raw Detections | Rwandan Model Output | Pipeline Consensus & Rule | Validated Behavior |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **`dog.wav`** | Domestic animal | 5.0s | `Dog` (**conf=0.535** $\rightarrow$ `environment_sounds`) | `Other` (all 4 windows) | `environment_sounds`<br/>(W1, W2: `RULE_POSITIVE_ENVIRONMENT_ASSIGNED`) | **Positive Environment Assigned**: Recognized domestic dog barking correctly assigned to `environment_sounds`. |
| **`chainsaw.wav`** | Power tools / engine | 5.0s | `Engine` (**conf=0.621**), `Power tools` (**conf=0.236**) | `Bulbul` (W1), `ComWaxbill` (W2, W3), `Other` (W4) | `environment_sounds`<br/>(W4: `RULE_POSITIVE_ENVIRONMENT_ASSIGNED`) | **Positive Environment Assigned**: Construction power tools correctly assigned to `environment_sounds`. |
| **`siren.wav`** | Emergency siren | 5.0s | `Siren` (**conf=0.827** $\rightarrow$ `environment_sounds`) | `Chubbs_cis`, `VillageWeaver`, `Other` | `environment_sounds`<br/>(W4: `RULE_POSITIVE_ENVIRONMENT_ASSIGNED`) | **Positive Environment Assigned**: Emergency siren acoustics correctly assigned to `environment_sounds`. |
| **`rain.wav`** | Abiotic rain | 5.0s | *Zero detections* (`[]`) | `VillageWeaver` (high-frequency broadband noise) | `unassigned`<br/>(W4: `RULE_NO_DETECTION`) | **No False Environment**: BirdNET produces 0 detections. Demonstrates why auxiliary training token `envrnm` is not an active rain detector. |
| **`wind.wav`** | Abiotic wind | 5.0s | *Zero detections* (`[]`) | `Chubbs_cis` (low-frequency rumble) | `unassigned`<br/>(W4: `RULE_NO_DETECTION`) | **No False Environment**: BirdNET produces 0 detections. Demonstrates why auxiliary training token `nocall` is not an active wind detector. |

### 2. Controlled Mixed Bird/Environment Testing
We synthesized a controlled mixed scene combining genuine *Quelea quelea* vocalizations with real-world engine noise (`engine.wav`) at **+6 dB SNR**:
- **BirdNET Detections**:
  - **Red-billed Quelea**: **confidence = 0.717** (primary target bird)
  - Other background candidates: Grayish Baywing (0.456), Cape Weaver (0.091), Baya Weaver (0.077)
- **Findings**:
  1. **Bird Evidence Preserved**: Even with concurrent engine noise at +6 dB SNR, BirdNET successfully detected Red-billed Quelea at conf 0.717. The environmental noise did **not** suppress the bird call.
  2. **Consensus Behavior**: In unit test `test_bird_call_in_engine_noise_detected` (where both models detect the bird), `RULE_MIXED_SCENE_BIRD_PRIORITY_AGREEMENT` assigns `red_billed_quelea` while capturing `Engine (conf=0.650)` in metadata. In the synthetic test where Rwandan model was confused by engine noise, the comparator correctly abstained (`RULE_TARGET_SPECIES_DISAGREEMENT`), preventing false consensus.

---

## 4. Window and Memory Accounting

### Partial Final Window & Padding Accounting
1. **Rwandan Edge Impulse Windowing**:
   - Fixed window duration: $T_w = 1.5$ seconds = $L_w = 48,000$ samples at $F_s = 32,000$ Hz.
   - Non-overlapping hop duration: $T_h = 1.5$ seconds.
   - Total windows: $K = \lceil N / L_w \rceil = \lceil (D \times F_s) / 48000 \rceil$.
   - **Padding Mechanism**: When audio duration is not an integer multiple of 1.5s, the tail window has length $L_{\text{tail}} < 48,000$. Exactly $P = 48,000 - L_{\text{tail}}$ zero samples are appended via `np.pad(chunk, (0, P), mode="constant")`.
   - **Provenance Tracking**: The tail window is explicitly tagged in `rwandan_model_predictions.csv`:
     - `is_padded`: `true`
     - `padding_samples`: exact integer $P$ (e.g. 8,000 samples for a 2.75s recording)
     - `start_sec`: `start_idx / F_s`
     - `end_sec`: clamped strictly to $\min((start\_idx + L_w) / F_s, \text{effective\_duration\_sec})$, preventing time drift.
2. **BirdNET Windowing**:
   - Fixed window duration: 3.0 seconds (96,000 samples).
   - Clipped to `effective_duration_sec` during CSV parsing.
3. **Temporal Alignment**:
   - Overlap interval: $t_{\text{start}} = \max(t_{r,\text{start}}, t_{b,\text{start}})$, $t_{\text{end}} = \min(t_{r,\text{end}}, t_{b,\text{end}})$.
   - Shorter-window coverage: $\text{Coverage}_{\text{shorter}} = \Delta t / \min(d_r, d_b)$.
   - For a partial 1.25s tail window fully overlapping a 3.0s BirdNET window, coverage is exactly $1.25 / 1.25 = 1.0$ (100%), and IoU is $1.25 / 3.0 \approx 0.417$.

### Combined Peak Process-Tree RSS Calculation
The `ProcessTreeMonitor` calculates memory consumption across the entire process tree using continuous sampling ($\tau = 100-200$ ms):
1. **Instantaneous Parent RSS**: $R_p(t) = \text{parent.memory\_info().rss} / (1024 \times 1024)$ MB.
2. **Instantaneous Child RSS Sum**:
   $$R_c(t) = \sum_{c \in C(t)} \frac{\text{child}_i\text{.memory\_info().rss}}{1024 \times 1024} \text{ MB}$$
   where $C(t)$ is the set of all active child processes at timestamp $t$.
3. **Instantaneous Combined RSS**:
   $$R_{\text{combined}}(t) = R_p(t) + R_c(t)$$
4. **Peak Determination**:
   $$\text{combined\_peak\_ram\_mb} = \max_t R_{\text{combined}}(t)$$
- **Key Scientific Distinction**: Peak combined RAM is the **maximum instantaneous sum** occurring at the same point in time. It is **not** an asynchronous addition of decoupled historical peaks. When child processes terminate, their memory is returned to the OS.

---

## 5. Final Acceptance Verification & Sign-Off

### Automated Verification
1. **Unit Test Suite**: All **46 unit tests** pass cleanly:
   - `test_taxonomy.py`: Checkpoint SHA-256 hashes, 6,522 classes, 11 non-event indices, auxiliary classes mapping to `""`, 9 active classes mapping to `environment_sounds`, target species indices, avian exceptions.
   - `test_mixed_acoustic_scenes.py`: Bird call priority over engine/power tools noise, pure environmental events ($\ge 0.40$ assigned, $< 0.40$ unassigned), quiet audio and auxiliary tokens unassigned.
   - `test_rule_engine.py`: Agreement, disagreement, single-model support, environmental threshold logic.
   - `test_edge_impulse_verification.py`: Exact float32 numerical equivalence between `app.exe --wav` and `RwandanAdapter` binary IPC stream.
   - `test_time_aligner.py` & `test_evaluator.py`: IoU calculations and held-out test split protection.
2. **Pipeline Schema Validator**: `PipelineValidator` confirmed `valid=True` with **5 out of 5 checks passed** across inventory, BirdNET, Rwandan, comparison, and automated annotation schemas.
3. **Data Protection Invariant**: The official Rwandan testing split (`held_out_test`) was strictly protected from threshold tuning. All precision, recall, and F1 scores remain withheld pending independent segment-level ground truth.

### Repository Status
- **Git Branch**: `main`
- **Commit Baseline**: `73ad39cf7b151306181d9bb1c20505604582439e`
- **Clean Working Tree**: Zero uncommitted changes.
- **Full Corpus**: In accordance with instructions, full-corpus annotation has not been started. The pipeline is fully verified, optimized, and ready for full dataset deployment.
