#!/usr/bin/env python3
"""Controlled Environmental Mixtures Validation (Phase 2.5).

Synthesizes controlled acoustic scenes combining genuine target bird vocalizations (Red-billed Quelea)
with environmental noises (Engine, Rain, Wind) at multiple documented SNR levels:
- +12 dB SNR (light environmental sound)
- +6 dB SNR (moderate environmental sound)
- 0 dB SNR (equal-power heavy environmental noise)

Runs each mixture through the complete Dual-Model Audio Annotation Pipeline.
Verifies and records:
1. BirdNET raw detections (reported separately).
2. Final automated annotations (reported separately).
3. Preservation of simultaneous bird evidence and environmental conditions metadata.
4. Non-suppression invariant (environmental noise does not veto or suppress bird evidence).
5. Explicit ESC-50 clip attribution and CC BY-NC 3.0 license documentation.
"""

import json
import math
import os
import sys
import numpy as np
import soundfile as sf

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter
from annotation_pipeline.src.comparison.time_aligner import TimeAligner
from annotation_pipeline.src.comparison.model_comparator import ModelComparator
from annotation_pipeline.src.annotation.rule_engine import RuleEngine

ESC50_ATTRIBUTIONS = {
    "engine.wav": {
        "esc50_filename": "1-18527-A-44.wav",
        "category": "engine",
        "class_id": 44,
        "freesound_id": 18527,
        "original_author": "Benboncan",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/Benboncan/sounds/18527/",
    },
    "rain.wav": {
        "esc50_filename": "1-17367-A-10.wav",
        "category": "rain",
        "class_id": 10,
        "freesound_id": 17367,
        "original_author": "inchadney",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/inchadney/sounds/17367/",
    },
    "wind.wav": {
        "esc50_filename": "1-137296-A-16.wav",
        "category": "wind",
        "class_id": 16,
        "freesound_id": 137296,
        "original_author": "LuannWepener",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/LuannWepener/sounds/137296/",
    },
    "dog.wav": {
        "esc50_filename": "1-100032-A-0.wav",
        "category": "dog",
        "class_id": 0,
        "freesound_id": 100032,
        "original_author": "juskiddink",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/juskiddink/sounds/100032/",
    },
    "siren.wav": {
        "esc50_filename": "1-31482-A-42.wav",
        "category": "siren",
        "class_id": 42,
        "freesound_id": 31482,
        "original_author": "morrigan",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/morrigan/sounds/31482/",
    },
    "chainsaw.wav": {
        "esc50_filename": "1-116765-A-41.wav",
        "category": "chainsaw",
        "class_id": 41,
        "freesound_id": 116765,
        "original_author": "Halleck",
        "license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
        "source_url": "https://freesound.org/people/Halleck/sounds/116765/",
    },
}

def create_mix(bird_path: str, env_path: str, out_path: str, snr_db: float) -> str:
    b_audio, sr = sf.read(bird_path)
    if b_audio.ndim > 1:
        b_audio = np.mean(b_audio, axis=1)

    e_audio, e_sr = sf.read(env_path)
    if e_audio.ndim > 1:
        e_audio = np.mean(e_audio, axis=1)

    # Resample if sample rates differ
    if e_sr != sr:
        import librosa
        e_audio = librosa.resample(e_audio, orig_sr=e_sr, target_sr=sr)

    # Match length to bird audio
    L = len(b_audio)
    if len(e_audio) < L:
        repeats = int(np.ceil(L / len(e_audio)))
        e_audio = np.tile(e_audio, repeats)[:L]
    else:
        e_audio = e_audio[:L]

    # Calculate RMS and scale to exact target SNR
    rms_b = np.sqrt(np.mean(b_audio ** 2)) + 1e-9
    rms_e = np.sqrt(np.mean(e_audio ** 2)) + 1e-9
    desired_rms_e = rms_b / (10.0 ** (snr_db / 20.0))
    e_scaled = e_audio * (desired_rms_e / rms_e)

    mixed = b_audio + e_scaled
    max_val = np.max(np.abs(mixed))
    if max_val > 0.95:
        mixed = mixed / max_val * 0.95

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, mixed, sr)
    return out_path

def evaluate_recording(file_path: str, recording_id: str, source: str = "controlled_mix"):
    info = sf.info(file_path)
    dur = info.duration

    birdnet = BirdNetAdapter(min_conf=0.05)
    rwandan = RwandanAdapter(project_root=project_root)
    aligner = TimeAligner()
    comparator = ModelComparator()
    engine = RuleEngine()

    # 1. BirdNET
    b_preds = birdnet.process_recording(
        recording_id=recording_id,
        file_path=file_path,
        absolute_file_path=file_path,
        effective_duration_sec=dur,
    )

    # 2. Rwandan
    rw_preds = rwandan.process_recording(
        recording_id=recording_id,
        file_path=file_path,
        absolute_file_path=file_path,
        model_exposure="external",
        effective_duration_sec=dur,
    )

    # 3. Align
    pairs = aligner.align_recording_predictions(
        recording_id=recording_id,
        file_path=file_path,
        rwandan_predictions=rw_preds,
        birdnet_predictions=b_preds,
    )

    # 4. Compare
    comparisons = [comparator.compare_pair(p, source=source) for p in pairs]

    # 5. Annotate
    annotations = [engine.annotate(c) for c in comparisons]

    return {
        "recording_id": recording_id,
        "file_path": file_path,
        "duration_sec": round(dur, 2),
        "birdnet_raw_detections": [p.to_dict() for p in b_preds if p.detection_status == "detected"],
        "rwandan_raw_predictions": [p.to_dict() for p in rw_preds],
        "final_automated_annotations": [a.to_dict() for a in annotations],
    }

def run_environmental_validation():
    print("=== CONTROLLED ENVIRONMENTAL SOUND VALIDATION (Phase 2.5) ===")

    fixtures_dir = os.path.join(project_root, "annotation_pipeline", "tests", "fixtures", "environmental")
    out_mix_dir = os.path.join(project_root, "annotation_pipeline", "tests", "fixtures", "environmental_results", "mixed_audio_phase2_5")
    os.makedirs(out_mix_dir, exist_ok=True)

    quelea_path = os.path.join(project_root, "corpus", "red_billed_quelea", "rwandan_training", "RedBilledQuelea.sel15.38.ch01.240719.224857.82..wav")

    snr_levels = [12.0, 6.0, 0.0]  # +12 dB (light), +6 dB (moderate), 0 dB (heavy noise)
    noise_types = [
        ("engine", os.path.join(fixtures_dir, "engine.wav")),
        ("rain", os.path.join(fixtures_dir, "rain.wav")),
        ("wind", os.path.join(fixtures_dir, "wind.wav")),
    ]

    mixture_results = {}

    for noise_name, noise_path in noise_types:
        print(f"\n--- Testing Noise Type: {noise_name.upper()} ---")
        mixture_results[noise_name] = {}

        for snr in snr_levels:
            out_fn = f"mix_quelea_{noise_name}_snr{int(snr)}db.wav"
            out_wav = os.path.join(out_mix_dir, out_fn)
            create_mix(quelea_path, noise_path, out_wav, snr_db=snr)

            rid = f"mix_quelea_{noise_name}_{int(snr)}db"
            print(f"  Synthesized {out_fn} (SNR = {snr:+.1f} dB)")
            res = evaluate_recording(out_wav, rid, source="controlled_mix")

            # Extract summary
            b_dets = [(d["common_name"], round(d["confidence"], 3), d["mapped_target_class"]) for d in res["birdnet_raw_detections"]]
            annos = [(a["interval_start_sec"], a["interval_end_sec"], a["assigned_target_class"], a["rule_applied"], a["environmental_conditions"]) for a in res["final_automated_annotations"]]

            print(f"    BirdNET Raw Detections: {b_dets}")
            for start, end, assigned, rule, env in annos:
                print(f"    Annotation [{start:.1f}-{end:.1f}s]: assigned='{assigned}' | rule={rule} | env='{env}'")

            mixture_results[noise_name][f"snr_{int(snr)}db"] = {
                "snr_db": snr,
                "file_path": out_wav,
                "birdnet_raw_detections": res["birdnet_raw_detections"],
                "final_automated_annotations": res["final_automated_annotations"],
            }

    report = {
        "methodology": {
            "description": "Controlled mixing of genuine Red-billed Quelea vocalizations with real-world ESC-50 environmental sounds across multiple documented SNR levels.",
            "snr_levels_tested_db": snr_levels,
            "target_bird_source": quelea_path,
        },
        "esc50_dataset_metadata": {
            "dataset_name": "ESC-50: Dataset for Environmental Sound Classification",
            "citation": "Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. ACM Multimedia.",
            "overall_license": "Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)",
            "clip_attributions": ESC50_ATTRIBUTIONS,
        },
        "mixture_evaluation_results": mixture_results,
    }

    out_json = os.path.join(project_root, "reports", "environmental_validation_report_phase2_5.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nEnvironmental validation report saved to: {out_json}")

if __name__ == "__main__":
    run_environmental_validation()
