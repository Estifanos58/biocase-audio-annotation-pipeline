import os
import sys
import shutil
import tempfile
import csv
import json
import soundfile as sf
import numpy as np

project_root = 'C:/Users/estif/Desktop/Biocase_Dataset'
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from annotation_pipeline.src.birdnet.birdnet_adapter import BirdNetAdapter
from annotation_pipeline.src.rwandan.rwandan_adapter import RwandanAdapter
from annotation_pipeline.src.comparison.time_aligner import TimeAligner
from annotation_pipeline.src.comparison.model_comparator import ModelComparator
from annotation_pipeline.src.annotation.rule_engine import RuleEngine

project_root = 'C:/Users/estif/Desktop/Biocase_Dataset'
fixtures_dir = os.path.join(project_root, 'annotation_pipeline/tests/fixtures/environmental')
results_dir = os.path.join(project_root, 'annotation_pipeline/tests/fixtures/environmental_results')
os.makedirs(results_dir, exist_ok=True)

# Initialize pipeline components
birdnet = BirdNetAdapter(min_conf=0.05)
rwandan = RwandanAdapter()
aligner = TimeAligner()
comparator = ModelComparator()
engine = RuleEngine()

def run_pipeline_on_file(file_path: str, recording_id: str, source: str = "esc50"):
    info = sf.info(file_path)
    dur = info.duration
    
    # 1. BirdNET
    b_preds = birdnet.process_recording(
        recording_id=recording_id,
        file_path=file_path,
        absolute_file_path=file_path,
        effective_duration_sec=dur
    )
    
    # 2. Rwandan
    rw_preds = rwandan.process_recording(
        recording_id=recording_id,
        file_path=file_path,
        absolute_file_path=file_path,
        model_exposure="external",
        effective_duration_sec=dur
    )
    
    # 3. Align
    pairs = aligner.align_recording_predictions(
        recording_id=recording_id,
        file_path=file_path,
        rwandan_predictions=rw_preds,
        birdnet_predictions=b_preds
    )
    
    # 4. Compare
    comparisons = [comparator.compare_pair(p, source=source) for p in pairs]
    
    # 5. Annotate
    annotations = [engine.annotate(c) for c in comparisons]
    
    return {
        'recording_id': recording_id,
        'duration_sec': round(dur, 2),
        'birdnet_preds': [p.to_dict() for p in b_preds if p.detection_status == 'detected'],
        'rwandan_preds': [p.to_dict() for p in rw_preds],
        'annotations': [a.to_dict() for a in annotations]
    }

print("=== 1. TESTING PURE ENVIRONMENTAL REAL-WORLD RECORDINGS (ESC-50) ===")
env_tests = ['dog.wav', 'engine.wav', 'siren.wav', 'chainsaw.wav', 'rain.wav', 'wind.wav']
env_results = {}

for fn in env_tests:
    p = os.path.join(fixtures_dir, fn)
    rid = f"pure_{os.path.splitext(fn)[0]}"
    print(f"\n--- Testing {rid} ({fn}) ---")
    res = run_pipeline_on_file(p, rid, source="esc50")
    env_results[rid] = res
    print(f"  Duration: {res['duration_sec']}s")
    print(f"  BirdNET detected: {[(bp['scientific_name'], bp['common_name'], round(bp['confidence'], 3), bp['mapped_target_class']) for bp in res['birdnet_preds']]}")
    print(f"  Rwandan winning classes: {[rp['winning_class'] for rp in res['rwandan_preds']]}")
    for a in res['annotations']:
        print(f"  Annotation [{a['interval_start_sec']}-{a['interval_end_sec']}s]: assigned='{a['assigned_target_class']}' | rule={a['rule_applied']} | scene={a['acoustic_scene_type']} | env_noise={a['environmental_conditions']}")

print("\n=== 2. CREATING & TESTING CONTROLLED MIXED BIRD/ENVIRONMENT RECORDINGS ===")
# Create mixed audio: Quelea + Engine, and Weaver + Dog
mixed_dir = os.path.join(results_dir, "mixed_audio")
os.makedirs(mixed_dir, exist_ok=True)

# Quelea audio from corpus: red_billed_quelea/rwandan_training/RedBilledQuelea.sel15.38.ch01.240719.224857.82..wav
quelea_path = os.path.join(project_root, 'corpus/red_billed_quelea/rwandan_training/RedBilledQuelea.sel15.38.ch01.240719.224857.82..wav')
engine_path = os.path.join(fixtures_dir, 'engine.wav')
dog_path = os.path.join(fixtures_dir, 'dog.wav')

def create_mix(bird_path, env_path, out_path, snr_db=6.0):
    b_audio, sr = sf.read(bird_path)
    if b_audio.ndim > 1: b_audio = np.mean(b_audio, axis=1)
    
    e_audio, e_sr = sf.read(env_path)
    if e_audio.ndim > 1: e_audio = np.mean(e_audio, axis=1)
    
    # Resample env if necessary to match bird sr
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
        
    # Scale amplitudes based on SNR
    rms_b = np.sqrt(np.mean(b_audio ** 2)) + 1e-9
    rms_e = np.sqrt(np.mean(e_audio ** 2)) + 1e-9
    desired_rms_e = rms_b / (10 ** (snr_db / 20.0))
    e_scaled = e_audio * (desired_rms_e / rms_e)
    
    mixed = b_audio + e_scaled
    # Normalize to avoid clipping
    max_val = np.max(np.abs(mixed))
    if max_val > 0.95:
        mixed = mixed / max_val * 0.95
        
    sf.write(out_path, mixed, sr)
    return out_path

mix_quelea_engine = os.path.join(mixed_dir, "mix_quelea_engine_snr6db.wav")
create_mix(quelea_path, engine_path, mix_quelea_engine, snr_db=6.0)

print(f"\n--- Testing Mixed Scene: Quelea + Engine (SNR +6 dB) ---")
res_mix = run_pipeline_on_file(mix_quelea_engine, "mix_quelea_engine", source="controlled_mix")
print(f"  Duration: {res_mix['duration_sec']}s")
print(f"  BirdNET detected: {[(bp['common_name'], round(bp['confidence'], 3), bp['mapped_target_class']) for bp in res_mix['birdnet_preds']]}")
print(f"  Rwandan winning: {[rp['winning_class'] for rp in res_mix['rwandan_preds']]}")
for a in res_mix['annotations']:
    print(f"  Annotation [{a['interval_start_sec']}-{a['interval_end_sec']}s]: assigned='{a['assigned_target_class']}' | rule={a['rule_applied']} | scene={a['acoustic_scene_type']} | env_noise={a['environmental_conditions']}")

# Save complete validation output
validation_summary = {
    'pure_environmental_results': env_results,
    'mixed_scene_result': res_mix
}

with open(os.path.join(results_dir, "environmental_validation_report.json"), "w") as f:
    json.dump(validation_summary, f, indent=2)

print("\nEnvironmental validation finished and report exported.")
