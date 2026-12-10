"""Single-WAV inference script for the Phase 6B 4-class audio baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from annotation_pipeline.src.training.features import FeatureConfig, extract_log_mel_from_wav
from annotation_pipeline.src.training.model import CompactLogMelCNN2D


def infer_single_wav(wav_path: str, checkpoint_path: str, norm_stats_path: str) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    f_dict = ckpt["feature_config"]
    m_dict = ckpt["model_config"]
    classes = list(ckpt["classes"])

    f_cfg = FeatureConfig(
        sample_rate_hz=int(f_dict["sample_rate_hz"]),
        expected_samples=int(f_dict["expected_samples"]),
        n_fft=int(f_dict["n_fft"]),
        hop_length=int(f_dict["hop_length"]),
        n_mels=int(f_dict["n_mels"]),
        fmin_hz=float(f_dict["fmin_hz"]),
        fmax_hz=float(f_dict["fmax_hz"]),
        power=float(f_dict["power"]),
        log_eps=float(f_dict["log_eps"]),
        center=bool(f_dict.get("center", True)),
    )
    feat = extract_log_mel_from_wav(wav_path, f_cfg)
    stats = np.load(norm_stats_path)
    feat_norm = (feat - stats["mean"].astype(np.float32)) / stats["std"].astype(np.float32)

    model = CompactLogMelCNN2D(
        num_classes=int(m_dict["num_classes"]),
        channels=m_dict["channels"],
        dropout_conv=m_dict["dropout_conv"],
        dropout_head=float(m_dict["dropout_head"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(feat_norm).unsqueeze(0).unsqueeze(0)
        probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()

    pred_idx = int(np.argmax(probs))
    return {
        "wav_path": wav_path,
        "predicted_class": classes[pred_idx],
        "probabilities": {c: round(float(probs[i]), 6) for i, c in enumerate(classes)},
        "disclaimer": "Model trained on machine-generated silver labels; not calibrated field accuracy.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6B Single-WAV Inference")
    parser.add_argument("--wav", required=True, help="Path to 32kHz mono 1.5s WAV file")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--norm-stats", required=True, help="Path to norm_stats.npz")
    args = parser.parse_args(argv)
    res = infer_single_wav(args.wav, args.checkpoint, args.norm_stats)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
