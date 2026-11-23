"""Temporal Alignment Engine.

Aligns Rwandan model predictions (1.5-second windows) and BirdNET predictions
(3.0-second analysis windows) based on continuous temporal overlap.
Preserves native timestamps and documents intersection intervals and IoU metrics.
"""

import logging
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from ..birdnet.birdnet_adapter import BirdNetPrediction
from ..rwandan.rwandan_adapter import RwandanPrediction

logger = logging.getLogger(__name__)


@dataclass
class AlignedWindowPair:
    comparison_id: str
    recording_id: str
    file_path: str
    overlap_start_sec: float
    overlap_end_sec: float
    temporal_overlap_sec: float
    temporal_iou: float
    shorter_window_coverage: float
    rwandan_pred: Optional[RwandanPrediction]
    birdnet_pred: Optional[BirdNetPrediction]
    birdnet_candidates: List[Dict]

    def to_dict(self) -> Dict:
        return asdict(self)


class TimeAligner:
    def __init__(
        self,
        min_overlap_sec: float = 0.25,
        iou_threshold: float = 0.10,
    ):
        self.min_overlap_sec = min_overlap_sec
        self.iou_threshold = iou_threshold

    @staticmethod
    def compute_overlap(
        start1: float, end1: float, start2: float, end2: float
    ) -> Tuple[float, float, float, float, float]:
        """Computes overlap start, overlap end, overlap duration, IoU, and shorter-window coverage."""
        o_start = max(start1, start2)
        o_end = min(end1, end2)
        overlap = max(0.0, o_end - o_start)
        union = max(end1, end2) - min(start1, start2)
        iou = (overlap / union) if union > 0.0 and overlap > 0.0 else 0.0
        dur1 = max(0.0, end1 - start1)
        dur2 = max(0.0, end2 - start2)
        min_dur = min(dur1, dur2)
        shorter_cov = (overlap / min_dur) if min_dur > 0.0 and overlap > 0.0 else 0.0
        return o_start, o_end, overlap, iou, shorter_cov

    def align_recording_predictions(
        self,
        recording_id: str,
        file_path: str,
        rwandan_predictions: List[RwandanPrediction],
        birdnet_predictions: List[BirdNetPrediction],
    ) -> List[AlignedWindowPair]:
        """Aligns Rwandan and BirdNET predictions for a single recording."""
        aligned_pairs: List[AlignedWindowPair] = []
        pair_idx = 0

        # Reject zero-duration and invalid intervals
        valid_rwandan = [
            r for r in rwandan_predictions
            if r.start_sec >= 0.0 and r.end_sec > r.start_sec
        ]
        valid_birdnet = [
            b for b in birdnet_predictions
            if b.start_sec >= 0.0 and b.end_sec > b.start_sec
        ]

        # Handle inference failures
        rwandan_failed = any(r.status == "inference_failed" for r in valid_rwandan)
        birdnet_failed = any(b.detection_status == "inference_failed" for b in valid_birdnet)

        if rwandan_failed or birdnet_failed:
            r_sample = valid_rwandan[0] if valid_rwandan else None
            b_sample = valid_birdnet[0] if valid_birdnet else None
            dur = max(
                (r_sample.end_sec if r_sample else 0.0),
                (b_sample.end_sec if b_sample else 0.0),
                3.0,
            )
            aligned_pairs.append(
                AlignedWindowPair(
                    comparison_id=f"{recording_id}_failed",
                    recording_id=recording_id,
                    file_path=file_path,
                    overlap_start_sec=0.0,
                    overlap_end_sec=dur,
                    temporal_overlap_sec=0.0,
                    temporal_iou=0.0,
                    shorter_window_coverage=0.0,
                    rwandan_pred=r_sample,
                    birdnet_pred=b_sample,
                    birdnet_candidates=[],
                )
            )
            return aligned_pairs

        # If both models ran successfully, match overlapping intervals
        # Independent candidate selection: For each Rwandan window (1.5s), select the primary
        # BirdNET candidate strictly by highest BirdNET confidence, without regard to Rwandan prediction.
        # Preserve all overlapping BirdNET candidates and their scores in birdnet_candidates.
        matched_b_indices = set()

        for r_idx, r_pred in enumerate(valid_rwandan):
            r_start, r_end = r_pred.start_sec, r_pred.end_sec

            overlapping_candidates = []
            for b_idx, b_pred in enumerate(valid_birdnet):
                b_start, b_end = b_pred.start_sec, b_pred.end_sec
                o_start, o_end, overlap, iou, shorter_cov = self.compute_overlap(
                    r_start, r_end, b_start, b_end
                )

                if overlap >= self.min_overlap_sec or iou >= self.iou_threshold:
                    overlapping_candidates.append(
                        (b_idx, b_pred, o_start, o_end, overlap, iou, shorter_cov)
                    )

            if overlapping_candidates:
                # Strictly independent selection: highest BirdNET confidence wins primary role
                sorted_candidates = sorted(
                    overlapping_candidates, key=lambda c: c[1].confidence, reverse=True
                )
                selected = sorted_candidates[0]

                # Preserve all overlapping candidates and scores
                candidates_list = [
                    {
                        "scientific_name": c[1].scientific_name,
                        "common_name": c[1].common_name,
                        "confidence": round(c[1].confidence, 6),
                        "mapped_target_class": c[1].mapped_target_class,
                        "detection_status": c[1].detection_status,
                    }
                    for c in sorted_candidates
                ]

                b_idx, b_pred, o_start, o_end, overlap, iou, shorter_cov = selected
                pair_idx += 1
                matched_b_indices.add(b_idx)

                aligned_pairs.append(
                    AlignedWindowPair(
                        comparison_id=f"{recording_id}_c{pair_idx:03d}",
                        recording_id=recording_id,
                        file_path=file_path,
                        overlap_start_sec=round(o_start, 4),
                        overlap_end_sec=round(o_end, 4),
                        temporal_overlap_sec=round(overlap, 4),
                        temporal_iou=round(iou, 4),
                        shorter_window_coverage=round(shorter_cov, 4),
                        rwandan_pred=r_pred,
                        birdnet_pred=b_pred,
                        birdnet_candidates=candidates_list,
                    )
                )
            else:
                # Rwandan window has no overlapping BirdNET detection:
                # Empty intersection between models: IoU = 0.0, overlap = 0.0, coverage = 0.0
                pair_idx += 1
                aligned_pairs.append(
                    AlignedWindowPair(
                        comparison_id=f"{recording_id}_c{pair_idx:03d}",
                        recording_id=recording_id,
                        file_path=file_path,
                        overlap_start_sec=r_start,
                        overlap_end_sec=r_end,
                        temporal_overlap_sec=0.0,
                        temporal_iou=0.0,
                        shorter_window_coverage=0.0,
                        rwandan_pred=r_pred,
                        birdnet_pred=None,
                        birdnet_candidates=[],
                    )
                )

        # Check for any high-confidence BirdNET detections that had NO overlapping Rwandan window at all
        for b_idx, b_pred in enumerate(valid_birdnet):
            if b_idx not in matched_b_indices:
                b_start, b_end = b_pred.start_sec, b_pred.end_sec
                overlapped_any_rwandan = any(
                    self.compute_overlap(r.start_sec, r.end_sec, b_start, b_end)[2] >= self.min_overlap_sec
                    for r in valid_rwandan
                )
                if not overlapped_any_rwandan:
                    if b_pred.detection_status == "detected" and b_pred.confidence >= 0.25:
                        pair_idx += 1
                        aligned_pairs.append(
                            AlignedWindowPair(
                                comparison_id=f"{recording_id}_c{pair_idx:03d}",
                                recording_id=recording_id,
                                file_path=file_path,
                                overlap_start_sec=b_pred.start_sec,
                                overlap_end_sec=b_pred.end_sec,
                                temporal_overlap_sec=0.0,
                                temporal_iou=0.0,
                                shorter_window_coverage=0.0,
                                rwandan_pred=None,
                                birdnet_pred=b_pred,
                                birdnet_candidates=[
                                    {
                                        "scientific_name": b_pred.scientific_name,
                                        "common_name": b_pred.common_name,
                                        "confidence": round(b_pred.confidence, 6),
                                        "mapped_target_class": b_pred.mapped_target_class,
                                        "detection_status": b_pred.detection_status,
                                    }
                                ],
                            )
                        )

        # Sort pairs by overlap_start_sec then overlap_end_sec
        aligned_pairs.sort(key=lambda p: (p.overlap_start_sec, p.overlap_end_sec))
        return aligned_pairs
