"""Inventory Loader and Metadata Reconciliation.

Reads the authoritative master dataset manifest, applies dataset-specific
provenance rules, computes model exposure categories, and validates recording entries.
"""

import csv
import logging
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# Authoritative nominal duration tolerance for container/serialization jitter (5.0 ms)
NOMINAL_DURATION_TOLERANCE_SEC: float = 0.005



@dataclass
class RecordingRecord:
    recording_id: str
    file_path: str
    file_name: str
    source: str
    source_recording_id: str
    species: str
    species_common_name: str
    source_label: str
    mapped_class: str
    original_split: str
    effective_duration_sec: float
    sample_rate_hz: int
    channels: int
    audio_format: str
    sha256: str
    mp3_integrity_status: str
    quality_quality_status: str
    quality_issue_flags: str
    model_exposure: str  # in_sample, held_out_test, external
    absolute_file_path: str

    def to_dict(self) -> Dict:
        return asdict(self)


class ManifestLoader:
    def __init__(
        self,
        manifest_path: str = "reports/dataset_manifest_final/master_dataset_manifest_full_quality.csv",
        project_root: Optional[str] = None,
    ):
        self.project_root = project_root or os.getcwd()
        self.manifest_path = os.path.normpath(
            os.path.join(self.project_root, manifest_path)
            if not os.path.isabs(manifest_path)
            else manifest_path
        )
        self.records: List[RecordingRecord] = []

    def load(self) -> List[RecordingRecord]:
        """Loads and parses the consolidated manifest."""
        if not os.path.exists(self.manifest_path):
            raise FileNotFoundError(f"Authoritative manifest not found: {self.manifest_path}")

        records = []
        with open(self.manifest_path, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Key IDs and paths
                rec_id = row.get("recording_id") or row.get("\ufeffrecording_id") or ""
                rel_path = row.get("file_path", "").strip()
                # Determine absolute file path (handling paths relative to project root or corpus/)
                candidate_abs = os.path.normpath(os.path.join(self.project_root, rel_path))
                if not os.path.exists(candidate_abs):
                    candidate_corpus = os.path.normpath(os.path.join(self.project_root, "corpus", rel_path))
                    if os.path.exists(candidate_corpus):
                        abs_path = candidate_corpus
                    else:
                        abs_path = candidate_abs
                else:
                    abs_path = candidate_abs

                # Source and split
                src = row.get("source", "").strip()
                orig_split = row.get("original_split", "").strip()

                # Exposure categorization
                if src == "rwandan_edge_impulse" and orig_split == "training":
                    exposure = "in_sample"
                elif src == "rwandan_edge_impulse" and orig_split == "testing":
                    exposure = "held_out_test"
                else:
                    exposure = "external"

                # Effective duration
                eff_dur_str = row.get("effective_duration_sec") or row.get("duration_sec") or "0.0"
                try:
                    effective_duration = float(eff_dur_str)
                    if src == "rwandan_edge_impulse" and abs(effective_duration - 3.0) <= NOMINAL_DURATION_TOLERANCE_SEC:
                        effective_duration = 3.0
                except ValueError:
                    effective_duration = 0.0

                # Sample rate & channels
                sr_str = row.get("sample_rate_hz") or "0"
                try:
                    sample_rate = int(float(sr_str))
                except ValueError:
                    sample_rate = 0

                ch_str = row.get("channels") or "1"
                try:
                    channels = int(float(ch_str))
                except ValueError:
                    channels = 1

                record = RecordingRecord(
                    recording_id=rec_id,
                    file_path=rel_path,
                    file_name=row.get("file_name", ""),
                    source=src,
                    source_recording_id=row.get("source_recording_id", ""),
                    species=row.get("species", ""),
                    species_common_name=row.get("species_common_name", ""),
                    source_label=row.get("source_label", ""),
                    mapped_class=row.get("mapped_class", ""),
                    original_split=orig_split,
                    effective_duration_sec=effective_duration,
                    sample_rate_hz=sample_rate,
                    channels=channels,
                    audio_format=row.get("audio_format", "").lower(),
                    sha256=row.get("sha256", ""),
                    mp3_integrity_status=row.get("mp3_integrity_status", ""),
                    quality_quality_status=row.get("quality_quality_status", ""),
                    quality_issue_flags=row.get("quality_issue_flags", ""),
                    model_exposure=exposure,
                    absolute_file_path=abs_path,
                )
                records.append(record)

        self.records = records
        logger.info("Loaded %d recording records from %s", len(records), self.manifest_path)
        return records

    def validate_inventory(self) -> Dict[str, any]:
        """Validates inventory consistency against expected counts."""
        if not self.records:
            self.load()

        total = len(self.records)
        sources = {}
        exposures = {}
        splits = {}
        missing_files = []

        for r in self.records:
            sources[r.source] = sources.get(r.source, 0) + 1
            exposures[r.model_exposure] = exposures.get(r.model_exposure, 0) + 1
            key = (r.source, r.original_split)
            splits[key] = splits.get(key, 0) + 1

            if not os.path.exists(r.absolute_file_path):
                missing_files.append((r.recording_id, r.file_path))

        report = {
            "total_recordings": total,
            "sources": sources,
            "exposures": exposures,
            "splits": {f"{k[0]}:{k[1]}": v for k, v in splits.items()},
            "missing_file_count": len(missing_files),
            "missing_files_sample": missing_files[:5],
            "valid": total == 2851 and len(missing_files) == 0,
        }
        return report

    def get_pilot_records(
        self,
        count_per_group: int = 3,
        seed: int = 42,
        include_extra_recording_ids: Optional[List[str]] = None,
    ) -> List[RecordingRecord]:
        """Selects a representative pilot set of recordings across all sources and formats.

        Groups included:
        1. Rwandan Edge Impulse training (in_sample, WAV)
        2. Rwandan Edge Impulse testing (held_out_test, WAV)
        3. Xeno-canto Common Bulbul (external, WAV & MP3)
        4. Xeno-canto Village Weaver (external, WAV & MP3)
        5. Xeno-canto Red-billed Quelea (external, WAV & MP3)
        6. Non-target bird (external, WAV & MP3)
        7. BioDCASE unverified (external, WAV)
        """
        if not self.records:
            self.load()

        import random

        rng = random.Random(seed)

        groups: Dict[str, List[RecordingRecord]] = {
            "rwandan_train": [],
            "rwandan_test": [],
            "xc_bulbul": [],
            "xc_weaver": [],
            "xc_quelea": [],
            "non_target": [],
            "biodcase": [],
        }

        for r in self.records:
            if r.source == "rwandan_edge_impulse":
                if r.original_split == "training":
                    groups["rwandan_train"].append(r)
                elif r.original_split == "testing":
                    groups["rwandan_test"].append(r)
            elif r.source == "xeno_canto":
                if r.mapped_class == "common_bulbul":
                    groups["xc_bulbul"].append(r)
                elif r.mapped_class == "village_weaver":
                    groups["xc_weaver"].append(r)
                elif r.mapped_class == "red_billed_quelea":
                    groups["xc_quelea"].append(r)
            elif r.source == "non_target_bird":
                groups["non_target"].append(r)
            elif r.source == "biodcase2026":
                groups["biodcase"].append(r)

        pilot = []
        for g_name, r_list in groups.items():
            if not r_list:
                continue
            # Try to pick a mix of formats if available
            wavs = [r for r in r_list if r.audio_format == "wav"]
            mp3s = [r for r in r_list if r.audio_format == "mp3"]
            selected = []
            if mp3s and wavs:
                n_wav = max(1, count_per_group // 2)
                n_mp3 = count_per_group - n_wav
                selected.extend(rng.sample(wavs, min(n_wav, len(wavs))))
                selected.extend(rng.sample(mp3s, min(n_mp3, len(mp3s))))
            else:
                selected.extend(rng.sample(r_list, min(count_per_group, len(r_list))))
            pilot.extend(selected)

        if include_extra_recording_ids:
            rec_map = {r.recording_id: r for r in self.records}
            for rec_id in include_extra_recording_ids:
                if rec_id in rec_map and not any(p.recording_id == rec_id for p in pilot):
                    pilot.append(rec_map[rec_id])

        logger.info("Selected %d pilot recordings across %d groups", len(pilot), len(groups))
        return pilot

    def export_inventory_csv(self, output_path: str, records: Optional[List[RecordingRecord]] = None) -> None:
        """Exports the standardized inventory CSV."""
        recs = records or self.records
        if not recs:
            recs = self.load()

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fieldnames = [
            "recording_id",
            "file_path",
            "file_name",
            "source",
            "source_recording_id",
            "species",
            "species_common_name",
            "source_label",
            "mapped_class",
            "original_split",
            "effective_duration_sec",
            "sample_rate_hz",
            "channels",
            "audio_format",
            "sha256",
            "mp3_integrity_status",
            "quality_quality_status",
            "quality_issue_flags",
            "model_exposure",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in recs:
                writer.writerow(r.to_dict())
        logger.info("Exported inventory CSV to %s (%d rows)", output_path, len(recs))
