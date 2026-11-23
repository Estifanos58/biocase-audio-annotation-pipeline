#!/usr/bin/env python3
"""Build a reproducible inventory manifest for an audio dataset.

Scans only the configured corpus directory. It does not modify, rename,
convert, move, or delete any source audio.

Usage:
    python 04_build_dataset_manifest.py --corpus corpus --output reports/dataset_manifest

Dependencies:
    python -m pip install -r requirements.txt
    FFmpeg/ffprobe is optional but recommended for broader audio metadata support.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    from mutagen import File as MutagenFile
except ImportError:
    MutagenFile = None

AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".mp3", ".flac", ".ogg", ".oga", ".opus",
    ".m4a", ".mp4", ".aac", ".wma", ".aiff", ".aif", ".au",
    ".caf", ".webm", ".wv",
}

SPECIES_INFO = {
    "red_billed_quelea": ("Red-billed Quelea", "red_billed_quelea"),
    "red_billed_quelea_bird": ("Red-billed Quelea", "red_billed_quelea"),
    "quelea": ("Red-billed Quelea", "red_billed_quelea"),
    "village_weaver": ("Village Weaver", "village_weaver"),
    "common_bulbul": ("Common Bulbul", "common_bulbul"),
    "common_waxbill": ("Common Waxbill", "non_target_bird"),
    "white_browed_robin_chat": ("White-browed Robin-Chat", "non_target_bird"),
    "white_browed_robinchat": ("White-browed Robin-Chat", "non_target_bird"),
    "yellow_fronted_canary": ("Yellow-fronted Canary", "non_target_bird"),
    "chubbs_cisticola": ("Chubb's Cisticola", "non_target_bird"),
    "chubbs_cisticola_bird": ("Chubb's Cisticola", "non_target_bird"),
    "environmental_noise": ("Environmental noise", "environmental_noise"),
    "noise": ("Environmental noise", "environmental_noise"),
}

FILENAME_FIELDS = {
    "filename", "file_name", "audio_file", "audio_filename", "file",
    "filepath", "file_path", "path", "recording", "recording_file",
    "recording_filename", "clip", "clip_name", "audio", "audio_path",
    "wav", "wav_file", "mp3_file",
}


def normalise_token(value: Any) -> str:
    text = str(value or "").strip().lower().replace("\\", "/")
    return re.sub(r"\s+", " ", text)


def file_aliases(value: Any) -> list[str]:
    """Return conservative aliases for a filename or source ID."""
    raw = str(value or "").strip().strip('"\'')
    if not raw:
        return []
    raw = raw.replace("\\", "/")
    name = raw.rsplit("/", 1)[-1]
    aliases = [f"name:{normalise_token(name)}"]
    stem = Path(name).stem
    if stem:
        aliases.append(f"stem:{normalise_token(stem)}")
    match = re.search(r"\bXC\s*0*(\d+)\b", raw, re.IGNORECASE)
    if match:
        aliases.append(f"xc:xc{int(match.group(1))}")
    return list(dict.fromkeys(aliases))


def parse_sidecar_rows(path: Path) -> list[dict[str, str]]:
    """Read CSV/TSV sidecars with a tolerant encoding/delimiter strategy."""
    try:
        content = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    sample = content[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = "\t" if "\t" in sample and sample.count("\t") > sample.count(",") else ","

    rows = list(csv.reader(content.splitlines(), delimiter=delimiter))
    rows = [row for row in rows if any(str(cell).strip() for cell in row)]
    if not rows:
        return []

    first = [normalise_token(cell).replace(" ", "_") for cell in rows[0]]
    has_header = any(
        item in FILENAME_FIELDS
        or item in {"species", "label", "class", "common_name", "scientific_name", "id"}
        for item in first
    )

    output: list[dict[str, str]] = []
    if has_header:
        headers = [str(cell).strip() or f"column_{i+1}" for i, cell in enumerate(rows[0])]
        for raw_row in rows[1:]:
            padded = raw_row + [""] * max(0, len(headers) - len(raw_row))
            output.append({headers[i]: str(padded[i]).strip() for i in range(len(headers))})
    elif path.name.lower() == "info.labels":
        # Edge Impulse info.labels is commonly: filename,label (without header).
        for raw_row in rows:
            if len(raw_row) < 2:
                continue
            filename_index = next(
                (i for i, value in enumerate(raw_row) if Path(str(value).strip()).suffix.lower() in AUDIO_EXTENSIONS),
                None,
            )
            if filename_index is None:
                continue
            other = [str(v).strip() for i, v in enumerate(raw_row) if i != filename_index]
            output.append({"filename": str(raw_row[filename_index]).strip(), "label": " | ".join(v for v in other if v)})
    return output


def row_filename_values(row: dict[str, str]) -> list[str]:
    values: list[str] = []
    for key, value in row.items():
        key_norm = normalise_token(key).replace(" ", "_")
        if key_norm in FILENAME_FIELDS and str(value).strip():
            values.append(str(value).strip())
    # Some datasets use an unfamiliar filename column. Use values that visibly
    # contain a supported audio extension, but do not treat arbitrary IDs as paths.
    for value in row.values():
        text = str(value or "").strip()
        if Path(text.replace("\\", "/")).suffix.lower() in AUDIO_EXTENSIONS:
            values.append(text)
    return list(dict.fromkeys(values))


def build_sidecar_index(corpus: Path) -> tuple[dict[str, list[dict[str, Any]]], int]:
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sidecar_count = 0
    sidecar_paths = sorted(
        p for p in corpus.rglob("*")
        if p.is_file() and (p.suffix.lower() in {".csv", ".tsv"} or p.name.lower() == "info.labels")
    )
    for sidecar in sidecar_paths:
        # Ignore obvious generated reports if they happen to be stored in corpus.
        if any(part.lower() in {"reports", "duplicate_scan", "duplicate_verification"} for part in sidecar.relative_to(corpus).parts[:-1]):
            continue
        rows = parse_sidecar_rows(sidecar)
        if not rows:
            continue
        added_for_file = 0
        for row in rows:
            filename_values = row_filename_values(row)
            aliases_for_row: list[str] = []
            for filename in filename_values:
                aliases_for_row.extend(file_aliases(filename))
            # Xeno-canto sidecars sometimes identify a recording by XC number
            # without storing the audio filename itself. Index that ID too.
            for value in row.values():
                match = re.search(r"\bXC\s*0*(\d+)\b", str(value or ""), re.IGNORECASE)
                if match:
                    aliases_for_row.append(f"xc:xc{int(match.group(1))}")
            aliases_for_row = list(dict.fromkeys(aliases_for_row))
            if not aliases_for_row:
                continue
            for alias in aliases_for_row:
                item = {"sidecar": sidecar.relative_to(corpus).as_posix(), "row": row}
                # Avoid duplicating an identical row under the same alias.
                if not any(existing["sidecar"] == item["sidecar"] and existing["row"] == row for existing in index[alias]):
                    index[alias].append(item)
                    added_for_file += 1
        if added_for_file:
            sidecar_count += 1
    return index, sidecar_count


def find_sidecar_match(audio_path: Path, corpus: Path, index: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    rel = audio_path.relative_to(corpus).as_posix()
    aliases = file_aliases(rel)
    # Prefer exact filename, then stem, then XC ID. Accept only an unambiguous row.
    for prefix in ("name:", "stem:", "xc:"):
        for alias in aliases:
            if alias.startswith(prefix):
                matches = index.get(alias, [])
                unique = {(m["sidecar"], json.dumps(m["row"], sort_keys=True, ensure_ascii=False)): m for m in matches}
                if len(unique) == 1:
                    return next(iter(unique.values()))
                if len(unique) > 1:
                    # Ambiguous metadata is safer to leave unattached.
                    return None
    return None


def canonical_species_from_path(relative_path: Path) -> tuple[str, str, str]:
    parts = [normalise_token(p).replace(" ", "_").replace("-", "_") for p in relative_path.parts[:-1]]
    # Search from deepest folder upward so a species subfolder wins over a broad category folder.
    for part in reversed(parts):
        key = re.sub(r"[^a-z0-9_]+", "", part)
        if key in SPECIES_INFO:
            common, mapped = SPECIES_INFO[key]
            canonical = key
            if key in {"white_browed_robinchat", "white_browed_robin_chat"}:
                canonical = "white_browed_robin_chat"
            elif key in {"chubbs_cisticola_bird"}:
                canonical = "chubbs_cisticola"
            return canonical, common, mapped
    return "", "", ""


def detect_source(relative_path: Path) -> tuple[str, str]:
    parts = [p.lower() for p in relative_path.parts]
    if "rwandan_training" in parts:
        return "rwandan_edge_impulse", "training"
    if "rwandan_testing" in parts:
        return "rwandan_edge_impulse", "testing"
    if "xeno_canto" in parts or "xenocanto" in parts:
        return "xeno_canto", "not_applicable"
    if any("biodcase" in p or "bio_dcase" in p for p in parts):
        return "biodcase2026", "not_applicable"
    if "environmental_noise" in parts:
        return "project_environmental_noise", "not_applicable"
    return (relative_path.parts[0] if relative_path.parts else "unknown"), "unknown"


def extract_source_recording_id(source: str, stem: str, relative_path: str) -> str:
    if source == "xeno_canto":
        match = re.search(r"\bXC\s*0*(\d+)\b", f"{stem} {relative_path}", re.IGNORECASE)
        if match:
            return f"XC{int(match.group(1))}"
    return stem


def get_metadata_with_soundfile(path: Path) -> dict[str, Any] | None:
    if sf is None:
        return None
    try:
        info = sf.info(str(path))
        return {
            "duration_sec": float(info.duration),
            "sample_rate_hz": int(info.samplerate),
            "channels": int(info.channels),
            "codec": "",
            "subtype": str(info.subtype or ""),
            "bit_rate_bps": "",
            "audio_metadata_status": "ok",
            "audio_metadata_method": "soundfile",
            "audio_metadata_error": "",
        }
    except Exception:
        return None


def get_metadata_with_ffprobe(path: Path, ffprobe: str | None) -> dict[str, Any] | None:
    if not ffprobe:
        return None
    command = [
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels,codec_name,sample_fmt,bits_per_sample,bit_rate,duration:format=duration,bit_rate",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            return None
        stream = streams[0]
        fmt = data.get("format") or {}
        duration = stream.get("duration") or fmt.get("duration")
        return {
            "duration_sec": float(duration) if duration not in (None, "N/A", "") else "",
            "sample_rate_hz": int(stream["sample_rate"]) if stream.get("sample_rate") else "",
            "channels": int(stream["channels"]) if stream.get("channels") else "",
            "codec": str(stream.get("codec_name") or ""),
            "subtype": str(stream.get("sample_fmt") or ""),
            "bit_rate_bps": int(stream.get("bit_rate") or fmt.get("bit_rate") or 0) or "",
            "audio_metadata_status": "ok",
            "audio_metadata_method": "ffprobe",
            "audio_metadata_error": "",
        }
    except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError):
        return None


def get_metadata_with_mutagen(path: Path) -> dict[str, Any] | None:
    if MutagenFile is None:
        return None
    try:
        audio = MutagenFile(str(path))
        if audio is None or getattr(audio, "info", None) is None:
            return None
        info = audio.info
        return {
            "duration_sec": float(getattr(info, "length", 0.0) or 0.0),
            "sample_rate_hz": int(getattr(info, "sample_rate", 0) or 0) or "",
            "channels": int(getattr(info, "channels", 0) or 0) or "",
            "codec": type(info).__name__,
            "subtype": "",
            "bit_rate_bps": int(getattr(info, "bitrate", 0) or 0) or "",
            "audio_metadata_status": "ok",
            "audio_metadata_method": "mutagen",
            "audio_metadata_error": "",
        }
    except Exception:
        return None


def probe_audio(path: Path, ffprobe: str | None) -> dict[str, Any]:
    for probe in (
        get_metadata_with_soundfile(path),
        get_metadata_with_ffprobe(path, ffprobe),
        get_metadata_with_mutagen(path),
    ):
        if probe:
            return probe
    method_parts = []
    if sf is None:
        method_parts.append("soundfile not installed")
    if not ffprobe:
        method_parts.append("ffprobe not found")
    if MutagenFile is None:
        method_parts.append("mutagen not installed")
    return {
        "duration_sec": "",
        "sample_rate_hz": "",
        "channels": "",
        "codec": "",
        "subtype": "",
        "bit_rate_bps": "",
        "audio_metadata_status": "unavailable",
        "audio_metadata_method": "none",
        "audio_metadata_error": "; ".join(method_parts) or "Unable to read audio metadata",
    }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def metadata_value(row: dict[str, Any] | None, names: Iterable[str]) -> str:
    if not row:
        return ""
    lookup = {normalise_token(k).replace(" ", "_"): str(v).strip() for k, v in row.items()}
    for name in names:
        value = lookup.get(name)
        if value:
            return value
    return ""


def make_record(path: Path, corpus: Path, sidecar_index: dict[str, list[dict[str, Any]]], ffprobe: str | None, with_hash: bool) -> dict[str, Any]:
    relative = path.relative_to(corpus)
    relative_posix = relative.as_posix()
    source, original_split = detect_source(relative)
    species, common_name, mapped_class = canonical_species_from_path(relative)
    sidecar = find_sidecar_match(path, corpus, sidecar_index)
    sidecar_row = sidecar.get("row", {}) if sidecar else {}
    sidecar_path = sidecar.get("sidecar", "") if sidecar else ""

    # Keep BioDCASE clips unverified at the individual-recording level.
    if source == "biodcase2026":
        label_status = "unverified"
        label_provenance = "aviary_level_metadata_only"
        species = ""
        common_name = ""
        mapped_class = ""
    elif mapped_class:
        label_status = "source_labeled"
        label_provenance = "folder_structure"
        if sidecar:
            label_provenance = "folder_structure+sidecar_metadata"
    else:
        label_status = "unverified"
        label_provenance = "none"

    # Sidecar label values are retained, but do not override path-based class mapping.
    raw_source_label = metadata_value(sidecar_row, ("label", "class", "species", "common_name", "scientific_name"))
    if source == "biodcase2026":
        raw_source_label = metadata_value(sidecar_row, ("clip_label", "label", "class")) or "unverified_candidate"

    file_size = path.stat().st_size
    audio_meta = probe_audio(path, ffprobe)
    rel_hash = hashlib.sha256(relative_posix.encode("utf-8")).hexdigest()[:12]
    stem = path.stem
    source_recording_id = extract_source_recording_id(source, stem, relative_posix)
    aviary_match = re.search(r"(dev_aviary_[^/]+)", relative_posix, re.IGNORECASE)
    aviary_id = aviary_match.group(1) if aviary_match else metadata_value(sidecar_row, ("aviary_id", "aviary", "site"))

    try:
        digest = sha256_file(path) if with_hash else ""
        hash_status = "computed" if with_hash else "not_requested"
        hash_error = ""
    except OSError as exc:
        digest = ""
        hash_status = "error"
        hash_error = str(exc)

    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        mtime = ""

    record = {
        "recording_id": f"rec_{rel_hash}",
        "file_path": relative_posix,
        "file_name": path.name,
        "source": source,
        "source_recording_id": source_recording_id,
        "species": species,
        "species_common_name": common_name,
        "source_label": raw_source_label,
        "mapped_class": mapped_class,
        "label_status": label_status,
        "label_provenance": label_provenance,
        "original_split": original_split,
        "aviary_id": aviary_id,
        "aviary_target_species_present": metadata_value(sidecar_row, ("target_species_present_at_aviary_level", "target_species_present", "species_present_at_aviary_level")),
        "aviary_quelea_population": metadata_value(sidecar_row, ("quelea_population_in_aviary", "quelea_population", "population")),
        "clip_label": metadata_value(sidecar_row, ("clip_label", "label")) if source == "biodcase2026" else "",
        "review_status": metadata_value(sidecar_row, ("review_status",)) if source == "biodcase2026" else "",
        "duration_sec": round(audio_meta["duration_sec"], 6) if isinstance(audio_meta.get("duration_sec"), (int, float)) else "",
        "sample_rate_hz": audio_meta.get("sample_rate_hz", ""),
        "channels": audio_meta.get("channels", ""),
        "audio_format": path.suffix.lower().lstrip("."),
        "codec": audio_meta.get("codec", ""),
        "subtype": audio_meta.get("subtype", ""),
        "bit_rate_bps": audio_meta.get("bit_rate_bps", ""),
        "audio_metadata_status": audio_meta.get("audio_metadata_status", ""),
        "audio_metadata_method": audio_meta.get("audio_metadata_method", ""),
        "audio_metadata_error": audio_meta.get("audio_metadata_error", ""),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 4),
        "sha256": digest,
        "hash_status": hash_status,
        "hash_error": hash_error,
        "modified_time_utc": mtime,
        "metadata_sidecar": sidecar_path,
        "source_metadata_json": json.dumps(sidecar_row, ensure_ascii=False, sort_keys=True) if sidecar_row else "",
    }
    return record


FIELDNAMES = [
    "recording_id", "file_path", "file_name", "source", "source_recording_id",
    "species", "species_common_name", "source_label", "mapped_class", "label_status",
    "label_provenance", "original_split", "aviary_id", "aviary_target_species_present",
    "aviary_quelea_population", "clip_label", "review_status", "duration_sec",
    "sample_rate_hz", "channels", "audio_format", "codec", "subtype", "bit_rate_bps",
    "audio_metadata_status", "audio_metadata_method", "audio_metadata_error",
    "file_size_bytes", "file_size_mb", "sha256", "hash_status", "hash_error",
    "modified_time_utc", "metadata_sidecar", "source_metadata_json",
]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_summary(records: list[dict[str, Any]], corpus: Path, output: Path, sidecar_count: int, elapsed: float, with_hash: bool) -> dict[str, Any]:
    by_source: dict[str, dict[str, Any]] = defaultdict(lambda: {"recordings": 0, "duration_sec": 0.0, "bytes": 0})
    by_class: dict[str, dict[str, Any]] = defaultdict(lambda: {"recordings": 0, "duration_sec": 0.0, "bytes": 0})
    by_status: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    by_extension: Counter[str] = Counter()
    unreadable = 0
    missing_duration = 0
    hash_errors = 0
    total_duration = 0.0
    total_bytes = 0

    for record in records:
        duration = float(record["duration_sec"] or 0.0)
        size = int(record["file_size_bytes"] or 0)
        source = record["source"] or "unknown"
        mapped_class = record["mapped_class"] or "unassigned_unverified"
        by_source[source]["recordings"] += 1
        by_source[source]["duration_sec"] += duration
        by_source[source]["bytes"] += size
        by_class[mapped_class]["recordings"] += 1
        by_class[mapped_class]["duration_sec"] += duration
        by_class[mapped_class]["bytes"] += size
        by_status[record["label_status"] or "unknown"] += 1
        by_split[record["original_split"] or "unknown"] += 1
        by_extension[record["audio_format"] or "unknown"] += 1
        unreadable += record["audio_metadata_status"] != "ok"
        missing_duration += not bool(record["duration_sec"])
        hash_errors += record["hash_status"] == "error"
        total_duration += duration
        total_bytes += size

    def clean_group(group: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for key, values in sorted(group.items()):
            result[key] = {
                "recordings": values["recordings"],
                "duration_hours": round(values["duration_sec"] / 3600, 4),
                "size_gb": round(values["bytes"] / (1024 ** 3), 4),
            }
        return result

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_directory": str(corpus),
        "manifest_output_directory": str(output),
        "recordings_scanned": len(records),
        "total_duration_hours": round(total_duration / 3600, 4),
        "total_size_gb": round(total_bytes / (1024 ** 3), 4),
        "sha256_enabled": with_hash,
        "sidecar_files_matched_or_indexed": sidecar_count,
        "audio_metadata_unavailable_or_failed": unreadable,
        "recordings_without_duration": missing_duration,
        "sha256_errors": hash_errors,
        "label_status_counts": dict(sorted(by_status.items())),
        "original_split_counts": dict(sorted(by_split.items())),
        "audio_format_counts": dict(sorted(by_extension.items())),
        "by_source": clean_group(by_source),
        "by_mapped_class": clean_group(by_class),
        "elapsed_seconds": round(elapsed, 2),
    }
    return summary


def write_summary_files(output: Path, summary: dict[str, Any]) -> None:
    (output / "dataset_inventory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "DATASET INVENTORY SUMMARY",
        "=" * 30,
        f"Generated (UTC): {summary['generated_at_utc']}",
        f"Recordings scanned: {summary['recordings_scanned']}",
        f"Total duration: {summary['total_duration_hours']} hours",
        f"Total size: {summary['total_size_gb']} GB",
        f"SHA-256 calculated: {summary['sha256_enabled']}",
        f"Sidecar files indexed: {summary['sidecar_files_matched_or_indexed']}",
        f"Audio metadata unavailable/failed: {summary['audio_metadata_unavailable_or_failed']}",
        f"Recordings without duration: {summary['recordings_without_duration']}",
        f"SHA-256 errors: {summary['sha256_errors']}",
        "",
        "BY SOURCE",
        "---------(recordings | hours | GB)",
    ]
    for key, value in summary["by_source"].items():
        lines.append(f"{key}: {value['recordings']} | {value['duration_hours']} | {value['size_gb']}")
    lines.extend(["", "BY MAPPED CLASS", "----------------(recordings | hours | GB)"])
    for key, value in summary["by_mapped_class"].items():
        lines.append(f"{key}: {value['recordings']} | {value['duration_hours']} | {value['size_gb']}")
    lines.extend(["", "LABEL STATUS", "------------"])
    for key, value in summary["label_status_counts"].items():
        lines.append(f"{key}: {value}")
    lines.extend(["", "ORIGINAL SPLITS", "---------------"])
    for key, value in summary["original_split_counts"].items():
        lines.append(f"{key}: {value}")
    lines.extend(["", "AUDIO FORMATS", "-------------"])
    for key, value in summary["audio_format_counts"].items():
        lines.append(f"{key}: {value}")
    lines.extend([
        "",
        "NOTES",
        "-----",
        "- This inventory does not modify source audio.",
        "- BioDCASE clips remain individually unverified; aviary-level presence is context only.",
        "- Folder-derived species labels are source labels, not independently verified ground truth.",
        "- Audio metadata failures are recorded in the manifest and should be reviewed in the next quality-audit stage.",
    ])
    (output / "dataset_inventory_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Scan an audio corpus and create a master CSV manifest without modifying source files."
    )
    parser.add_argument("--corpus", type=Path, default=script_dir / "corpus", help="Corpus root to scan (default: ./corpus).")
    parser.add_argument("--output", type=Path, default=script_dir / "reports" / "dataset_manifest", help="Output directory (default: ./reports/dataset_manifest).")
    parser.add_argument("--no-hash", action="store_true", help="Skip SHA-256 calculation (faster, but no file-integrity hashes).")
    parser.add_argument("--extensions", type=str, default="", help="Optional comma-separated extension allow-list, e.g. wav,mp3.")
    args = parser.parse_args()

    corpus = args.corpus.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not corpus.exists() or not corpus.is_dir():
        print(f"ERROR: Corpus directory does not exist or is not a directory: {corpus}", file=sys.stderr)
        return 2
    try:
        output.relative_to(corpus)
    except ValueError:
        pass
    else:
        print("ERROR: Output directory must be outside the corpus directory to avoid scanning generated reports.", file=sys.stderr)
        return 2

    extensions = set(AUDIO_EXTENSIONS)
    if args.extensions.strip():
        extensions = {("." + item.strip().lower().lstrip(".")) for item in args.extensions.split(",") if item.strip()}

    output.mkdir(parents=True, exist_ok=True)
    ffprobe = shutil.which("ffprobe")
    print(f"Corpus: {corpus}")
    print(f"Output: {output}")
    print(f"SHA-256: {'disabled' if args.no_hash else 'enabled'}")
    print(f"ffprobe: {ffprobe or 'not found'}")
    print(f"soundfile: {'available' if sf is not None else 'not installed'}; mutagen: {'available' if MutagenFile is not None else 'not installed'}")

    started = time.time()
    sidecar_index, sidecar_count = build_sidecar_index(corpus)
    candidates = sorted(
        path for path in corpus.rglob("*")
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in extensions
    )
    print(f"Found {len(candidates)} audio files. Building manifest...")

    records: list[dict[str, Any]] = []
    for index, path in enumerate(candidates, start=1):
        try:
            records.append(make_record(path, corpus, sidecar_index, ffprobe, with_hash=not args.no_hash))
        except Exception as exc:
            # Keep a manifest row even when a particular file fails during inspection.
            relative = path.relative_to(corpus)
            source, split = detect_source(relative)
            rel_posix = relative.as_posix()
            file_size = path.stat().st_size if path.exists() else 0
            fallback = {field: "" for field in FIELDNAMES}
            fallback.update({
                "recording_id": "rec_" + hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:12],
                "file_path": rel_posix,
                "file_name": path.name,
                "source": source,
                "source_recording_id": path.stem,
                "original_split": split,
                "audio_format": path.suffix.lower().lstrip("."),
                "file_size_bytes": file_size,
                "file_size_mb": round(file_size / (1024 * 1024), 4),
                "audio_metadata_status": "error",
                "audio_metadata_method": "failed",
                "audio_metadata_error": str(exc),
                "hash_status": "error",
                "hash_error": str(exc),
                "label_status": "unverified",
            })
            records.append(fallback)
        if index % 100 == 0 or index == len(candidates):
            print(f"Processed {index}/{len(candidates)} files...")

    records.sort(key=lambda row: row["file_path"].lower())
    manifest_path = output / "master_dataset_manifest.csv"
    write_csv(manifest_path, records, FIELDNAMES)

    # Compact source/class summary table for quick review.
    count_map: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"recordings": 0, "duration_sec": 0.0, "size_bytes": 0})
    for record in records:
        key = (record.get("source", "unknown") or "unknown", record.get("mapped_class", "") or "unassigned_unverified")
        count_map[key]["recordings"] += 1
        count_map[key]["duration_sec"] += float(record.get("duration_sec") or 0.0)
        count_map[key]["size_bytes"] += int(record.get("file_size_bytes") or 0)
    summary_rows = []
    for (source, mapped_class), stats in sorted(count_map.items()):
        summary_rows.append({
            "source": source,
            "mapped_class": mapped_class,
            "recordings": int(stats["recordings"]),
            "total_duration_hours": round(stats["duration_sec"] / 3600, 4),
            "total_size_gb": round(stats["size_bytes"] / (1024 ** 3), 4),
        })
    write_csv(output / "source_class_summary.csv", summary_rows,
              ["source", "mapped_class", "recordings", "total_duration_hours", "total_size_gb"])

    elapsed = time.time() - started
    summary = build_summary(records, corpus, output, sidecar_count, elapsed, with_hash=not args.no_hash)
    write_summary_files(output, summary)

    print("\nMANIFEST COMPLETE")
    print(f"Manifest: {manifest_path}")
    print(f"Recordings: {summary['recordings_scanned']}")
    print(f"Total duration: {summary['total_duration_hours']} hours")
    print(f"Metadata unavailable/failed: {summary['audio_metadata_unavailable_or_failed']}")
    print(f"SHA-256 errors: {summary['sha256_errors']}")
    print(f"Elapsed: {elapsed:.1f} seconds")
    print("Source audio was not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
