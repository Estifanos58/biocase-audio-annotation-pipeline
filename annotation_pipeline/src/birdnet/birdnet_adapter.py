"""BirdNET-Analyzer Inference Adapter.

Manages execution of BirdNET-Analyzer on CPU, extracting detections across the complete
recording duration, mapping target and non-target species, and explicitly recording
windows with no detections.
"""

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# BirdNET Global 6K v2.4 FP32 Model Verification Constants
BIRDNET_MODEL_FILE = "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
BIRDNET_MODEL_VERSION = "2.4.0"
BIRDNET_MODEL_SIZE_BYTES = 51726412
BIRDNET_MODEL_SHA256 = "55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c"

# Target bird mapping
BIRDNET_TARGET_MAP = {
    "quelea quelea": "red_billed_quelea",
    "red-billed quelea": "red_billed_quelea",
    "ploceus cucullatus": "village_weaver",
    "village weaver": "village_weaver",
    "pycnonotus barbatus": "common_bulbul",
    "common bulbul": "common_bulbul",
}

# 9 Supported Anthropogenic and Domestic Active Non-Event Classes
SUPPORTED_ENVIRONMENTAL_CLASSES = {
    "engine",
    "power tools",
    "human vocal",
    "human non-vocal",
    "human whistle",
    "dog",
    "fireworks",
    "gunshot, gunfire",
    "siren",
}

# Non-avian supported active sound labels / keywords in BirdNET V2.4
# Note: Auxiliary training tokens (Noise_Noise, Environmental_Environmental) are excluded
NON_AVIAN_KEYWORDS = {
    # 9 Supported Anthropogenic and Domestic Active Non-Event Classes
    "human", "engine", "siren", "gunshot", "gun", "dog", "fireworks", "power tools",
    # Amphibians (frogs, toads, spadefoots, chorus frogs) from Macaulay non-avian catalog
    "frog", "toad", "treefrog", "bullfrog", "spadefoot", "chorus frog", "peeper",
    # Insects (crickets, katydids, cicadas, bees) from Macaulay non-avian catalog
    "cricket", "katydid", "cicada",
    # Mammals (squirrels, chipmunks, monkey, deer, wolf, coyote) from Macaulay non-avian catalog
    "squirrel", "chipmunk", "monkey", "deer", "wolf", "coyote",
}

# Auxiliary training tokens and non-event classes in BirdNET V2.4
# Noise_Noise (nocall) and Environmental_Environmental (envrnm) are auxiliary background
# training classes, NOT active model detections for specific environmental sounds.
AUXILIARY_TRAINING_LABELS = {
    "noise", "noise_noise", "nocall",
    "environmental", "environmental_environmental", "envrnm",
}

NON_EVENT_LABELS = {
    "none", "no_detection", "silence", "noise", "noise_noise", "nocall",
    "environmental", "environmental_environmental", "envrnm",
}

# Genuine avian species whose English common names contain non-avian keywords
# These MUST remain mapped to non_target_bird (or target species).
AVIAN_NAME_EXCEPTIONS = {
    "rain quail", "squirrel cuckoo", "cricket longtail", "green catbird", "spotted catbird",
    "black-faced catbird", "white-eared catbird", "ochre-breasted catbird", "abyssinian catbird",
    "tawny frogmouth", "marbled frogmouth", "papuan frogmouth", "sri lanka frogmouth",
    "hodgson's frogmouth", "short-tailed frogmouth", "bornean frogmouth", "javan frogmouth",
    "gould's frogmouth", "dulit frogmouth", "philippine frogmouth", "frogmouth", "catbird",
}


def _is_bee_eater(sci_lower: str, com_lower: str) -> bool:
    """Detects whether a species belongs to the Bee-eater family (Meropidae)."""
    if "bee-eater" in com_lower or "beeeater" in com_lower or "bee eater" in com_lower:
        return True
    if sci_lower.startswith("merops") or "meropidae" in sci_lower:
        return True
    return False


def _load_ebird_taxonomy() -> Tuple[Set[str], Set[str]]:
    """Loads authoritative species labels from birdnet_analyzer eBird taxonomy codes."""
    avian = set()
    non_avian = set()
    try:
        import birdnet_analyzer
        pkg_dir = os.path.dirname(birdnet_analyzer.__file__)
        tax_path = os.path.join(pkg_dir, "eBird_taxonomy_codes_2024E.json")
        if os.path.exists(tax_path):
            with open(tax_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 9 Supported active anthropogenic and domestic non-event classes in BirdNET V2.4
            active_non_event_keys = {
                'dogdog', 'engine', 'frwrks', 'gungun', 'gun',
                'humnov', 'humnon', 'humvoc', 'humwhi', 'powtoo', 'siren', 'siren1'
            }
            # Auxiliary training tokens (Noise_Noise and Environmental_Environmental)
            auxiliary_codes = {'nocall', 'envrnm'}
            for k, code in data.items():
                if '_' in k:
                    sci, com = k.split('_', 1)
                    sci_l = sci.strip().lower()
                    com_l = com.strip().lower()
                    if code in auxiliary_codes:
                        continue
                    elif code.startswith('t-') or code in active_non_event_keys:
                        non_avian.add(sci_l)
                        non_avian.add(com_l)
                    else:
                        avian.add(sci_l)
                        avian.add(com_l)
    except Exception as e:
        logger.warning("Could not load eBird taxonomy json: %s", e)
    return avian, non_avian


KNOWN_AVIAN_SPECIES, KNOWN_NON_AVIAN_SPECIES = _load_ebird_taxonomy()
ENVIRONMENTAL_WHITELIST = SUPPORTED_ENVIRONMENTAL_CLASSES | KNOWN_NON_AVIAN_SPECIES


@dataclass
class BirdNetPrediction:
    recording_id: str
    file_path: str
    start_sec: float
    end_sec: float
    scientific_name: str
    common_name: str
    confidence: float
    mapped_target_class: str
    is_target_species: bool
    detection_status: str  # detected, no_detection, inference_failed
    model_version: str
    inference_config: str

    def to_dict(self) -> Dict:
        return asdict(self)


class BirdNetAdapter:
    def __init__(
        self,
        min_conf: float = 0.05,
        overlap: float = 0.0,
        threads: int = 1,
        batch_size: int = 1,
        sensitivity: float = 1.0,
        model_version: str = "2.4.0",
        window_duration_sec: float = 3.0,
    ):
        self.min_conf = min_conf
        self.overlap = overlap
        self.threads = threads
        self.batch_size = batch_size
        self.sensitivity = sensitivity
        self.model_version = model_version
        self.window_duration_sec = window_duration_sec

        self._config_json = json.dumps({
            "min_conf": self.min_conf,
            "overlap": self.overlap,
            "threads": self.threads,
            "batch_size": self.batch_size,
            "sensitivity": self.sensitivity,
            "window_duration_sec": self.window_duration_sec,
            "model_version": self.model_version,
            "device": "cpu",
        }, sort_keys=True)

    def map_species(self, sci_name: str, com_name: str) -> Tuple[str, bool]:
        """Maps BirdNET species detection to target taxonomy class.

        Audit Rules:
        1. Non-events (silence, no_detection, none, noise/nocall, envrnm) -> ("", False)
        2. Target species (Quelea, Weaver, Bulbul) -> (target_class, True)
        3. Avian protection:
           a. All Bee-eaters (European, Blue-cheeked, Green, etc. / Meropidae) -> ("non_target_bird", False)
           b. Avian name exceptions (Rain Quail, Catbird, Frogmouth, etc.) -> ("non_target_bird", False)
           c. Known avian species in authoritative catalog -> ("non_target_bird", False)
        4. Explicit environmental sound whitelist:
           Recognized non-avian anthropogenic, domestic, and Macaulay biophony -> ("environment_sounds", False)
        5. Unknown / Unrecognized labels -> ("", False) [DO NOT GUESS; preserve as unassigned]
        """
        sci_lower = (sci_name or "").strip().lower()
        com_lower = (com_name or "").strip().lower()

        # 1. Non-event / silence / empty / background noise (nocall)
        if not sci_lower or not com_lower or sci_lower in NON_EVENT_LABELS or com_lower in NON_EVENT_LABELS:
            return "", False

        # 2. Target species check
        if sci_lower in BIRDNET_TARGET_MAP:
            return BIRDNET_TARGET_MAP[sci_lower], True
        if com_lower in BIRDNET_TARGET_MAP:
            return BIRDNET_TARGET_MAP[com_lower], True

        # 3. Avian protection:
        # a. All Bee-eaters (Merops / Meropidae) must map to non_target_bird
        if _is_bee_eater(sci_lower, com_lower):
            return "non_target_bird", False

        # b. Avian exceptions (Rain Quail, Squirrel Cuckoo, Catbird, Frogmouth)
        if any(exc in com_lower for exc in AVIAN_NAME_EXCEPTIONS):
            return "non_target_bird", False

        # c. Authoritative known avian species catalog
        if sci_lower in KNOWN_AVIAN_SPECIES or com_lower in KNOWN_AVIAN_SPECIES:
            return "non_target_bird", False

        # 4. Explicit environmental sound whitelist
        if sci_lower in ENVIRONMENTAL_WHITELIST or com_lower in ENVIRONMENTAL_WHITELIST:
            return "environment_sounds", False

        for kw in NON_AVIAN_KEYWORDS:
            pattern = rf"\b{re.escape(kw)}\b"
            if re.search(pattern, com_lower) or re.search(pattern, sci_lower):
                if not _is_bee_eater(sci_lower, com_lower):
                    return "environment_sounds", False

        # 5. Unknown / unrecognized labels -> do not guess!
        return "", False

        # 6. If catalog was loaded and label is not recognized: DO NOT GUESS! Preserve as unassigned.
        if KNOWN_AVIAN_SPECIES:
            return "", False

        # Fallback only if catalog failed to load: check if binomial
        if len(sci_lower.split()) == 2:
            return "non_target_bird", False

        return "", False

    def _parse_results_csv(
        self,
        result_csv_path: Optional[str],
        recording_id: str,
        file_path: str,
        effective_duration_sec: float,
    ) -> List[BirdNetPrediction]:
        """Parses a BirdNET results CSV and populates predictions with empty window accounting."""
        detections: List[BirdNetPrediction] = []
        detected_intervals: Set[Tuple[float, float]] = set()

        if result_csv_path and os.path.exists(result_csv_path):
            with open(result_csv_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        start_s = float(row.get("Start (s)", 0.0))
                        end_s = float(row.get("End (s)", min(self.window_duration_sec, effective_duration_sec)))
                        conf = float(row.get("Confidence", 0.0))
                        sci = row.get("Scientific name", "").strip()
                        com = row.get("Common name", "").strip()

                        mapped_cls, is_target = self.map_species(sci, com)
                        sci_l = sci.lower()
                        if sci_l in NON_EVENT_LABELS:
                            det_status = "no_detection"
                        elif not mapped_cls:
                            det_status = "unrecognized_label"
                        else:
                            det_status = "detected"

                        pred = BirdNetPrediction(
                            recording_id=recording_id,
                            file_path=file_path,
                            start_sec=round(start_s, 4),
                            end_sec=round(end_s, 4),
                            scientific_name=sci,
                            common_name=com,
                            confidence=round(conf, 6),
                            mapped_target_class=mapped_cls,
                            is_target_species=is_target,
                            detection_status=det_status,
                            model_version=self.model_version,
                            inference_config=self._config_json,
                        )
                        detections.append(pred)
                        detected_intervals.add((pred.start_sec, pred.end_sec))
                    except Exception as parse_err:
                        logger.warning("Error parsing BirdNET result row: %s", parse_err)

        # Generate explicit no_detection records for any 3-second segments that had no detections
        step_s = self.window_duration_sec - self.overlap if self.overlap < self.window_duration_sec else self.window_duration_sec
        cur_s = 0.0

        if effective_duration_sec <= self.window_duration_sec:
            nominal_intervals = [(0.0, round(effective_duration_sec, 4))]
        else:
            nominal_intervals = []
            while cur_s < effective_duration_sec:
                end_s = round(min(cur_s + self.window_duration_sec, effective_duration_sec), 4)
                nominal_intervals.append((round(cur_s, 4), end_s))
                cur_s += step_s

        for n_start, n_end in nominal_intervals:
            has_det = any(
                abs(d_start - n_start) < 0.1 and abs(d_end - n_end) < 0.5
                for (d_start, d_end) in detected_intervals
            )
            if not has_det:
                empty_pred = BirdNetPrediction(
                    recording_id=recording_id,
                    file_path=file_path,
                    start_sec=n_start,
                    end_sec=n_end,
                    scientific_name="none",
                    common_name="none",
                    confidence=0.0,
                    mapped_target_class="",
                    is_target_species=False,
                    detection_status="no_detection",
                    model_version=self.model_version,
                    inference_config=self._config_json,
                )
                detections.append(empty_pred)

        detections.sort(key=lambda x: (x.start_sec, x.end_sec, -x.confidence))
        return detections

    def process_recording(
        self,
        recording_id: str,
        file_path: str,
        absolute_file_path: str,
        effective_duration_sec: float,
    ) -> List[BirdNetPrediction]:
        """Runs BirdNET on a single recording and formats predictions."""
        if not os.path.exists(absolute_file_path):
            raise FileNotFoundError(f"Audio file not found: {absolute_file_path}")

        temp_out_dir = tempfile.mkdtemp(prefix="birdnet_single_")
        try:
            cmd = [
                "python",
                "-m",
                "birdnet_analyzer.analyze",
                absolute_file_path,
                "-o",
                temp_out_dir,
                "--rtype",
                "csv",
                "--min_conf",
                str(self.min_conf),
                "--overlap",
                str(self.overlap),
                "--threads",
                str(self.threads),
                "--batch_size",
                str(self.batch_size),
                "--sensitivity",
                str(self.sensitivity),
                "--merge_consecutive",
                "0",
            ]

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )

            if proc.returncode != 0:
                logger.error("BirdNET analysis failed on %s: %s", recording_id, proc.stderr)
                fail_pred = BirdNetPrediction(
                    recording_id=recording_id,
                    file_path=file_path,
                    start_sec=0.0,
                    end_sec=effective_duration_sec,
                    scientific_name="none",
                    common_name="none",
                    confidence=0.0,
                    mapped_target_class="",
                    is_target_species=False,
                    detection_status="inference_failed",
                    model_version=self.model_version,
                    inference_config=self._config_json,
                )
                return [fail_pred]

            csv_files = [
                os.path.join(temp_out_dir, f)
                for f in os.listdir(temp_out_dir)
                if (f.endswith(".BirdNET.results.csv") or f.endswith(".results.csv") or
                    (f.endswith(".csv") and "results" in f.lower() and "param" not in f.lower()))
            ]
            result_csv = csv_files[0] if csv_files else None
            return self._parse_results_csv(
                result_csv_path=result_csv,
                recording_id=recording_id,
                file_path=file_path,
                effective_duration_sec=effective_duration_sec,
            )

        finally:
            shutil.rmtree(temp_out_dir, ignore_errors=True)

    def process_recordings_directory(
        self,
        records: Sequence[Any],
        batch_size: Optional[int] = None,
        threads: Optional[int] = None,
    ) -> List[BirdNetPrediction]:
        """Runs BirdNET directory-level batch analysis across multiple recordings in a single model execution."""
        if not records:
            return []

        b_size = batch_size if batch_size is not None else self.batch_size
        th = threads if threads is not None else self.threads

        temp_stage_dir = tempfile.mkdtemp(prefix="birdnet_batch_stage_")
        temp_out_dir = tempfile.mkdtemp(prefix="birdnet_batch_out_")

        try:
            name_to_rec = {}
            for rec in records:
                abs_path = getattr(rec, "absolute_file_path", None) or getattr(rec, "file_path", None)
                fname = getattr(rec, "file_name", None) or os.path.basename(abs_path)
                name_to_rec[fname] = rec

                dst = os.path.join(temp_stage_dir, fname)
                if not os.path.exists(dst):
                    try:
                        os.link(abs_path, dst)
                    except Exception:
                        shutil.copy2(abs_path, dst)

            cmd = [
                "python",
                "-m",
                "birdnet_analyzer.analyze",
                temp_stage_dir,
                "-o",
                temp_out_dir,
                "--rtype",
                "csv",
                "--min_conf",
                str(self.min_conf),
                "--overlap",
                str(self.overlap),
                "--threads",
                str(th),
                "--batch_size",
                str(b_size),
                "--sensitivity",
                str(self.sensitivity),
                "--merge_consecutive",
                "0",
            ]

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )

            if proc.returncode != 0:
                logger.error("BirdNET batch directory analysis failed: %s", proc.stderr)

            all_predictions = []
            for fname, rec in name_to_rec.items():
                rec_id = getattr(rec, "recording_id", "")
                rel_path = getattr(rec, "file_path", "")
                eff_dur = getattr(rec, "effective_duration_sec", 0.0)

                base = os.path.splitext(fname)[0]
                candidates = [
                    os.path.join(temp_out_dir, f"{fname}.BirdNET.results.csv"),
                    os.path.join(temp_out_dir, f"{fname}.results.csv"),
                    os.path.join(temp_out_dir, f"{base}.BirdNET.results.csv"),
                    os.path.join(temp_out_dir, f"{base}.results.csv"),
                ]
                csv_path = None
                for c in candidates:
                    if os.path.exists(c):
                        csv_path = c
                        break

                preds = self._parse_results_csv(
                    result_csv_path=csv_path,
                    recording_id=rec_id,
                    file_path=rel_path,
                    effective_duration_sec=eff_dur,
                )
                all_predictions.extend(preds)

            return all_predictions

        finally:
            shutil.rmtree(temp_stage_dir, ignore_errors=True)
            shutil.rmtree(temp_out_dir, ignore_errors=True)

    @staticmethod
    def export_predictions_csv(predictions: List[BirdNetPrediction], output_csv_path: str) -> None:
        """Exports predictions to birdnet_predictions.csv."""
        os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
        fieldnames = [
            "recording_id",
            "file_path",
            "start_sec",
            "end_sec",
            "scientific_name",
            "common_name",
            "confidence",
            "mapped_target_class",
            "is_target_species",
            "detection_status",
            "model_version",
            "inference_config",
        ]
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for p in predictions:
                writer.writerow(p.to_dict())
        logger.info("Exported %d BirdNET predictions to %s", len(predictions), output_csv_path)
