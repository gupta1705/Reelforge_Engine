"""
stage2/synchronizer.py — Sublayer 2.1: Multimodal Synchronization
==================================================================
Loads all five Stage 1 output files and aligns them onto a shared
**1-second time grid**, producing a single ``metadata_vector.json``.

Each entry in the vector represents one second of the video and
bundles every extracted signal:

  - Acoustic features  (from ``acoustic_profile_compact.json``)
  - Transcript density (from ``transcript.json`` — words per window)
  - Speaker activity   (from ``diarization.json`` — unique speakers, changes)
  - Visual activity    (from ``scene_boundaries.json`` — nearby scene cuts)

This unified representation is the input to the Pre-Filter (Sublayer 2.2)
and removes the need for any downstream module to re-read the individual
Stage 1 files.

Output schema (metadata_vector.json):
    {
        "source_video": "/path/to/video.mp4",
        "total_seconds": 3600,
        "grid_size_s": 1.0,
        "vector": [
            {
                "t": 0.0,
                "mean_rms_db": -32.1,
                "peak_rms_db": -18.4,
                "mean_pitch_hz": 175.3,
                "pitch_variance_hz": 22.5,
                "silence_ratio": 0.12,
                "words_in_window": 8,
                "chars_in_window": 42,
                "unique_speakers": 1,
                "speaker_changes": 0,
                "dominant_speaker": "SPEAKER_00",
                "has_scene_change": false,
                "scene_change_type": null,
                "n_scene_changes": 0
            },
            ...
        ]
    }

Usage (standalone):
    sync = Synchronizer(
        acoustic_path="outputs/stage1/acoustic_profile_compact.json",
        transcript_path="outputs/stage1/transcript.json",
        diarization_path="outputs/stage1/diarization.json",
        scene_path="outputs/stage1/scene_boundaries.json",
    )
    vector = sync.run()
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class Synchronizer:
    """
    Aligns all Stage 1 modalities onto a 1-second time grid.

    Parameters
    ----------
    acoustic_path : str | Path
        Path to ``acoustic_profile_compact.json``.
    transcript_path : str | Path
        Path to ``transcript.json``.
    diarization_path : str | Path
        Path to ``diarization.json``. Pass ``None`` to skip (no diarization).
    scene_path : str | Path
        Path to ``scene_boundaries.json``.
    output_dir : str | Path, optional
        Directory to write ``metadata_vector.json``.
    source_video : str, optional
        Original video path (stored in output metadata).
    grid_size_s : float, optional
        Time grid resolution in seconds. Defaults to 1.0.
    """

    def __init__(
        self,
        acoustic_path: str | Path,
        transcript_path: str | Path,
        diarization_path: str | Path | None,
        scene_path: str | Path,
        output_dir: str | Path = None,
        source_video: str = "",
        grid_size_s: float = 1.0,
    ) -> None:
        self.acoustic_path = Path(acoustic_path)
        self.transcript_path = Path(transcript_path)
        self.diarization_path = Path(diarization_path) if diarization_path else None
        self.scene_path = Path(scene_path)
        self.output_dir = Path(output_dir or config.STAGE2_OUTPUT_DIR)
        self.source_video = source_video
        self.grid_size_s = grid_size_s

        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Build the unified metadata vector and save it.

        Returns
        -------
        dict
            The complete metadata vector manifest.
        """
        logger.info("Loading Stage 1 outputs …")
        acoustic = self._load_json(self.acoustic_path)
        transcript = self._load_json(self.transcript_path)
        diarization = self._load_json(self.diarization_path) if self.diarization_path else None
        scenes = self._load_json(self.scene_path)

        logger.info("Building time grid (grid_size=%.1f s) …", self.grid_size_s)
        total_seconds = self._infer_duration(acoustic, scenes, transcript)
        n_buckets = int(total_seconds / self.grid_size_s) + 1

        logger.info("Total grid buckets: %d (%.0f s video)", n_buckets, total_seconds)

        # Build lookup tables indexed by integer second (bucket)
        acoustic_map = self._build_acoustic_map(acoustic)
        word_map, char_map = self._build_word_map(transcript)
        speaker_map = self._build_speaker_map(diarization)
        scene_map = self._build_scene_map(scenes)

        # Assemble the vector
        vector = []
        for b in range(n_buckets):
            t = round(b * self.grid_size_s, 3)
            ac = acoustic_map.get(b, self._default_acoustic())
            sp = speaker_map.get(b, self._default_speaker())
            sc = scene_map.get(b, self._default_scene())

            vector.append(
                {
                    "t": t,
                    # ── Acoustic ──────────────────────────────────────
                    "mean_rms_db": ac["mean_rms_db"],
                    "peak_rms_db": ac["peak_rms_db"],
                    "mean_pitch_hz": ac["mean_pitch_hz"],
                    "pitch_variance_hz": ac["pitch_variance_hz"],
                    "silence_ratio": ac["silence_ratio"],
                    # ── Transcript density ────────────────────────────
                    "words_in_window": word_map.get(b, 0),
                    "chars_in_window": char_map.get(b, 0),
                    # ── Speaker ───────────────────────────────────────
                    "unique_speakers": sp["unique_speakers"],
                    "speaker_changes": sp["speaker_changes"],
                    "dominant_speaker": sp["dominant_speaker"],
                    # ── Visual ────────────────────────────────────────
                    "has_scene_change": sc["has_scene_change"],
                    "scene_change_type": sc["scene_change_type"],
                    "n_scene_changes": sc["n_scene_changes"],
                }
            )

        result = {
            "source_video": self.source_video,
            "grid_size_s": self.grid_size_s,
            "total_seconds": round(total_seconds, 2),
            "total_buckets": n_buckets,
            "vector": vector,
        }

        out_path = self.output_dir / config.METADATA_VECTOR_FILENAME
        self._save_json(result, out_path)
        logger.info(
            "Metadata vector saved → %s  (%d buckets)", out_path, n_buckets
        )
        return result

    # ------------------------------------------------------------------ #
    # Private — duration inference
    # ------------------------------------------------------------------ #

    @staticmethod
    def _infer_duration(acoustic: dict, scenes: dict, transcript: dict) -> float:
        """
        Estimate video duration from whichever Stage 1 output is most reliable.
        Priority: scene data → acoustic compact → last transcript timestamp.
        """
        # From scene boundaries
        dur_scene = scenes.get("duration_s", 0.0)
        if dur_scene > 0:
            return float(dur_scene)

        # From acoustic compact (total_buckets × bucket_size_s)
        n_buckets = acoustic.get("total_buckets", 0)
        bucket_s = acoustic.get("bucket_size_s", 1.0)
        dur_acoustic = n_buckets * bucket_s
        if dur_acoustic > 0:
            return float(dur_acoustic)

        # From last word end time in transcript
        last_time = 0.0
        for seg in transcript.get("segments", []):
            last_time = max(last_time, seg.get("end", 0.0))
        return float(last_time)

    # ------------------------------------------------------------------ #
    # Private — per-modality lookup builders
    # ------------------------------------------------------------------ #

    def _build_acoustic_map(self, acoustic: dict) -> dict[int, dict]:
        """Map integer bucket index → acoustic dict."""
        bucket_s = acoustic.get("bucket_size_s", self.grid_size_s)
        mapping: dict[int, dict] = {}
        for entry in acoustic.get("buckets", []):
            b_idx = int(entry["time_s"] / self.grid_size_s)
            mapping[b_idx] = {
                "mean_rms_db": entry.get("mean_rms_db", self.rms_min_db_default()),
                "peak_rms_db": entry.get("peak_rms_db", self.rms_min_db_default()),
                "mean_pitch_hz": entry.get("mean_pitch_hz", 0.0),
                "pitch_variance_hz": entry.get("pitch_variance_hz", 0.0),
                "silence_ratio": entry.get("silence_ratio", 1.0),
            }
        logger.debug("Acoustic map: %d entries", len(mapping))
        return mapping

    def _build_word_map(self, transcript: dict) -> tuple[dict[int, int], dict[int, int]]:
        """
        Map integer bucket index → (word_count, char_count) in that window.
        Uses word midpoints to assign each word to a bucket.
        """
        word_map: dict[int, int] = defaultdict(int)
        char_map: dict[int, int] = defaultdict(int)
        for seg in transcript.get("segments", []):
            for w in seg.get("words", []):
                mid = (w.get("start", 0.0) + w.get("end", 0.0)) / 2.0
                b = int(mid / self.grid_size_s)
                word_map[b] += 1
                char_map[b] += len(w.get("word", ""))
        logger.debug("Word map: %d buckets with speech", len(word_map))
        return dict(word_map), dict(char_map)

    def _build_speaker_map(self, diarization: dict | None) -> dict[int, dict]:
        """
        Map integer bucket index → speaker activity stats.

        Tracks which speakers are active in each second and counts
        speaker transitions (critical signal for conversation engagement).
        """
        if diarization is None:
            return {}

        # Accumulate per-bucket speaker sets and transition counts
        bucket_speakers: dict[int, set] = defaultdict(set)
        bucket_changes: dict[int, int] = defaultdict(int)

        prev_speaker: dict[int, str] = {}  # bucket → last seen speaker

        for seg in diarization.get("segments", []):
            speaker = seg.get("speaker", "UNKNOWN")
            # Cover all buckets this segment spans
            start_b = int(seg.get("start", 0.0) / self.grid_size_s)
            end_b = int(seg.get("end", 0.0) / self.grid_size_s)
            for b in range(start_b, end_b + 1):
                if speaker != prev_speaker.get(b):
                    bucket_changes[b] += 1
                    prev_speaker[b] = speaker
                bucket_speakers[b].add(speaker)

        mapping: dict[int, dict] = {}
        for b, speakers in bucket_speakers.items():
            # Dominant speaker = the one who appears in the most word-level entries
            # (approximated here as the first unique speaker in segment order)
            dominant = next(iter(speakers)) if speakers else "UNKNOWN"
            mapping[b] = {
                "unique_speakers": len(speakers),
                "speaker_changes": bucket_changes.get(b, 0),
                "dominant_speaker": dominant,
            }

        # Refine dominant speaker using diarization word-level data if available
        dominant_counter: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for seg in diarization.get("segments", []):
            speaker = seg.get("speaker", "UNKNOWN")
            for w in seg.get("words", []):
                mid = (w.get("start", 0.0) + w.get("end", 0.0)) / 2.0
                b = int(mid / self.grid_size_s)
                dominant_counter[b][speaker] += 1

        for b, counts in dominant_counter.items():
            if b in mapping:
                mapping[b]["dominant_speaker"] = max(counts, key=counts.get)

        logger.debug("Speaker map: %d buckets with speaker data", len(mapping))
        return mapping

    def _build_scene_map(self, scenes: dict) -> dict[int, dict]:
        """Map integer bucket index → scene change info."""
        mapping: dict[int, dict] = defaultdict(
            lambda: {"has_scene_change": False, "scene_change_type": None, "n_scene_changes": 0}
        )
        for boundary in scenes.get("boundaries", []):
            if boundary.get("type") == "start":
                continue
            t = boundary.get("timestamp_s", 0.0)
            b = int(t / self.grid_size_s)
            mapping[b]["has_scene_change"] = True
            # If multiple scene changes land in same bucket, keep the most impactful type
            if mapping[b]["scene_change_type"] != "hard_cut":
                mapping[b]["scene_change_type"] = boundary.get("type", "unknown")
            mapping[b]["n_scene_changes"] += 1

        logger.debug("Scene map: %d buckets with scene changes", len(mapping))
        return dict(mapping)

    # ------------------------------------------------------------------ #
    # Private — default values for missing data
    # ------------------------------------------------------------------ #

    @staticmethod
    def rms_min_db_default() -> float:
        return config.RMS_MIN_DB

    @staticmethod
    def _default_acoustic() -> dict:
        return {
            "mean_rms_db": config.RMS_MIN_DB,
            "peak_rms_db": config.RMS_MIN_DB,
            "mean_pitch_hz": 0.0,
            "pitch_variance_hz": 0.0,
            "silence_ratio": 1.0,
        }

    @staticmethod
    def _default_speaker() -> dict:
        return {
            "unique_speakers": 0,
            "speaker_changes": 0,
            "dominant_speaker": "UNKNOWN",
        }

    @staticmethod
    def _default_scene() -> dict:
        return {
            "has_scene_change": False,
            "scene_change_type": None,
            "n_scene_changes": 0,
        }

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Stage 1 output not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)
