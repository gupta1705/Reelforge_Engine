"""
stage2/pre_filter.py — Sublayer 2.2: Algorithmic Pre-Filtering & Saliency Scoring
===================================================================================
Takes the unified metadata vector from the Synchronizer and outputs a ranked list
of candidate clip windows ready for Stage 3 semantic evaluation.

Processing passes
-----------------
**Pass 1 — Hard-discard heuristics**
    Rule-based elimination of clearly unengaging seconds:
    - silence_ratio > 0.60     → dead air, discard
    - words_in_window < 2      → too sparse, discard
    - mean_rms_db < -55 dB    → inaudible, discard

**Pass 2 — Per-second engagement scoring (0–100)**
    Each surviving second receives a weighted engagement score:

    score = 100 × (
        0.30 × norm(peak_rms_db)         # loudness spike
      + 0.25 × norm(words_per_sec)       # speech pace (Hindi = fast)
      + 0.15 × scene_change_bonus        # visual activity
      + 0.15 × speaker_change_bonus      # conversational dynamic
      + 0.15 × norm(pitch_variance_hz)   # emotional arousal
    )

    Hindi speech note: Normalized speech-rate is calculated against a
    Hindi-calibrated baseline (avg ~4 words/sec in conversational Hindi,
    vs ~2.5 words/sec in English). This prevents over-penalising fast
    Hindi dialogue.

**Pass 3 — Clip windowing and merging**
    A sliding window of `CLIP_WINDOW_SIZE_S` seconds slides over the
    scored timeline. Windows above `CLIP_SCORE_THRESHOLD` become
    candidate clips. Overlapping candidates are merged if overlap
    fraction exceeds `CLIP_OVERLAP_MERGE_THRESHOLD`.

Output schema (candidate_clips.json):
    {
        "total_seconds_analysed": 3600,
        "seconds_discarded": 1200,
        "seconds_scored": 2400,
        "total_candidates": 12,
        "clips": [
            {
                "rank": 1,
                "start_s": 320.0,
                "end_s": 380.0,
                "duration_s": 60.0,
                "mean_score": 74.3,
                "peak_score": 91.2,
                "peak_score_t": 347.0,
                "dominant_speaker": "SPEAKER_00",
                "n_scene_changes": 3,
                "mean_words_per_s": 4.2,
                "mean_silence_ratio": 0.08
            },
            ...
        ]
    }

Usage (standalone):
    pf = PreFilter("outputs/stage2/metadata_vector.json")
    clips = pf.run()
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)

# ── Hindi calibration baseline ─────────────────────────────────────────────
# Average conversational Hindi speech rate used to normalise words_per_sec.
# Source: linguistic studies on Hindi conversational corpora.
_HINDI_AVG_WORDS_PER_SEC = 4.0   # words/sec (English baseline: ~2.5)
_HINDI_MAX_WORDS_PER_SEC = 8.0   # fast Hindi speech ceiling for normalisation


class PreFilter:
    """
    Heuristic filter + engagement scorer + clip window selector.

    Parameters
    ----------
    vector_path : str | Path
        Path to ``metadata_vector.json`` produced by the Synchronizer.
    output_dir : str | Path, optional
        Directory to write ``candidate_clips.json``.
    max_silence_ratio : float, optional
        Hard discard threshold for silence fraction per second.
    min_words : int, optional
        Hard discard threshold for minimum words in a second.
    min_rms_db : float, optional
        Hard discard threshold for minimum loudness.
    clip_window_s : int, optional
        Sliding window size in seconds for clip candidate selection.
    clip_min_s : int, optional
        Minimum clip duration (seconds) after merging.
    clip_max_s : int, optional
        Maximum clip duration (seconds) after merging.
    score_threshold : float, optional
        Minimum mean score [0–100] for a window to become a candidate.
    overlap_merge_threshold : float, optional
        Fraction of overlap above which two candidate windows are merged.
    top_n : int, optional
        Maximum number of candidates to return.
    """

    def __init__(
        self,
        vector_path: str | Path,
        output_dir: str | Path = None,
        max_silence_ratio: float = config.FILTER_MAX_SILENCE_RATIO,
        min_words: int = config.FILTER_MIN_WORDS_PER_WINDOW,
        min_rms_db: float = config.FILTER_MIN_RMS_DB,
        clip_window_s: int = config.CLIP_WINDOW_SIZE_S,
        clip_min_s: int = config.CLIP_MIN_SIZE_S,
        clip_max_s: int = config.CLIP_MAX_SIZE_S,
        score_threshold: float = config.CLIP_SCORE_THRESHOLD,
        overlap_merge_threshold: float = config.CLIP_OVERLAP_MERGE_THRESHOLD,
        top_n: int = config.CLIP_TOP_N,
    ) -> None:
        self.vector_path = Path(vector_path)
        self.output_dir = Path(output_dir or config.STAGE2_OUTPUT_DIR)
        self.max_silence_ratio = max_silence_ratio
        self.min_words = min_words
        self.min_rms_db = min_rms_db
        self.clip_window_s = clip_window_s
        self.clip_min_s = clip_min_s
        self.clip_max_s = clip_max_s
        self.score_threshold = score_threshold
        self.overlap_merge_threshold = overlap_merge_threshold
        self.top_n = top_n

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Run all three passes and save ranked candidate clips.

        Returns
        -------
        dict
            Candidate clips manifest.
        """
        logger.info("Loading metadata vector: %s", self.vector_path)
        manifest = self._load_json(self.vector_path)
        vector: list[dict] = manifest.get("vector", [])
        grid_size = manifest.get("grid_size_s", 1.0)

        if not vector:
            logger.error("Metadata vector is empty — nothing to score.")
            return self._empty_result(0, 0)

        total = len(vector)
        logger.info("Metadata vector: %d seconds", total)

        # ── Pass 1: Hard discard ───────────────────────────────────────
        logger.info("Pass 1: Applying hard-discard heuristics …")
        surviving, n_discarded = self._hard_discard(vector)
        logger.info(
            "  Discarded %d / %d seconds (%.1f%%).",
            n_discarded, total, 100 * n_discarded / max(total, 1),
        )

        if not surviving:
            logger.warning("All seconds were discarded by heuristics.")
            return self._empty_result(total, total)

        # ── Pass 2: Engagement scoring ─────────────────────────────────
        logger.info("Pass 2: Computing engagement scores …")
        normaliser = self._build_normaliser(surviving)
        scored: list[dict] = []
        for entry in surviving:
            score = self._compute_score(entry, normaliser)
            scored.append({**entry, "engagement_score": round(score, 3)})

        scores = [s["engagement_score"] for s in scored]
        logger.info(
            "  Scores: mean=%.1f, max=%.1f, min=%.1f",
            sum(scores) / len(scores),
            max(scores),
            min(scores),
        )

        # Build a score lookup indexed by bucket index (t / grid_size)
        score_by_bucket: dict[int, float] = {}
        for entry in scored:
            b = int(entry["t"] / grid_size)
            score_by_bucket[b] = entry["engagement_score"]

        # ── Pass 3: Clip windowing and merging ─────────────────────────
        logger.info(
            "Pass 3: Sliding window (%d s) candidate selection …",
            self.clip_window_s,
        )
        total_buckets = len(vector)
        window_size = int(self.clip_window_s / grid_size)

        raw_windows = self._slide_window(
            scored=scored,
            score_by_bucket=score_by_bucket,
            vector=vector,
            window_size=window_size,
            grid_size=grid_size,
        )
        logger.info(
            "  %d raw windows above score threshold %.1f",
            len(raw_windows), self.score_threshold,
        )

        merged = self._merge_overlapping(raw_windows)
        logger.info("  %d candidates after merging overlaps", len(merged))

        # Truncate to top_n, sorted by mean_score descending
        merged.sort(key=lambda c: c["mean_score"], reverse=True)
        final_clips = merged[: self.top_n]

        # Assign ranks
        for rank, clip in enumerate(final_clips, start=1):
            clip["rank"] = rank

        result = {
            "total_seconds_analysed": total,
            "seconds_discarded": n_discarded,
            "seconds_scored": len(surviving),
            "total_candidates": len(final_clips),
            "clips": final_clips,
        }

        out_path = self.output_dir / config.CANDIDATE_CLIPS_FILENAME
        self._save_json(result, out_path)
        logger.info(
            "Candidate clips saved → %s  (%d clips)", out_path, len(final_clips)
        )
        return result

    # ------------------------------------------------------------------ #
    # Private — Pass 1: Hard discard
    # ------------------------------------------------------------------ #

    def _hard_discard(self, vector: list[dict]) -> tuple[list[dict], int]:
        """
        Apply deterministic discard rules.

        Returns
        -------
        (surviving, n_discarded)
        """
        surviving = []
        n_discarded = 0
        for entry in vector:
            if entry.get("silence_ratio", 1.0) > self.max_silence_ratio:
                n_discarded += 1
                continue
            if entry.get("words_in_window", 0) < self.min_words:
                n_discarded += 1
                continue
            if entry.get("mean_rms_db", config.RMS_MIN_DB) < self.min_rms_db:
                n_discarded += 1
                continue
            surviving.append(entry)
        return surviving, n_discarded

    # ------------------------------------------------------------------ #
    # Private — Pass 2: Engagement scoring
    # ------------------------------------------------------------------ #

    def _build_normaliser(self, entries: list[dict]) -> dict:
        """
        Compute the min/max range of each scoring feature across
        all surviving seconds (used for min-max normalisation).
        """
        def _range(key: str, default=0.0) -> tuple[float, float]:
            vals = [e.get(key, default) for e in entries]
            lo, hi = min(vals), max(vals)
            return lo, max(hi, lo + 1e-9)  # avoid divide-by-zero

        return {
            "peak_rms_db": _range("peak_rms_db", config.RMS_MIN_DB),
            "words_per_sec": (0.0, _HINDI_MAX_WORDS_PER_SEC),   # Hindi-calibrated
            "pitch_variance_hz": _range("pitch_variance_hz", 0.0),
        }

    def _compute_score(self, entry: dict, normaliser: dict) -> float:
        """
        Compute a 0–100 engagement score for one second of video.

        Weights are defined in config.py and must sum to 1.0.
        """
        def norm(val: float, key: str) -> float:
            lo, hi = normaliser[key]
            return max(0.0, min(1.0, (val - lo) / (hi - lo)))

        # ── Feature 1: Loudness spike (peak RMS dB) ───────────────────
        loudness = norm(entry.get("peak_rms_db", config.RMS_MIN_DB), "peak_rms_db")

        # ── Feature 2: Speech rate (words/sec) — Hindi calibrated ─────
        words = entry.get("words_in_window", 0)
        speech_rate = norm(float(words), "words_per_sec")

        # ── Feature 3: Visual activity (scene change bonus) ───────────
        scene_bonus = 1.0 if entry.get("has_scene_change", False) else 0.0
        # Extra bonus for hard cuts (more impactful visually)
        if entry.get("scene_change_type") == "hard_cut":
            scene_bonus = 1.0
        elif entry.get("scene_change_type") == "crossfade":
            scene_bonus = 0.6

        # ── Feature 4: Speaker change bonus ───────────────────────────
        speaker_changes = entry.get("speaker_changes", 0)
        unique_speakers = entry.get("unique_speakers", 1)
        # Multi-speaker dialogue is more engaging; cap bonus at 1.0
        speaker_bonus = min(1.0, (speaker_changes * 0.4) + (max(0, unique_speakers - 1) * 0.3))

        # ── Feature 5: Pitch variance (emotional arousal) ─────────────
        pitch_var = norm(entry.get("pitch_variance_hz", 0.0), "pitch_variance_hz")

        score = 100.0 * (
            config.SCORE_WEIGHT_LOUDNESS      * loudness
            + config.SCORE_WEIGHT_SPEECH_RATE * speech_rate
            + config.SCORE_WEIGHT_SCENE_CHANGE * scene_bonus
            + config.SCORE_WEIGHT_SPEAKER_CHANGE * speaker_bonus
            + config.SCORE_WEIGHT_PITCH_VARIANCE * pitch_var
        )
        return min(100.0, max(0.0, score))

    # ------------------------------------------------------------------ #
    # Private — Pass 3: Sliding window & merging
    # ------------------------------------------------------------------ #

    def _slide_window(
        self,
        scored: list[dict],
        score_by_bucket: dict[int, float],
        vector: list[dict],
        window_size: int,
        grid_size: float,
    ) -> list[dict]:
        """
        Slide a fixed-size window across the scored timeline.

        **Scoring**: only the seconds that survived Pass 1 (i.e. have an
        entry in ``score_by_bucket``) contribute to the window mean.  Silence
        / sparse seconds (score = 0 placeholder) are excluded from the
        mean but DO count against the speech-density gate.

        A window is a candidate only when:
          1. At least ``MIN_SPEECH_DENSITY`` fraction of seconds have speech.
          2. The mean score of those speech seconds >= ``score_threshold``.
        """
        MIN_SPEECH_DENSITY = 0.10   # at least 10% of the window must have speech
        n = len(vector)
        candidates = []

        for start_b in range(0, n - window_size + 1, 1):
            end_b = start_b + window_size - 1
            window_entries = vector[start_b : end_b + 1]

            # Collect scores only for seconds that survived Pass 1
            speech_scores = []
            for e in window_entries:
                b = int(e["t"] / grid_size)
                sc = score_by_bucket.get(b)
                if sc is not None:   # None means discarded in Pass 1
                    speech_scores.append(sc)

            if not speech_scores:
                continue

            # Speech-density gate
            speech_density = len(speech_scores) / len(window_entries)
            if speech_density < MIN_SPEECH_DENSITY:
                continue

            mean_score = sum(speech_scores) / len(speech_scores)
            if mean_score < self.score_threshold:
                continue

            peak_score = max(speech_scores)
            # Find the bucket where the peak occurred
            peak_t = window_entries[0]["t"]
            for e in window_entries:
                b = int(e["t"] / grid_size)
                if score_by_bucket.get(b) == peak_score:
                    peak_t = e["t"]
                    break

            # Aggregate stats for the clip metadata
            total_words = sum(e.get("words_in_window", 0) for e in window_entries)
            n_speech = max(len(speech_scores), 1)
            mean_words_per_s = total_words / max(len(window_entries), 1)
            mean_silence = sum(e.get("silence_ratio", 0) for e in window_entries) / max(len(window_entries), 1)
            n_scene_changes = sum(e.get("n_scene_changes", 0) for e in window_entries)

            # Dominant speaker: most frequent across the window
            speaker_counts: dict[str, int] = {}
            for e in window_entries:
                sp = e.get("dominant_speaker", "UNKNOWN")
                speaker_counts[sp] = speaker_counts.get(sp, 0) + 1
            dominant_sp = max(speaker_counts, key=speaker_counts.get) if speaker_counts else "UNKNOWN"

            start_s = window_entries[0]["t"]
            end_s = window_entries[-1]["t"] + grid_size

            candidates.append(
                {
                    "start_s": round(start_s, 2),
                    "end_s": round(end_s, 2),
                    "duration_s": round(end_s - start_s, 2),
                    "mean_score": round(mean_score, 2),
                    "peak_score": round(peak_score, 2),
                    "peak_score_t": round(peak_t, 2),
                    "speech_density": round(speech_density, 3),
                    "dominant_speaker": dominant_sp,
                    "n_scene_changes": n_scene_changes,
                    "mean_words_per_s": round(mean_words_per_s, 2),
                    "mean_silence_ratio": round(mean_silence, 4),
                }
            )

        return candidates

    def _merge_overlapping(self, candidates: list[dict]) -> list[dict]:
        """
        Greedily merge candidate windows that overlap by more than
        ``overlap_merge_threshold`` of the shorter window's duration.

        Merged clip inherits the higher mean_score and the union time span.
        """
        if not candidates:
            return []

        # Sort by start time
        candidates = sorted(candidates, key=lambda c: c["start_s"])
        merged = [candidates[0]]

        for curr in candidates[1:]:
            prev = merged[-1]
            # Compute overlap
            overlap = max(0.0, min(prev["end_s"], curr["end_s"]) - max(prev["start_s"], curr["start_s"]))
            shorter_dur = min(prev["duration_s"], curr["duration_s"])
            overlap_frac = overlap / max(shorter_dur, 1e-9)

            if overlap_frac >= self.overlap_merge_threshold:
                # Merge: extend end, keep best score metadata
                new_end = max(prev["end_s"], curr["end_s"])
                # Clip merged duration to max allowed
                new_dur = min(new_end - prev["start_s"], float(self.clip_max_s))
                new_end = prev["start_s"] + new_dur

                merged[-1] = {
                    "start_s": prev["start_s"],
                    "end_s": round(new_end, 2),
                    "duration_s": round(new_dur, 2),
                    "mean_score": round(max(prev["mean_score"], curr["mean_score"]), 2),
                    "peak_score": round(max(prev["peak_score"], curr["peak_score"]), 2),
                    "peak_score_t": prev["peak_score_t"] if prev["peak_score"] >= curr["peak_score"] else curr["peak_score_t"],
                    "speech_density": round((prev.get("speech_density", 0) + curr.get("speech_density", 0)) / 2, 3),
                    "dominant_speaker": prev["dominant_speaker"],
                    "n_scene_changes": max(prev["n_scene_changes"], curr["n_scene_changes"]),
                    "mean_words_per_s": round((prev["mean_words_per_s"] + curr["mean_words_per_s"]) / 2, 2),
                    "mean_silence_ratio": round((prev["mean_silence_ratio"] + curr["mean_silence_ratio"]) / 2, 4),
                }
            else:
                # Only append if meets minimum duration
                if curr["duration_s"] >= self.clip_min_s:
                    merged.append(curr)

        # Filter merged list by min duration
        merged = [c for c in merged if c["duration_s"] >= self.clip_min_s]
        return merged

    # ------------------------------------------------------------------ #
    # Private — helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _empty_result(total: int, discarded: int) -> dict:
        return {
            "total_seconds_analysed": total,
            "seconds_discarded": discarded,
            "seconds_scored": 0,
            "total_candidates": 0,
            "clips": [],
        }

    def _validate_inputs(self) -> None:
        if not self.vector_path.exists():
            raise FileNotFoundError(
                f"Metadata vector not found: {self.vector_path}\n"
                "Run Stage 2 Synchronizer first."
            )

    @staticmethod
    def _load_json(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)
