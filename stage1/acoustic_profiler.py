"""
stage1/acoustic_profiler.py — Sublayer 1.2: Acoustic Feature Extraction
========================================================================
Analyses the audio track using Librosa and produces two output files:

  1. ``acoustic_profile_compact.json`` (TOKEN-EFFICIENT)
     Per-second aggregated buckets — this is the feed for Stage 2 and
     eventual Stage 3 LLM calls.  A 60-min video produces ≈ 3,600 entries
     vs. ≈ 112,000 raw frames — a 97% reduction in JSON size.

  2. ``acoustic_profile_raw.npz`` (HIGH-PRECISION BINARY)
     Full per-frame NumPy arrays stored as a compressed binary archive.
     Used internally by Stage 2 for precise peak detection without
     generating a massive JSON file.

Hindi-specific tuning
---------------------
- ``PITCH_FMIN = 60 Hz``, ``PITCH_FMAX = 500 Hz``  (wider range for Hindi
  female voices which can sustain higher F0 in conversational Bollywood-
  style speech).
- ``SILENCE_TOP_DB = 28 dB``  (less aggressive than the English default of
  35 dB, since Hindi has shorter natural pauses and faster syllable rates).

Compact output schema (acoustic_profile_compact.json):
    {
        "sample_rate": 16000,
        "bucket_size_s": 1.0,
        "total_buckets": 3600,
        "buckets": [
            {
                "bucket": 0,
                "time_s": 0.0,
                "mean_rms_db": -32.1,
                "peak_rms_db": -18.4,
                "mean_pitch_hz": 175.3,
                "pitch_variance_hz": 22.5,
                "silence_ratio": 0.12
            },
            ...
        ]
    }

Usage (standalone):
    profiler = AcousticProfiler("/path/to/audio.wav")
    compact = profiler.run()   # returns compact dict; NPZ also saved
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class AcousticProfiler:
    """
    Extracts per-frame acoustic features from a WAV file using Librosa,
    then aggregates them into token-efficient per-second compact buckets.

    Parameters
    ----------
    audio_path : str | Path
        Path to the mono WAV audio file.
    output_dir : str | Path, optional
        Directory to write output files.
    hop_length : int, optional
        Samples between analysis frames. Defaults to ``config.ACOUSTIC_HOP_LENGTH``.
    frame_length : int, optional
        FFT window size. Defaults to ``config.ACOUSTIC_FRAME_LENGTH``.
    rms_min_db : float, optional
        Floor dB for silent frames. Defaults to ``config.RMS_MIN_DB``.
    pitch_fmin : float, optional
        Minimum pitch Hz. Defaults to ``config.PITCH_FMIN``.
    pitch_fmax : float, optional
        Maximum pitch Hz. Defaults to ``config.PITCH_FMAX``.
    silence_top_db : float, optional
        dB below peak = silence. Defaults to ``config.SILENCE_TOP_DB``.
    bucket_size_s : float, optional
        Aggregation window in seconds. Defaults to ``config.ACOUSTIC_BUCKET_SIZE_S``.
    """

    def __init__(
        self,
        audio_path: str | Path,
        output_dir: str | Path = None,
        hop_length: int = config.ACOUSTIC_HOP_LENGTH,
        frame_length: int = config.ACOUSTIC_FRAME_LENGTH,
        rms_min_db: float = config.RMS_MIN_DB,
        pitch_fmin: float = config.PITCH_FMIN,
        pitch_fmax: float = config.PITCH_FMAX,
        silence_top_db: float = config.SILENCE_TOP_DB,
        bucket_size_s: float = config.ACOUSTIC_BUCKET_SIZE_S,
    ) -> None:
        self.audio_path = Path(audio_path).resolve()
        self.output_dir = Path(output_dir or config.STAGE1_OUTPUT_DIR).resolve()
        self.hop_length = hop_length
        self.frame_length = frame_length
        self.rms_min_db = rms_min_db
        self.pitch_fmin = pitch_fmin
        self.pitch_fmax = pitch_fmax
        self.silence_top_db = silence_top_db
        self.bucket_size_s = bucket_size_s

        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Extract acoustic features and save both compact JSON and raw NPZ.

        Returns
        -------
        dict
            Compact per-second profile (the token-efficient representation).

        Raises
        ------
        ImportError
            If ``librosa`` or ``numpy`` is not installed.
        FileNotFoundError
            If the audio file does not exist.
        """
        try:
            import librosa  # type: ignore
            import numpy as np  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "librosa and numpy are required for AcousticProfiler. "
                "Install: pip install librosa numpy"
            ) from exc

        logger.info("Loading audio for acoustic profiling: %s", self.audio_path)
        y, sr = librosa.load(str(self.audio_path), sr=None, mono=True)
        logger.info("Audio loaded — SR=%d Hz, duration=%.2f s", sr, len(y) / sr)

        # ── Extract per-frame features ─────────────────────────────────
        logger.info("Extracting per-frame RMS energy …")
        rms_db = self._compute_rms_db(y, librosa, np)

        logger.info("Extracting per-frame pitch (pyin) — Hindi range %.0f–%.0f Hz …",
                    self.pitch_fmin, self.pitch_fmax)
        pitch_hz, pitch_conf = self._compute_pitch(y, sr, librosa, np)

        logger.info("Computing silence mask (top_db=%d dB) …", self.silence_top_db)
        silence_mask = self._compute_silence_mask(y, sr, librosa, np)

        # Align all arrays to shortest length
        n_frames = min(len(rms_db), len(pitch_hz), len(silence_mask))
        frame_dur = self.hop_length / sr

        # ── Save raw NPZ (binary, no JSON overhead) ────────────────────
        npz_path = self.output_dir / config.ACOUSTIC_RAW_NPZ_FILENAME
        self._save_npz(
            npz_path,
            rms_db=rms_db[:n_frames],
            pitch_hz=pitch_hz[:n_frames],
            pitch_conf=pitch_conf[:n_frames],
            silence_mask=silence_mask[:n_frames],
            sample_rate=sr,
            hop_length=self.hop_length,
            frame_duration_s=frame_dur,
        )
        logger.info("Raw per-frame data saved (binary NPZ) → %s", npz_path)

        # ── Build compact per-second buckets ───────────────────────────
        compact = self._aggregate_to_buckets(
            rms_db[:n_frames],
            pitch_hz[:n_frames],
            pitch_conf[:n_frames],
            silence_mask[:n_frames],
            frame_dur=frame_dur,
            sr=sr,
            np=np,
        )

        compact_path = self.output_dir / config.ACOUSTIC_COMPACT_FILENAME
        self._save_json(compact, compact_path)
        logger.info(
            "Compact acoustic profile saved → %s  (%d buckets of %.1f s each)",
            compact_path,
            compact["total_buckets"],
            self.bucket_size_s,
        )
        return compact

    # ------------------------------------------------------------------ #
    # Private — per-frame feature extractors
    # ------------------------------------------------------------------ #

    def _compute_rms_db(self, y, librosa, np):
        """RMS energy in dB per frame, floored at ``rms_min_db``."""
        rms_linear = librosa.feature.rms(
            y=y,
            frame_length=self.frame_length,
            hop_length=self.hop_length,
        )[0]
        rms_db = librosa.amplitude_to_db(rms_linear, ref=np.max)
        rms_db = np.clip(rms_db, self.rms_min_db, None)
        logger.debug(
            "RMS: %d frames, max=%.1f dB, min=%.1f dB",
            len(rms_db), rms_db.max(), rms_db.min(),
        )
        return rms_db

    def _compute_pitch(self, y, sr, librosa, np):
        """
        Fundamental frequency (F0) via probabilistic YIN (pyin).
        Falls back to standard YIN if pyin raises an error.

        Hindi-specific: wider fmin/fmax captures the full vocal range of
        both male (60–200 Hz) and female (150–500 Hz) Hindi speakers.
        """
        try:
            f0, _, voiced_prob = librosa.pyin(
                y,
                fmin=self.pitch_fmin,
                fmax=self.pitch_fmax,
                sr=sr,
                hop_length=self.hop_length,
                fill_na=0.0,
            )
            f0 = np.nan_to_num(f0, nan=0.0)
            voiced_prob = np.nan_to_num(voiced_prob, nan=0.0)
            logger.debug("Pitch (pyin): %d frames", len(f0))
            return f0, voiced_prob
        except Exception as exc:
            logger.warning("pyin failed (%s), falling back to yin …", exc)
            f0 = librosa.yin(
                y,
                fmin=self.pitch_fmin,
                fmax=self.pitch_fmax,
                sr=sr,
                hop_length=self.hop_length,
            )
            f0 = np.nan_to_num(f0, nan=0.0)
            conf = (f0 > 0).astype(float)
            logger.debug("Pitch (yin): %d frames", len(f0))
            return f0, conf

    def _compute_silence_mask(self, y, sr, librosa, np):
        """
        Boolean per-frame silence mask (True = silent).

        Hindi uses SILENCE_TOP_DB=28 (vs 35 for English) to avoid
        over-segmenting fast Hindi consonant clusters as silence.
        """
        n_total = 1 + len(y) // self.hop_length
        intervals = librosa.effects.split(y, top_db=self.silence_top_db)

        is_voiced = np.zeros(len(y), dtype=bool)
        for s, e in intervals:
            is_voiced[s:e] = True

        mask = np.ones(n_total, dtype=bool)  # True = silence
        for fi in range(n_total):
            c = fi * self.hop_length
            if c < len(is_voiced) and is_voiced[c]:
                mask[fi] = False

        pct_silent = 100 * mask.sum() / max(n_total, 1)
        logger.debug("Silence: %.1f%% of frames", pct_silent)
        return mask

    # ------------------------------------------------------------------ #
    # Private — token-reduction: per-second aggregation
    # ------------------------------------------------------------------ #

    def _aggregate_to_buckets(
        self,
        rms_db,
        pitch_hz,
        pitch_conf,
        silence_mask,
        frame_dur: float,
        sr: int,
        np,
    ) -> dict:
        """
        Aggregate per-frame arrays into compact per-second buckets.

        For each bucket (default 1 s), compute:
        - ``mean_rms_db``      — average loudness
        - ``peak_rms_db``      — loudest frame (key for saliency detection)
        - ``mean_pitch_hz``    — average voiced pitch (0 for silence)
        - ``pitch_variance_hz``— std dev of voiced pitch (emotional variation)
        - ``silence_ratio``    — fraction of frames that are silent

        Token savings example:
            60-min audio → 112,500 frames → 3,600 buckets = 97% reduction.

        Returns
        -------
        dict
            Compact profile with ``buckets`` list.
        """
        frames_per_bucket = max(1, int(round(self.bucket_size_s / frame_dur)))
        n_frames = len(rms_db)
        buckets = []

        for b_idx, start in enumerate(range(0, n_frames, frames_per_bucket)):
            end = min(start + frames_per_bucket, n_frames)
            b_rms = rms_db[start:end]
            b_pitch = pitch_hz[start:end]
            b_silence = silence_mask[start:end]

            # Only include voiced frames in pitch stats to avoid 0 Hz skew
            voiced_pitch = b_pitch[b_pitch > 0]

            mean_rms = float(np.mean(b_rms))
            peak_rms = float(np.max(b_rms))
            mean_pitch = float(np.mean(voiced_pitch)) if len(voiced_pitch) > 0 else 0.0
            pitch_var = float(np.std(voiced_pitch)) if len(voiced_pitch) > 1 else 0.0
            silence_ratio = float(np.mean(b_silence))

            buckets.append(
                {
                    "bucket": b_idx,
                    "time_s": round(b_idx * self.bucket_size_s, 3),
                    "mean_rms_db": round(mean_rms, 3),
                    "peak_rms_db": round(peak_rms, 3),
                    "mean_pitch_hz": round(mean_pitch, 3),
                    "pitch_variance_hz": round(pitch_var, 3),
                    "silence_ratio": round(silence_ratio, 4),
                }
            )

        return {
            "sample_rate": int(sr),
            "hop_length": self.hop_length,
            "bucket_size_s": self.bucket_size_s,
            "frames_per_bucket": frames_per_bucket,
            "total_buckets": len(buckets),
            "buckets": buckets,
        }

    # ------------------------------------------------------------------ #
    # Private — save helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _save_npz(
        path: Path,
        rms_db,
        pitch_hz,
        pitch_conf,
        silence_mask,
        sample_rate: int,
        hop_length: int,
        frame_duration_s: float,
    ) -> None:
        """Save full per-frame arrays as a compressed NumPy archive (.npz)."""
        import numpy as np  # type: ignore

        np.savez_compressed(
            str(path),
            rms_db=rms_db.astype(np.float32),
            pitch_hz=pitch_hz.astype(np.float32),
            pitch_conf=pitch_conf.astype(np.float32),
            silence_mask=silence_mask.astype(np.bool_),
            metadata=np.array(
                [sample_rate, hop_length, frame_duration_s], dtype=np.float64
            ),
        )
        logger.debug("Saved NPZ: %s", path)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _validate_inputs(self) -> None:
        if not self.audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {self.audio_path}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
