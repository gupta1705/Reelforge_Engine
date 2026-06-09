"""
stage1/diarizer.py — Sublayer 1.1c: Speaker Diarization via pyannote.audio
===========================================================================
Identifies *who* is speaking at every millisecond of the audio by merging:
  1. Pyannote's diarization timeline (speaker segments with timestamps)
  2. WhisperX word-level transcript (text with per-word timestamps)

This produces a transcript enriched with ``speaker`` labels, enabling
the downstream saliency scorer (Stage 2) to detect speaker changes
and measure per-speaker speaking time.

Output schema (diarization.json):
    {
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "segments": [
            {
                "id": 0,
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 4.2,
                "text": "Welcome to the show.",
                "words": [
                    {"word": "Welcome", "start": 0.10, "end": 0.55,
                     "score": 0.98, "speaker": "SPEAKER_00"},
                    ...
                ]
            },
            ...
        ]
    }

Prerequisites:
    - Set the ``HF_TOKEN`` environment variable with a valid HuggingFace
      token that has accepted the pyannote model licence.
    - ``pip install pyannote.audio``

Usage (standalone):
    d = Diarizer(audio_path="/path/to/audio.wav", transcript=transcript_dict)
    result = d.run()
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class Diarizer:
    """
    Speaker diarization via pyannote.audio fused with a WhisperX transcript.

    Parameters
    ----------
    audio_path : str | Path
        Path to the extracted mono WAV file.
    transcript : dict
        The transcript dict produced by :class:`~stage1.transcriber.Transcriber`.
    output_dir : str | Path, optional
        Directory to write ``diarization.json``.
    hf_token : str | None, optional
        HuggingFace API token. Falls back to ``config.HF_TOKEN``.
    pipeline_id : str, optional
        HuggingFace model ID for the pyannote pipeline.
    min_speakers : int | None, optional
        Minimum expected number of speakers (``None`` = auto).
    max_speakers : int | None, optional
        Maximum expected number of speakers (``None`` = auto).
    """

    def __init__(
        self,
        audio_path: str | Path,
        transcript: dict,
        output_dir: str | Path = None,
        hf_token: str | None = None,
        pipeline_id: str = config.PYANNOTE_PIPELINE,
        min_speakers: int | None = config.MIN_SPEAKERS,
        max_speakers: int | None = config.MAX_SPEAKERS,
    ) -> None:
        self.audio_path = Path(audio_path).resolve()
        self.transcript = transcript
        self.output_dir = Path(output_dir or config.STAGE1_OUTPUT_DIR).resolve()
        self.hf_token = hf_token or config.HF_TOKEN
        self.pipeline_id = pipeline_id
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Run diarization and merge with the WhisperX transcript.

        Returns
        -------
        dict
            Diarization-enriched transcript with ``speakers`` and ``segments``.

        Raises
        ------
        EnvironmentError
            If ``HF_TOKEN`` is not set and pyannote requires authentication.
        ImportError
            If ``pyannote.audio`` is not installed.
        """
        diarization = self._run_pyannote()
        merged = self._merge_transcript_with_diarization(diarization)

        output_path = self.output_dir / config.DIARIZATION_FILENAME
        self._save_json(merged, output_path)
        logger.info(
            "Diarization complete. %d unique speakers, %d segments → %s",
            len(merged["speakers"]),
            len(merged["segments"]),
            output_path,
        )
        return merged

    # ------------------------------------------------------------------ #
    # Private — pyannote diarization
    # ------------------------------------------------------------------ #

    def _run_pyannote(self) -> list[dict]:
        """
        Run pyannote speaker-diarization pipeline.

        Returns
        -------
        list of dict
            ``[{"speaker": "SPEAKER_00", "start": 0.0, "end": 3.5}, ...]``
        """
        try:
            from pyannote.audio import Pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pyannote.audio is not installed. "
                "Install it with: pip install pyannote.audio"
            ) from exc

        if not self.hf_token:
            raise EnvironmentError(
                f"No HuggingFace token found. Set the '{config.HF_TOKEN_ENV_VAR}' "
                "environment variable with your HF access token."
            )

        logger.info("Loading pyannote pipeline: %s", self.pipeline_id)
        pipeline = Pipeline.from_pretrained(
            self.pipeline_id,
            token=self.hf_token,   # pyannote.audio 4.x uses token= (not use_auth_token=)
        )

        # Optionally move to GPU
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                pipeline = pipeline.to(torch.device("cuda"))
                logger.info("pyannote running on CUDA GPU.")
        except ImportError:
            pass

        # Build kwargs for speaker count hints
        diarize_kwargs: dict = {}
        if self.min_speakers is not None:
            diarize_kwargs["min_speakers"] = self.min_speakers
        if self.max_speakers is not None:
            diarize_kwargs["max_speakers"] = self.max_speakers

        logger.info("Running diarization on: %s  (this may take a while)", self.audio_path)
        diarization_result = pipeline(str(self.audio_path), **diarize_kwargs)

        segments = []
        for turn, _, speaker in diarization_result.itertracks(yield_label=True):
            segments.append(
                {
                    "speaker": speaker,
                    "start": round(turn.start, 4),
                    "end": round(turn.end, 4),
                }
            )

        logger.info("Pyannote returned %d raw speaker segments.", len(segments))
        return segments

    # ------------------------------------------------------------------ #
    # Private — merge diarization with transcript
    # ------------------------------------------------------------------ #

    def _merge_transcript_with_diarization(
        self, diarization_segments: list[dict]
    ) -> dict:
        """
        Assign a ``speaker`` label to every word in the WhisperX transcript
        by matching the word's midpoint timestamp against the pyannote timeline.

        Strategy:
        - For each word, compute midpoint = (start + end) / 2.
        - Find the diarization segment whose [start, end] contains that midpoint.
        - If no segment matches, assign "UNKNOWN".
        - Group consecutive words with the same speaker into output segments.

        Returns
        -------
        dict
            ``{ "speakers": [...], "segments": [...] }``
        """
        all_words: list[dict] = []
        for seg in self.transcript.get("segments", []):
            for w in seg.get("words", []):
                all_words.append(
                    {
                        "word": w["word"],
                        "start": w["start"],
                        "end": w["end"],
                        "score": w.get("score", 1.0),
                    }
                )

        # Label each word with a speaker
        for word in all_words:
            midpoint = (word["start"] + word["end"]) / 2.0
            word["speaker"] = self._find_speaker(midpoint, diarization_segments)

        # Group words into speaker segments
        merged_segments = self._group_words_into_segments(all_words)

        unique_speakers = sorted(
            {seg["speaker"] for seg in merged_segments}
        )

        return {
            "language": self.transcript.get("language", ""),
            "speakers": unique_speakers,
            "segments": merged_segments,
        }

    @staticmethod
    def _find_speaker(
        midpoint: float, diarization_segments: list[dict]
    ) -> str:
        """Return the speaker label whose segment contains ``midpoint``."""
        for dseg in diarization_segments:
            if dseg["start"] <= midpoint <= dseg["end"]:
                return dseg["speaker"]
        return "UNKNOWN"

    @staticmethod
    def _group_words_into_segments(words: list[dict]) -> list[dict]:
        """
        Merge consecutive words belonging to the same speaker
        into cohesive transcript segments.
        """
        if not words:
            return []

        segments: list[dict] = []
        current_speaker = words[0]["speaker"]
        current_words: list[dict] = [words[0]]
        seg_id = 0

        for word in words[1:]:
            if word["speaker"] == current_speaker:
                current_words.append(word)
            else:
                segments.append(
                    Diarizer._flush_segment(seg_id, current_speaker, current_words)
                )
                seg_id += 1
                current_speaker = word["speaker"]
                current_words = [word]

        # Flush the last group
        segments.append(
            Diarizer._flush_segment(seg_id, current_speaker, current_words)
        )

        return segments

    @staticmethod
    def _flush_segment(
        seg_id: int, speaker: str, words: list[dict]
    ) -> dict:
        text = " ".join(w["word"].strip() for w in words if w["word"].strip())
        return {
            "id": seg_id,
            "speaker": speaker,
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "text": text,
            "words": words,
        }

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _validate_inputs(self) -> None:
        if not self.audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {self.audio_path}")
        if not self.transcript or "segments" not in self.transcript:
            raise ValueError("Transcript dict is empty or missing 'segments' key.")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)
