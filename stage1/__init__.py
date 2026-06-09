"""
stage1/__init__.py — Reelforge Engine Stage 1 Package
Pre-Processing and Modality Extraction

Outputs (saved to outputs/stage1/):
  audio.wav                      — extracted mono 16 kHz WAV
  transcript.json                — word-level timestamped transcript (Hindi)
  transcript_chunks.json         — overlapping word-window chunks for LLM calls
  diarization.json               — speaker-labelled transcript
  acoustic_profile_compact.json  — per-second aggregated buckets (LLM feed)
  acoustic_profile_raw.npz       — full per-frame binary arrays
  scene_boundaries.json          — visual scene cut timestamps
"""

from .audio_extractor import AudioExtractor
from .transcriber import Transcriber
from .diarizer import Diarizer
from .acoustic_profiler import AcousticProfiler
from .scene_segmenter import SceneSegmenter

__all__ = [
    "AudioExtractor",
    "Transcriber",
    "Diarizer",
    "AcousticProfiler",
    "SceneSegmenter",
]
