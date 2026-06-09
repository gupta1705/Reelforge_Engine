"""
config.py — Reelforge Engine Central Configuration
All tunable constants, model identifiers, thresholds, and path settings live here.

Language target: Hindi (hi)
Token-reduction: acoustic output uses per-second compact buckets + binary NPZ;
                 transcript uses overlapping word-window chunks for LLM calls.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.resolve()
OUTPUTS_DIR = ROOT_DIR / "outputs"
STAGE1_OUTPUT_DIR = OUTPUTS_DIR / "stage1"
STAGE2_OUTPUT_DIR = OUTPUTS_DIR / "stage2"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

# Ensure directories exist at import time
for _d in [STAGE1_OUTPUT_DIR, STAGE2_OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Stage 1 — Output File Names
# ──────────────────────────────────────────────
AUDIO_WAV_FILENAME = "audio.wav"
TRANSCRIPT_FILENAME = "transcript.json"
TRANSCRIPT_CHUNKS_FILENAME = "transcript_chunks.json"   # Token-reduced LLM feed
DIARIZATION_FILENAME = "diarization.json"
ACOUSTIC_COMPACT_FILENAME = "acoustic_profile_compact.json"  # Per-second (LLM feed)
ACOUSTIC_RAW_NPZ_FILENAME = "acoustic_profile_raw.npz"       # Full per-frame binary
SCENE_BOUNDARIES_FILENAME = "scene_boundaries.json"

# ──────────────────────────────────────────────
# Sublayer 1.1 — Audio Extraction & ASR
# ──────────────────────────────────────────────

# FFmpeg — audio export settings (mono 16 kHz WAV, optimal for WhisperX)
AUDIO_SAMPLE_RATE = 16_000   # Hz
AUDIO_CHANNELS = 1           # Mono

# ── WhisperX / Whisper — HINDI configuration ──────────────────────────────
# Model options: "tiny", "base", "small", "medium", "large-v2", "large-v3"
# large-v2 has the best Hindi accuracy; large-v3 may improve Devanagari further
WHISPER_MODEL_SIZE = "large-v2"

# Explicitly set to Hindi to skip auto-detect overhead and ensure
# the correct forced-alignment model (MMS / wav2vec2-hi) is loaded.
WHISPER_LANGUAGE = "hi"

# Reduced from 16 → 8 because Hindi forced alignment is more compute-intensive
WHISPER_BATCH_SIZE = 8

WHISPER_COMPUTE_TYPE = "float16"   # "float16" (GPU) or "int8" (CPU)
WHISPER_DEVICE = "cuda"            # "cuda" or "cpu"

# ──────────────────────────────────────────────
# Sublayer 1.1 — Speaker Diarization (pyannote)
# ──────────────────────────────────────────────

# Set your HuggingFace token as an environment variable: HF_TOKEN
HF_TOKEN_ENV_VAR = "HF_TOKEN"
HF_TOKEN = os.environ.get(HF_TOKEN_ENV_VAR, None)

# pyannote pipeline ID (language-agnostic; works natively with Hindi)
PYANNOTE_PIPELINE = "pyannote/speaker-diarization-3.1"

# Minimum / maximum number of speakers (None = auto-detect)
MIN_SPEAKERS = None
MAX_SPEAKERS = None

# ──────────────────────────────────────────────
# Sublayer 1.2 — Acoustic Profiling (Librosa)
# ──────────────────────────────────────────────

# Frame length for short-time analysis (samples)
ACOUSTIC_HOP_LENGTH = 512           # ~32 ms at 16 kHz
ACOUSTIC_FRAME_LENGTH = 2048        # ~128 ms at 16 kHz

# RMS / dB settings
RMS_MIN_DB = -80.0                  # Floor dB value for silence

# ── Pitch range tuned for Hindi speech ────────────────────────────────────
# Hindi male voices: ~80–200 Hz; female voices (podcast/Bollywood): up to 500 Hz
# Widened from (65–400) → (60–500) to avoid clipping Hindi female vocal peaks
PITCH_FMIN = 60.0
PITCH_FMAX = 500.0

# ── Silence threshold tuned for Hindi ─────────────────────────────────────
# Hindi has faster consonant clusters and shorter natural pauses.
# Lowered from 35 → 28 dB to avoid over-segmenting valid speech.
SILENCE_TOP_DB = 28

# ── Token-reduction: acoustic aggregation ─────────────────────────────────
# The per-frame output is stored as binary NPZ (not JSON) to avoid massive files.
# A separate compact JSON aggregates features into per-second buckets.
# For a 60-min video: 112,000 frames → 3,600 bucket entries (97% reduction).
ACOUSTIC_BUCKET_SIZE_S = 1.0        # seconds per compact bucket

# ──────────────────────────────────────────────
# Token-reduction: Transcript Chunking
# ──────────────────────────────────────────────
# Transcript is split into overlapping word windows for LLM calls in Stage 3.
# Each chunk ≤ TRANSCRIPT_CHUNK_WORDS words; chunks overlap by
# TRANSCRIPT_CHUNK_OVERLAP_WORDS words to preserve cross-boundary context.
TRANSCRIPT_CHUNK_WORDS = 200
TRANSCRIPT_CHUNK_OVERLAP_WORDS = 30

# ──────────────────────────────────────────────
# Sublayer 1.3 — Visual Scene Segmentation (OpenCV)
# ──────────────────────────────────────────────

# HSV histogram comparison threshold for hard cut detection
SCENE_HARD_CUT_THRESHOLD = 0.45     # 0–1; higher = less sensitive

# Number of histogram bins per HSV channel
SCENE_HIST_BINS = 64

# Rolling window (in frames) for crossfade / gradual transition detection
SCENE_CROSSFADE_WINDOW = 15         # frames

# Luma (brightness) gradient threshold for crossfade detection
SCENE_CROSSFADE_THRESHOLD = 0.12    # fraction of max luma range

# Resize frames before analysis for speed (width in pixels)
SCENE_ANALYSIS_WIDTH = 480

# ──────────────────────────────────────────────
# Stage 2 — Saliency Scoring & Heuristic Filtering
# ──────────────────────────────────────────────

# Output file names
METADATA_VECTOR_FILENAME = "metadata_vector.json"
CANDIDATE_CLIPS_FILENAME = "candidate_clips.json"

# ── Sublayer 2.2 — Hard-discard heuristic thresholds ─────────────────────
FILTER_MAX_SILENCE_RATIO = 0.70     # discard if >70% of window is silence
                                     # (was 0.60; raised since Hindi has natural
                                     #  short pauses between words/sentences)
FILTER_MIN_WORDS_PER_WINDOW = 1     # discard if 0 words spoken
                                     # (was 2; lowered since Hindi avg = 1.58 w/s)
FILTER_MIN_RMS_DB = -55.0           # discard if too quiet (inaudible)

# ── Sublayer 2.2 — Engagement score weights (must sum to 1.0) ─────────────
SCORE_WEIGHT_LOUDNESS = 0.30        # peak RMS dB spike
SCORE_WEIGHT_SPEECH_RATE = 0.25     # words per second (talking pace)
SCORE_WEIGHT_SCENE_CHANGE = 0.15    # visual activity bonus
SCORE_WEIGHT_SPEAKER_CHANGE = 0.15  # conversation dynamic (multi-speaker)
SCORE_WEIGHT_PITCH_VARIANCE = 0.15  # emotional pitch variation

# ── Sublayer 2.2 — Clip windowing ─────────────────────────────────────────
CLIP_WINDOW_SIZE_S = 60             # default clip duration in seconds
CLIP_MIN_SIZE_S = 30                # minimum allowed clip duration
CLIP_MAX_SIZE_S = 90                # maximum allowed clip duration
CLIP_OVERLAP_MERGE_THRESHOLD = 0.5  # merge clips if they overlap by >50%
CLIP_SCORE_THRESHOLD = 25.0         # minimum speech-only mean score to qualify
                                     # (was 40.0; lowered since speech-only mean
                                     #  score = ~31 not 60+; threshold must sit
                                     #  below mean to yield candidates)
CLIP_TOP_N = 20                     # return at most N candidate clips

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL = "INFO"   # "DEBUG", "INFO", "WARNING", "ERROR"
STAGE1_LOG_FILE = LOGS_DIR / "stage1.log"
STAGE2_LOG_FILE = LOGS_DIR / "stage2.log"
