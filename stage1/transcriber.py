"""
stage1/transcriber.py — Sublayer 1.1b: Automatic Speech Recognition (ASR)
===========================================================================
Transcribes the extracted WAV file using WhisperX for Hindi audio, producing:

  1. ``transcript.json``       — Full word-level timestamped transcript (Devanagari).
  2. ``transcript_chunks.json``— Transcript split into overlapping word windows
                                 (≤ config.TRANSCRIPT_CHUNK_WORDS each).
                                 This compact format is the token-efficient feed
                                 for Stage 3 LLM calls, keeping each API request
                                 within a manageable context length.

Hindi-specific handling
-----------------------
- ``language="hi"`` is passed directly to the Whisper model, skipping costly
  auto-detection and ensuring the Hindi vocabulary is prioritised.
- WhisperX ``load_align_model`` is called with ``language_code="hi"``, which
  selects the ``facebook/wav2vec2-large-xlsr-53-hindi`` (or MMS equivalent)
  forced-alignment model — essential for accurate Devanagari word timestamps.
- Falls back to ``faster-whisper`` with ``language="hi"`` if WhisperX is absent.

Output schemas
--------------
transcript.json:
    {
        "language": "hi",
        "language_probability": 0.99,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 4.2,
                "text": "नमस्ते, शो में आपका स्वागत है।",
                "words": [
                    {"word": "नमस्ते,", "start": 0.10, "end": 0.55, "score": 0.96},
                    ...
                ]
            }
        ]
    }

transcript_chunks.json:
    {
        "language": "hi",
        "chunk_size_words": 200,
        "overlap_words": 30,
        "total_chunks": 42,
        "chunks": [
            {
                "chunk_id": 0,
                "start_s": 0.0,
                "end_s": 68.4,
                "word_count": 200,
                "text": "नमस्ते, शो में आपका स्वागत है। ..."
            },
            ...
        ]
    }

Usage (standalone):
    t = Transcriber("/path/to/audio.wav")
    result = t.run()   # returns transcript dict; also saves chunks JSON
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class Transcriber:
    """
    Wraps WhisperX (or faster-whisper fallback) for Hindi ASR.

    Parameters
    ----------
    audio_path : str | Path
        Path to the input WAV file.
    output_dir : str | Path, optional
        Directory to save output JSON files.
    model_size : str, optional
        Whisper model size. Defaults to ``config.WHISPER_MODEL_SIZE``.
    language : str | None, optional
        Language code. Defaults to ``config.WHISPER_LANGUAGE`` (``"hi"``).
    device : str, optional
        Compute device — ``"cuda"`` or ``"cpu"``.
    compute_type : str, optional
        Quantization — ``"float16"`` (GPU) or ``"int8"`` (CPU).
    batch_size : int, optional
        Inference batch size. Defaults to ``config.WHISPER_BATCH_SIZE``.
    chunk_words : int, optional
        Max words per transcript chunk. Defaults to ``config.TRANSCRIPT_CHUNK_WORDS``.
    chunk_overlap : int, optional
        Overlap words between chunks. Defaults to ``config.TRANSCRIPT_CHUNK_OVERLAP_WORDS``.
    """

    def __init__(
        self,
        audio_path: str | Path,
        output_dir: str | Path = None,
        model_size: str = None,
        language: str | None = None,
        device: str = None,
        compute_type: str = None,
        batch_size: int = None,
        chunk_words: int = None,
        chunk_overlap: int = None,
    ) -> None:
        self.audio_path = Path(audio_path).resolve()
        self.output_dir = Path(output_dir or config.STAGE1_OUTPUT_DIR).resolve()
        self.model_size = model_size or config.WHISPER_MODEL_SIZE
        self.language = language or config.WHISPER_LANGUAGE or "hi"
        # Resolve device/compute_type at call time so runtime patches to config work
        self.device = device or config.WHISPER_DEVICE
        self.compute_type = compute_type or config.WHISPER_COMPUTE_TYPE
        self.batch_size = batch_size if batch_size is not None else config.WHISPER_BATCH_SIZE
        self.chunk_words = chunk_words if chunk_words is not None else config.TRANSCRIPT_CHUNK_WORDS
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else config.TRANSCRIPT_CHUNK_OVERLAP_WORDS

        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Run ASR transcription, save word-level transcript and chunk file.

        Returns
        -------
        dict
            Full transcript data with ``language``, ``language_probability``,
            and ``segments`` (each containing word-level timestamps).

        Raises
        ------
        FileNotFoundError
            If the audio WAV file does not exist.
        ImportError
            If neither whisperx nor faster-whisper is installed.
        """
        try:
            result = self._run_whisperx()
        except ImportError:
            logger.warning(
                "whisperx not found. Falling back to faster-whisper "
                "(word alignment may be less precise for Hindi)."
            )
            result = self._run_faster_whisper()

        # Save full word-level transcript
        transcript_path = self.output_dir / config.TRANSCRIPT_FILENAME
        self._save_json(result, transcript_path)
        logger.info(
            "Transcript saved → %s  (%d segments, language=%s)",
            transcript_path,
            len(result.get("segments", [])),
            result.get("language", "?"),
        )

        # Build and save token-efficient chunks
        chunks_data = self._build_chunks(result)
        chunks_path = self.output_dir / config.TRANSCRIPT_CHUNKS_FILENAME
        self._save_json(chunks_data, chunks_path)
        logger.info(
            "Transcript chunks saved → %s  (%d chunks, ≤%d words each)",
            chunks_path,
            chunks_data["total_chunks"],
            self.chunk_words,
        )

        return result

    # ------------------------------------------------------------------ #
    # Private — WhisperX backend (primary, Hindi-optimised)
    # ------------------------------------------------------------------ #

    def _run_whisperx(self) -> dict:
        """
        Transcribe using WhisperX with Hindi forced alignment.

        Hindi alignment model:
            WhisperX selects ``facebook/wav2vec2-large-xlsr-53-hindi``
            (or the MMS equivalent from HuggingFace) when
            ``language_code="hi"`` is passed to ``load_align_model``.
            This gives word timestamps accurate to ±20–40 ms for Hindi.
        """
        import whisperx  # type: ignore

        logger.info(
            "Loading WhisperX model '%s' on %s [%s] for language='%s'",
            self.model_size,
            self.device,
            self.compute_type,
            self.language,
        )
        model = whisperx.load_model(
            self.model_size,
            self.device,
            compute_type=self.compute_type,
            language=self.language,   # Pass Hindi upfront for faster init
        )

        logger.info("Loading audio: %s", self.audio_path)
        audio = whisperx.load_audio(str(self.audio_path))

        logger.info("Running Hindi ASR transcription …")
        raw_result = model.transcribe(
            audio,
            batch_size=self.batch_size,
            language=self.language,
        )

        detected_language = raw_result.get("language", self.language)
        lang_prob = raw_result.get("language_probability", 1.0)
        logger.info(
            "Detected language: %s (prob=%.3f)", detected_language, lang_prob
        )

        # ── Hindi forced alignment ────────────────────────────────────────
        # Explicitly pass language_code="hi" so WhisperX downloads the
        # correct wav2vec2 Hindi alignment model, not the English one.
        logger.info(
            "Loading Hindi forced-alignment model (wav2vec2-xlsr-53-hindi) …"
        )
        align_model, metadata = whisperx.load_align_model(
            language_code="hi",    # Always "hi" regardless of detection
            device=self.device,
        )

        logger.info("Running forced alignment for Hindi word timestamps …")
        aligned = whisperx.align(
            raw_result["segments"],
            align_model,
            metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

        return {
            "language": detected_language,
            "language_probability": round(float(lang_prob), 4),
            "segments": self._normalise_whisperx_segments(aligned["segments"]),
        }

    @staticmethod
    def _normalise_whisperx_segments(segments: list) -> list:
        """Convert WhisperX segment objects to clean serialisable dicts.

        Word-level fields (start, end, score) can be None when the
        alignment model fails to locate a word (common in Hindi for
        English loan-words and proper nouns). We coerce None → 0.0 /
        segment midpoint so downstream code never sees null values.
        """
        normalised = []
        for idx, seg in enumerate(segments):
            seg_start = float(seg.get("start") or 0.0)
            seg_end   = float(seg.get("end")   or seg_start)
            words = []
            for w in seg.get("words", []):
                w_start = w.get("start")
                w_end   = w.get("end")
                w_score = w.get("score")
                words.append(
                    {
                        "word":  w.get("word", ""),
                        "start": round(float(w_start) if w_start is not None else seg_start, 4),
                        "end":   round(float(w_end)   if w_end   is not None else seg_end,   4),
                        "score": round(float(w_score) if w_score is not None else 0.0,       4),
                    }
                )
            normalised.append(
                {
                    "id":    idx,
                    "start": round(seg_start, 4),
                    "end":   round(seg_end,   4),
                    "text":  seg.get("text", "").strip(),
                    "words": words,
                }
            )
        return normalised

    # ------------------------------------------------------------------ #
    # Private — faster-whisper fallback
    # ------------------------------------------------------------------ #

    def _run_faster_whisper(self) -> dict:
        """
        Fallback: faster-whisper with word_timestamps=True for Hindi.
        Segment-level accuracy is good; forced alignment is unavailable here.
        """
        from faster_whisper import WhisperModel  # type: ignore

        logger.info(
            "Loading faster-whisper '%s' on %s [%s] for language='%s'",
            self.model_size,
            self.device,
            self.compute_type,
            self.language,
        )
        model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

        logger.info("Running faster-whisper Hindi transcription …")
        segments_gen, info = model.transcribe(
            str(self.audio_path),
            language=self.language,
            word_timestamps=True,
            beam_size=5,
            vad_filter=True,           # Reduce silence segments in Hindi
            vad_parameters={"min_silence_duration_ms": 300},
        )

        segments = []
        for idx, seg in enumerate(segments_gen):
            words = []
            if seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": w.word,
                            "start": round(w.start, 4),
                            "end": round(w.end, 4),
                            "score": round(w.probability, 4),
                        }
                    )
            segments.append(
                {
                    "id": idx,
                    "start": round(seg.start, 4),
                    "end": round(seg.end, 4),
                    "text": seg.text.strip(),
                    "words": words,
                }
            )

        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "segments": segments,
        }

    # ------------------------------------------------------------------ #
    # Private — Token-reduction: chunk builder
    # ------------------------------------------------------------------ #

    def _build_chunks(self, transcript: dict) -> dict:
        """
        Split the transcript into overlapping word-window chunks for LLM calls.

        Each chunk contains at most ``self.chunk_words`` words and overlaps
        the next chunk by ``self.chunk_overlap`` words to preserve context
        across boundaries (critical for Hindi where sentences may be long).

        The chunk ``text`` field is a plain Devanagari string — ready to be
        inserted directly into an LLM prompt without further preprocessing.

        Returns
        -------
        dict
            Chunk manifest with metadata and ``chunks`` list.
        """
        # Flatten all words from all segments into a single ordered list
        all_words: list[dict] = []
        for seg in transcript.get("segments", []):
            for w in seg.get("words", []):
                if w.get("word", "").strip():
                    all_words.append(w)

        if not all_words:
            logger.warning("No words found in transcript — chunk file will be empty.")
            return {
                "language": transcript.get("language", "hi"),
                "chunk_size_words": self.chunk_words,
                "overlap_words": self.chunk_overlap,
                "total_chunks": 0,
                "chunks": [],
            }

        step = max(1, self.chunk_words - self.chunk_overlap)
        chunks = []
        chunk_id = 0
        i = 0

        while i < len(all_words):
            window = all_words[i : i + self.chunk_words]
            text = " ".join(w["word"] for w in window).strip()
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "start_s": window[0]["start"],
                    "end_s": window[-1]["end"],
                    "word_count": len(window),
                    "text": text,
                }
            )
            chunk_id += 1
            i += step

        logger.debug(
            "Built %d chunks from %d words (chunk=%d, overlap=%d, step=%d)",
            len(chunks),
            len(all_words),
            self.chunk_words,
            self.chunk_overlap,
            step,
        )

        return {
            "language": transcript.get("language", "hi"),
            "chunk_size_words": self.chunk_words,
            "overlap_words": self.chunk_overlap,
            "total_chunks": len(chunks),
            "chunks": chunks,
        }

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _validate_inputs(self) -> None:
        if not self.audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {self.audio_path}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            # ensure_ascii=False → Devanagari stored as Unicode, not escaped
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)
