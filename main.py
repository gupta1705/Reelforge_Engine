"""
main.py — Reelforge Engine Pipeline Orchestrator
=================================================
CLI entry point for the Reelforge multimodal video intelligence pipeline.
Supports Hindi-language long-form video as the primary input.

Usage:
    python main.py --video /path/to/video.mp4
    python main.py --video /path/to/video.mp4 --stage 1
    python main.py --video /path/to/video.mp4 --stage 2
    python main.py --video /path/to/video.mp4 --stage all
    python main.py --video /path/to/video.mp4 --skip-diarize
    python main.py --video /path/to/video.mp4 --workers 3 --verbose

Flags:
    --video          Path to the input video file (required).
    --stage          Which stage(s) to run: 1 | 2 | all (default: all).
    --skip-diarize   Skip speaker diarization (useful if HF_TOKEN is absent).
    --workers        Thread-pool workers for parallel Stage 1 sublayers (default: 1).
    --verbose        Enable DEBUG-level logging.

Output directories:
    outputs/stage1/   — audio.wav, transcript.json, transcript_chunks.json,
                        diarization.json, acoustic_profile_compact.json,
                        acoustic_profile_raw.npz, scene_boundaries.json
    outputs/stage2/   — metadata_vector.json, candidate_clips.json
    logs/             — stage1.log, stage2.log
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from stage1 import (
    AcousticProfiler,
    AudioExtractor,
    Diarizer,
    SceneSegmenter,
    Transcriber,
)
from stage2 import PreFilter, Synchronizer


# ──────────────────────────────────────────────────────────────────────────── #
# Logging setup
# ──────────────────────────────────────────────────────────────────────────── #

def setup_logging(verbose: bool = False) -> None:
    """Configure root logger to stream to console and append to log files.

    Forces UTF-8 encoding on the console StreamHandler so that Devanagari
    text and Unicode box-drawing characters (═, ✓, →, …) do not raise
    UnicodeEncodeError on Windows cp1252 terminals.
    """
    level = logging.DEBUG if verbose else getattr(logging, config.LOG_LEVEL, logging.INFO)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%H:%M:%S"

    # ── Console handler — force UTF-8 so Devanagari / box chars work on Windows
    import io
    console_stream = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    ) if hasattr(sys.stdout, "buffer") else sys.stdout
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(level)

    handlers: list[logging.Handler] = [console_handler]
    for log_file in [config.STAGE1_LOG_FILE, config.STAGE2_LOG_FILE]:
        try:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(level)
            handlers.append(fh)
        except Exception as exc:
            print(f"[WARN] Could not create log file {log_file}: {exc}")

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)


logger = logging.getLogger("reelforge.main")


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reelforge",
        description=(
            "Reelforge Engine — Hindi multimodal video intelligence pipeline.\n"
            "Automatically extracts viral short-form clips from Hindi long-form content."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video",
        required=True,
        metavar="PATH",
        help="Path to the input video file (MP4, MKV, AVI, MOV, …)",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=["1", "2", "all"],
        help="Pipeline stage(s) to run (default: all)",
    )
    parser.add_argument(
        "--skip-diarize",
        action="store_true",
        default=False,
        help="Skip speaker diarization. Use when pyannote/HF_TOKEN is unavailable.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="Thread-pool workers for parallel Stage 1 sublayers (default: 1 = serial).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging.",
    )
    return parser


# ──────────────────────────────────────────────────────────────────────────── #
# Stage 1
# ──────────────────────────────────────────────────────────────────────────── #

def run_stage1(video_path: Path, skip_diarize: bool, workers: int) -> dict:
    """
    Execute all Stage 1 sublayers.

    Execution order:
        1.  AudioExtractor   — must run first (produces WAV for 1.1b, 1.1c, 1.2)
        2a. Transcriber      — depends on WAV  ┐
        2b. AcousticProfiler — depends on WAV  ├ can run in parallel
        2c. SceneSegmenter   — depends on video┘
        3.  Diarizer         — depends on WAV + Transcript (must run after 2a)

    Returns
    -------
    dict
        Mapping of sublayer name → output file path (str).
    """
    outputs: dict = {}
    t0_stage = time.perf_counter()

    # ── 1.1a — Audio Extraction ────────────────────────────────────────
    logger.info("═══ Sublayer 1.1a: Audio Extraction (FFmpeg) ═══")
    t0 = time.perf_counter()
    wav_path = AudioExtractor(video_path).run()
    outputs["audio_wav"] = str(wav_path)
    logger.info("✓ Done in %.2f s → %s", time.perf_counter() - t0, wav_path)

    # ── 1.1b / 1.2 / 1.3 — parallel if workers > 1 ───────────────────
    logger.info(
        "═══ Sublayers 1.1b (ASR/Hindi), 1.2 (Acoustic), 1.3 (Scene) "
        "[%s] ═══",
        "parallel" if workers > 1 else "serial",
    )
    t0 = time.perf_counter()
    transcript: dict = {}
    acoustic_compact: dict = {}
    scene_boundaries: dict = {}

    if workers > 1:
        def task_transcribe():
            return "transcript", Transcriber(wav_path).run()

        def task_acoustic():
            return "acoustic", AcousticProfiler(wav_path).run()

        def task_scene():
            return "scenes", SceneSegmenter(video_path).run()

        with ThreadPoolExecutor(max_workers=min(workers, 3)) as pool:
            futures = {
                pool.submit(task_transcribe): "transcript",
                pool.submit(task_acoustic): "acoustic",
                pool.submit(task_scene): "scenes",
            }
            for fut in as_completed(futures):
                key, result = fut.result()
                if key == "transcript":
                    transcript = result
                elif key == "acoustic":
                    acoustic_compact = result
                elif key == "scenes":
                    scene_boundaries = result
    else:
        logger.info("→ 1.1b: Hindi ASR …")
        transcript = Transcriber(wav_path).run()
        logger.info("→ 1.2: Acoustic Profiling …")
        acoustic_compact = AcousticProfiler(wav_path).run()
        logger.info("→ 1.3: Visual Scene Segmentation …")
        scene_boundaries = SceneSegmenter(video_path).run()

    outputs["transcript"] = str(config.STAGE1_OUTPUT_DIR / config.TRANSCRIPT_FILENAME)
    outputs["transcript_chunks"] = str(config.STAGE1_OUTPUT_DIR / config.TRANSCRIPT_CHUNKS_FILENAME)
    outputs["acoustic_compact"] = str(config.STAGE1_OUTPUT_DIR / config.ACOUSTIC_COMPACT_FILENAME)
    outputs["acoustic_raw_npz"] = str(config.STAGE1_OUTPUT_DIR / config.ACOUSTIC_RAW_NPZ_FILENAME)
    outputs["scene_boundaries"] = str(config.STAGE1_OUTPUT_DIR / config.SCENE_BOUNDARIES_FILENAME)
    logger.info("✓ Sublayers 1.1b / 1.2 / 1.3 done in %.2f s", time.perf_counter() - t0)

    # ── 1.1c — Speaker Diarization ─────────────────────────────────────
    if skip_diarize:
        logger.info("⚠ Sublayer 1.1c (Diarization) skipped (--skip-diarize).")
        outputs["diarization"] = None
    else:
        logger.info("═══ Sublayer 1.1c: Speaker Diarization (pyannote) ═══")
        t0 = time.perf_counter()
        try:
            diarz = Diarizer(wav_path, transcript).run()
            outputs["diarization"] = str(config.STAGE1_OUTPUT_DIR / config.DIARIZATION_FILENAME)
            logger.info(
                "✓ Diarization done in %.2f s — %d speakers",
                time.perf_counter() - t0,
                len(diarz.get("speakers", [])),
            )
        except EnvironmentError as exc:
            logger.warning(
                "Diarization skipped — HF_TOKEN not set.\n"
                "  Set env var '%s' and re-run.\n  Error: %s",
                config.HF_TOKEN_ENV_VAR, exc,
            )
            outputs["diarization"] = None
        except ImportError as exc:
            logger.warning("Diarization skipped — %s", exc)
            outputs["diarization"] = None

    logger.info("═══ Stage 1 complete in %.2f s ═══", time.perf_counter() - t0_stage)
    return outputs


# ──────────────────────────────────────────────────────────────────────────── #
# Stage 2
# ──────────────────────────────────────────────────────────────────────────── #

def run_stage2(video_path: Path, stage1_outputs: dict | None = None) -> dict:
    """
    Execute Stage 2: Saliency Scoring and Heuristic Filtering.

    Reads Stage 1 output files from disk (does not require stage1_outputs dict).
    Runs Synchronizer (2.1) then PreFilter (2.2).

    Parameters
    ----------
    video_path : Path
        Original video path (stored in metadata_vector.json for traceability).
    stage1_outputs : dict | None
        Optional Stage 1 outputs dict. If None, file paths are inferred from config.

    Returns
    -------
    dict
        Stage 2 output paths.
    """
    t0_stage = time.perf_counter()
    outputs: dict = {}

    # Resolve Stage 1 file paths
    acoustic_path = config.STAGE1_OUTPUT_DIR / config.ACOUSTIC_COMPACT_FILENAME
    transcript_path = config.STAGE1_OUTPUT_DIR / config.TRANSCRIPT_FILENAME
    scene_path = config.STAGE1_OUTPUT_DIR / config.SCENE_BOUNDARIES_FILENAME
    diarization_path = config.STAGE1_OUTPUT_DIR / config.DIARIZATION_FILENAME

    # Validate required files
    for p in [acoustic_path, transcript_path, scene_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Stage 1 output missing: {p}\n"
                "Run --stage 1 first before running --stage 2."
            )

    # Optional: diarization
    diar_path = diarization_path if diarization_path.exists() else None
    if diar_path is None:
        logger.info("Diarization file not found — speaker features will be absent from vector.")

    # ── Sublayer 2.1 — Synchronizer ────────────────────────────────────
    logger.info("═══ Sublayer 2.1: Multimodal Synchronization ═══")
    t0 = time.perf_counter()
    sync = Synchronizer(
        acoustic_path=acoustic_path,
        transcript_path=transcript_path,
        diarization_path=diar_path,
        scene_path=scene_path,
        source_video=str(video_path),
    )
    vector_data = sync.run()
    outputs["metadata_vector"] = str(config.STAGE2_OUTPUT_DIR / config.METADATA_VECTOR_FILENAME)
    logger.info(
        "✓ Synchronizer done in %.2f s — %d buckets (%.0f s of video)",
        time.perf_counter() - t0,
        vector_data.get("total_buckets", 0),
        vector_data.get("total_seconds", 0),
    )

    # ── Sublayer 2.2 — PreFilter ───────────────────────────────────────
    logger.info("═══ Sublayer 2.2: Pre-Filtering & Engagement Scoring ═══")
    t0 = time.perf_counter()
    vector_path = config.STAGE2_OUTPUT_DIR / config.METADATA_VECTOR_FILENAME
    pf = PreFilter(vector_path=vector_path)
    clips_data = pf.run()
    outputs["candidate_clips"] = str(config.STAGE2_OUTPUT_DIR / config.CANDIDATE_CLIPS_FILENAME)
    logger.info(
        "✓ PreFilter done in %.2f s — %d candidates found "
        "(%d discarded, %d scored)",
        time.perf_counter() - t0,
        clips_data.get("total_candidates", 0),
        clips_data.get("seconds_discarded", 0),
        clips_data.get("seconds_scored", 0),
    )

    logger.info("═══ Stage 2 complete in %.2f s ═══", time.perf_counter() - t0_stage)
    return outputs


# ──────────────────────────────────────────────────────────────────────────── #
# Entry point
# ──────────────────────────────────────────────────────────────────────────── #

def _print_summary(stage_outputs: dict) -> None:
    print("\n" + "=" * 65)
    print("  REELFORGE ENGINE - PIPELINE SUMMARY")
    print("=" * 65)
    for stage_name, stage_data in stage_outputs.items():
        print(f"\n  {stage_name.upper()}:")
        for key, path in stage_data.items():
            if path:
                status = "OK"
                label = str(path)
            else:
                status = "SKIP"
                label = "skipped"
            print(f"    [{status}]  {key:<25} {label}")

    print(f"\n  Stage 1 outputs -> {config.STAGE1_OUTPUT_DIR}")
    print(f"  Stage 2 outputs -> {config.STAGE2_OUTPUT_DIR}")
    print("=" * 65 + "\n")


def _check_cuda_compatibility() -> None:
    """
    Test whether the installed PyTorch can actually execute CUDA kernels on
    the current GPU (i.e. the kernel image for this sm_XXX is built-in).

    Strategy: run a tiny GPU op instead of comparing compute capability against
    a hardcoded PyTorch version map.  This correctly handles every future GPU.

    RTX 5060 Ti (sm_120 Blackwell) + PyTorch 2.11.0+cu128 → passes.
    RTX 5060 Ti (sm_120 Blackwell) + PyTorch 2.5.1+cu121  → fails → CPU.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return  # No GPU visible

        device_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)

        # Actually execute a small tensor op to verify kernel support
        try:
            _t = torch.tensor([1.0, 2.0], device="cuda")
            _result = (_t * 2).sum().item()   # Forces kernel launch
            del _t
            torch.cuda.empty_cache()
            logger.info(
                "GPU '%s' (sm_%d%d) CUDA verified (PyTorch %s) — using GPU.",
                device_name, major, minor, torch.__version__,
            )
            # GPU works — leave config.WHISPER_DEVICE as 'cuda'
        except RuntimeError as cuda_err:
            logger.warning(
                "GPU '%s' (sm_%d%d) CUDA kernel test failed — falling back to CPU/int8.\n"
                "  Tip: upgrade PyTorch to a version with sm_%d%d support.\n"
                "  Error: %s",
                device_name, major, minor, major, minor, cuda_err,
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            config.WHISPER_DEVICE = "cpu"
            config.WHISPER_COMPUTE_TYPE = "int8"

    except Exception as exc:
        logger.warning("CUDA compatibility check failed (%s). Falling back to CPU.", exc)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        config.WHISPER_DEVICE = "cpu"
        config.WHISPER_COMPUTE_TYPE = "int8"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(verbose=args.verbose)

    # Auto-detect GPU compatibility before loading any models
    _check_cuda_compatibility()

    logger.info("Reelforge Engine starting (Hindi mode) ...")
    logger.info("Input video : %s", args.video)
    logger.info("Language    : %s", config.WHISPER_LANGUAGE)
    logger.info("Device      : %s (%s)", config.WHISPER_DEVICE, config.WHISPER_COMPUTE_TYPE)
    logger.info("Stage(s)    : %s", args.stage)
    logger.info("Workers     : %d", args.workers)

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        logger.error("Video file not found: %s", video_path)
        sys.exit(1)

    stage_outputs: dict = {}
    stage1_results: dict | None = None

    if args.stage in ("1", "all"):
        stage1_results = run_stage1(
            video_path=video_path,
            skip_diarize=args.skip_diarize,
            workers=args.workers,
        )
        stage_outputs["stage1"] = stage1_results

    if args.stage in ("2", "all"):
        try:
            stage2_results = run_stage2(
                video_path=video_path,
                stage1_outputs=stage1_results,
            )
            stage_outputs["stage2"] = stage2_results
        except FileNotFoundError as exc:
            logger.error("Stage 2 aborted: %s", exc)
            sys.exit(1)

    _print_summary(stage_outputs)


if __name__ == "__main__":
    main()
