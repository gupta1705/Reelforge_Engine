"""
stage1/audio_extractor.py — Sublayer 1.1a: Audio Extraction via FFmpeg
=======================================================================
Strips the audio track from a video container and exports it as a
mono, 16 kHz WAV file optimised for downstream ASR processing.

Usage (standalone):
    extractor = AudioExtractor("/path/to/video.mp4")
    wav_path = extractor.run()
"""

import logging
import shutil
import subprocess
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class AudioExtractor:
    """
    Wraps FFmpeg to extract audio from a video file.

    Parameters
    ----------
    video_path : str | Path
        Absolute or relative path to the input video file.
    output_dir : str | Path, optional
        Directory where the output WAV will be saved.
        Defaults to ``config.STAGE1_OUTPUT_DIR``.
    sample_rate : int, optional
        Target sample rate in Hz. Defaults to ``config.AUDIO_SAMPLE_RATE``.
    channels : int, optional
        Number of output audio channels (1 = mono).
        Defaults to ``config.AUDIO_CHANNELS``.
    """

    def __init__(
        self,
        video_path: str | Path,
        output_dir: str | Path = None,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        channels: int = config.AUDIO_CHANNELS,
    ) -> None:
        self.video_path = Path(video_path).resolve()
        self.output_dir = Path(output_dir or config.STAGE1_OUTPUT_DIR).resolve()
        self.sample_rate = sample_rate
        self.channels = channels

        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> Path:
        """
        Execute the FFmpeg audio extraction pipeline.

        Returns
        -------
        Path
            Absolute path to the extracted WAV file.

        Raises
        ------
        RuntimeError
            If FFmpeg is not installed or the extraction command fails.
        FileNotFoundError
            If the input video file does not exist.
        """
        self._check_ffmpeg()

        output_wav = self.output_dir / config.AUDIO_WAV_FILENAME
        logger.info(
            "Extracting audio from '%s' → '%s'  [%d Hz, %d ch]",
            self.video_path,
            output_wav,
            self.sample_rate,
            self.channels,
        )

        cmd = self._build_ffmpeg_command(output_wav)
        self._run_command(cmd)

        if not output_wav.exists() or output_wav.stat().st_size == 0:
            raise RuntimeError(
                f"FFmpeg ran but output WAV is missing or empty: {output_wav}"
            )

        logger.info("Audio extraction complete. Output: %s", output_wav)
        return output_wav

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _validate_inputs(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(
                f"Input video not found: {self.video_path}"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _check_ffmpeg() -> None:
        """Ensure FFmpeg is available on PATH."""
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "FFmpeg is not installed or not found on PATH. "
                "Install it from https://ffmpeg.org/download.html and ensure "
                "it is accessible via the system PATH."
            )

    def _build_ffmpeg_command(self, output_wav: Path) -> list[str]:
        """
        Construct the FFmpeg command list.

        Flags used:
        - ``-y``           : Overwrite output without prompting.
        - ``-i``           : Input file.
        - ``-vn``          : Disable video stream in output (audio only).
        - ``-acodec pcm_s16le`` : Export as 16-bit linear PCM (standard WAV).
        - ``-ar``          : Set audio sample rate.
        - ``-ac``          : Set number of audio channels.
        """
        return [
            "ffmpeg",
            "-y",                           # overwrite output
            "-i", str(self.video_path),     # input video
            "-vn",                          # no video
            "-acodec", "pcm_s16le",         # 16-bit PCM
            "-ar", str(self.sample_rate),   # sample rate
            "-ac", str(self.channels),      # channels (1 = mono)
            str(output_wav),
        ]

    @staticmethod
    def _run_command(cmd: list[str]) -> None:
        """Run a subprocess command, capturing stderr for diagnostics."""
        logger.debug("Running command: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed (exit {result.returncode}):\n{result.stderr}"
            )
        logger.debug("FFmpeg stdout: %s", result.stdout)
        logger.debug("FFmpeg stderr: %s", result.stderr)
