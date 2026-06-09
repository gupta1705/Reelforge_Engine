"""
stage1/scene_segmenter.py — Sublayer 1.3: Visual Scene Segmentation via OpenCV
===============================================================================
Parses the visual track of the input video to detect scene boundaries —
both abrupt hard cuts and gradual crossfade transitions.

Scene boundary data is used downstream (Stage 2) to ensure that extracted
viral clips do not span jarring visual jumps.

Detection strategy
------------------
1. **Hard cuts** (abrupt scene change):
   Compare the HSV colour histogram of consecutive frames.
   If the Bhattacharyya distance between histograms exceeds
   ``SCENE_HARD_CUT_THRESHOLD``, a hard cut is flagged.

2. **Crossfades / soft transitions** (gradual change):
   Analyse the luma (brightness) channel over a rolling window.
   If the luma gradient rises above ``SCENE_CROSSFADE_THRESHOLD``
   for ``SCENE_CROSSFADE_WINDOW`` consecutive frames, a crossfade is flagged.

Output schema (scene_boundaries.json):
    {
        "video_path": "/path/to/video.mp4",
        "fps": 29.97,
        "total_frames": 53946,
        "duration_s": 1800.0,
        "total_scenes": 47,
        "boundaries": [
            {"id": 0,  "frame": 0,   "timestamp_s": 0.0,   "type": "start"},
            {"id": 1,  "frame": 240, "timestamp_s": 8.01,  "type": "hard_cut"},
            {"id": 2,  "frame": 480, "timestamp_s": 16.02, "type": "crossfade"},
            ...
        ]
    }

Usage (standalone):
    segmenter = SceneSegmenter("/path/to/video.mp4")
    result = segmenter.run()
"""

import json
import logging
from pathlib import Path

import config

logger = logging.getLogger(__name__)


class SceneSegmenter:
    """
    Detects scene boundaries in a video using OpenCV histogram analysis.

    Parameters
    ----------
    video_path : str | Path
        Path to the input video file.
    output_dir : str | Path, optional
        Directory to write ``scene_boundaries.json``.
    hard_cut_threshold : float, optional
        Bhattacharyya distance threshold for hard cut detection [0–1].
        Lower = more sensitive. Defaults to ``config.SCENE_HARD_CUT_THRESHOLD``.
    hist_bins : int, optional
        Number of histogram bins per HSV channel.
        Defaults to ``config.SCENE_HIST_BINS``.
    crossfade_window : int, optional
        Number of consecutive frames to scan for gradual transitions.
        Defaults to ``config.SCENE_CROSSFADE_WINDOW``.
    crossfade_threshold : float, optional
        Luma gradient threshold for crossfade detection [0–1].
        Defaults to ``config.SCENE_CROSSFADE_THRESHOLD``.
    analysis_width : int, optional
        Frame resize width (px) for faster analysis.
        Defaults to ``config.SCENE_ANALYSIS_WIDTH``.
    """

    def __init__(
        self,
        video_path: str | Path,
        output_dir: str | Path = None,
        hard_cut_threshold: float = config.SCENE_HARD_CUT_THRESHOLD,
        hist_bins: int = config.SCENE_HIST_BINS,
        crossfade_window: int = config.SCENE_CROSSFADE_WINDOW,
        crossfade_threshold: float = config.SCENE_CROSSFADE_THRESHOLD,
        analysis_width: int = config.SCENE_ANALYSIS_WIDTH,
    ) -> None:
        self.video_path = Path(video_path).resolve()
        self.output_dir = Path(output_dir or config.STAGE1_OUTPUT_DIR).resolve()
        self.hard_cut_threshold = hard_cut_threshold
        self.hist_bins = hist_bins
        self.crossfade_window = crossfade_window
        self.crossfade_threshold = crossfade_threshold
        self.analysis_width = analysis_width

        self._validate_inputs()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        Analyse the video and detect all scene boundaries.

        Returns
        -------
        dict
            Scene boundary data with metadata and per-boundary list.

        Raises
        ------
        ImportError
            If ``opencv-python`` is not installed.
        RuntimeError
            If the video cannot be opened by OpenCV.
        FileNotFoundError
            If the video file does not exist.
        """
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "opencv-python and numpy are required for SceneSegmenter. "
                "Install with: pip install opencv-python numpy"
            ) from exc

        cap = self._open_video(cv2)
        fps, total_frames, duration_s = self._get_video_metadata(cap)

        logger.info(
            "Analysing video for scene boundaries — %.2f s, %.1f fps, %d frames",
            duration_s, fps, total_frames,
        )

        boundaries = self._detect_boundaries(cap, fps, cv2, np)
        cap.release()

        # Always insert the video start as boundary id=0
        boundaries.insert(0, {"id": 0, "frame": 0, "timestamp_s": 0.0, "type": "start"})
        # Re-number ids
        for idx, b in enumerate(boundaries):
            b["id"] = idx

        result = {
            "video_path": str(self.video_path),
            "fps": round(fps, 4),
            "total_frames": int(total_frames),
            "duration_s": round(duration_s, 4),
            "total_scenes": len(boundaries),
            "boundaries": boundaries,
        }

        output_path = self.output_dir / config.SCENE_BOUNDARIES_FILENAME
        self._save_json(result, output_path)
        logger.info(
            "Scene segmentation complete — %d boundaries detected → %s",
            len(boundaries),
            output_path,
        )
        return result

    # ------------------------------------------------------------------ #
    # Private — video analysis
    # ------------------------------------------------------------------ #

    def _open_video(self, cv2) -> object:
        """Open the video capture and return the cv2.VideoCapture object."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(
                f"OpenCV could not open the video file: {self.video_path}"
            )
        return cap

    @staticmethod
    def _get_video_metadata(cap) -> tuple[float, int, float]:
        """Extract FPS, total frames, and duration from the capture object."""
        fps = cap.get(cv2_prop_fps(cap))
        total_frames = int(cap.get(cv2_prop_frame_count(cap)))
        duration_s = total_frames / fps if fps > 0 else 0.0
        return fps, total_frames, duration_s

    def _detect_boundaries(self, cap, fps: float, cv2, np) -> list[dict]:
        """
        Iterate through all frames and detect hard cuts / crossfades.

        Returns
        -------
        list of dict
            List of detected scene boundaries (excluding the start boundary).
        """
        boundaries: list[dict] = []
        prev_hist = None
        luma_window: list[float] = []
        frame_idx = 0
        in_crossfade = False

        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            logger.warning("Could not read any frames from the video.")
            return boundaries

        prev_frame = self._resize_frame(prev_frame, cv2)
        prev_hist = self._compute_hist(prev_frame, cv2, np)
        frame_idx = 0

        total_frames_est = int(cap.get(0x07))  # CAP_PROP_FRAME_COUNT = 7
        log_interval = max(1, total_frames_est // 20)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % log_interval == 0:
                progress = 100 * frame_idx / max(total_frames_est, 1)
                logger.info("Scene analysis progress: %.0f%% (frame %d)", progress, frame_idx)

            frame_small = self._resize_frame(frame, cv2)
            curr_hist = self._compute_hist(frame_small, cv2, np)

            # ── Hard cut detection ────────────────────────────────────────
            hist_diff = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA)
            if hist_diff > self.hard_cut_threshold:
                timestamp_s = frame_idx / fps if fps > 0 else 0.0
                boundaries.append(
                    {
                        "id": len(boundaries),
                        "frame": frame_idx,
                        "timestamp_s": round(timestamp_s, 4),
                        "type": "hard_cut",
                        "histogram_distance": round(float(hist_diff), 4),
                    }
                )
                logger.debug(
                    "Hard cut @ frame %d (t=%.2f s, dist=%.4f)",
                    frame_idx, timestamp_s, hist_diff,
                )
                in_crossfade = False
                luma_window.clear()
            else:
                # ── Crossfade / gradual transition detection ──────────────
                luma = self._mean_luma(frame_small, cv2, np)
                luma_window.append(luma)

                if len(luma_window) > self.crossfade_window:
                    luma_window.pop(0)

                if len(luma_window) == self.crossfade_window:
                    luma_gradient = self._luma_gradient(luma_window, np)
                    if luma_gradient > self.crossfade_threshold and not in_crossfade:
                        timestamp_s = frame_idx / fps if fps > 0 else 0.0
                        boundaries.append(
                            {
                                "id": len(boundaries),
                                "frame": frame_idx,
                                "timestamp_s": round(timestamp_s, 4),
                                "type": "crossfade",
                                "luma_gradient": round(float(luma_gradient), 4),
                            }
                        )
                        logger.debug(
                            "Crossfade @ frame %d (t=%.2f s, grad=%.4f)",
                            frame_idx, timestamp_s, luma_gradient,
                        )
                        in_crossfade = True
                    elif luma_gradient < self.crossfade_threshold * 0.5:
                        in_crossfade = False

            prev_hist = curr_hist

        logger.info("Analysed %d frames, found %d boundaries.", frame_idx, len(boundaries))
        return boundaries

    # ------------------------------------------------------------------ #
    # Private — frame-level helpers
    # ------------------------------------------------------------------ #

    def _resize_frame(self, frame, cv2):
        """Scale frame to ``analysis_width`` for faster histogram computation."""
        h, w = frame.shape[:2]
        if w <= self.analysis_width:
            return frame
        scale = self.analysis_width / w
        new_h = int(h * scale)
        return cv2.resize(frame, (self.analysis_width, new_h), interpolation=cv2.INTER_AREA)

    def _compute_hist(self, frame, cv2, np):
        """
        Compute a normalised HSV histogram for the frame.

        Returns a flattened 1D histogram over H, S, V channels
        suitable for Bhattacharyya distance comparison.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Ranges: H [0,180], S [0,256], V [0,256]
        h_hist = cv2.calcHist([hsv], [0], None, [self.hist_bins], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [self.hist_bins], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [self.hist_bins], [0, 256])

        combined = np.concatenate([h_hist, s_hist, v_hist])
        cv2.normalize(combined, combined)
        return combined

    @staticmethod
    def _mean_luma(frame, cv2, np) -> float:
        """Compute the mean luma (V channel) of an HSV frame."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 2])) / 255.0

    @staticmethod
    def _luma_gradient(window: list[float], np) -> float:
        """
        Compute the normalised slope of luma values over the window.

        A high gradient indicates a smooth ramp in brightness, characteristic
        of a crossfade transition.
        """
        arr = np.array(window)
        # Simple linear regression slope via least squares
        x = np.arange(len(arr), dtype=float)
        if x.std() == 0:
            return 0.0
        slope = float(np.polyfit(x, arr, 1)[0])
        return abs(slope)

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _validate_inputs(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _save_json(data: dict, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved JSON: %s", path)


# ──────────────────────────────────────────────────────────────────────────── #
# Helper: OpenCV property constants (avoids importing cv2 at module level)
# ──────────────────────────────────────────────────────────────────────────── #

def cv2_prop_fps(cap) -> int:
    """Return the cv2.CAP_PROP_FPS constant value (5)."""
    return 5  # cv2.CAP_PROP_FPS


def cv2_prop_frame_count(cap) -> int:
    """Return the cv2.CAP_PROP_FRAME_COUNT constant value (7)."""
    return 7  # cv2.CAP_PROP_FRAME_COUNT
