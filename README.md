# Reelforge Engine 🎬🚀

<!-- header:recruiter -->
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![WhisperX](https://img.shields.io/badge/ASR-WhisperX-412991)
![pyannote](https://img.shields.io/badge/diarization-pyannote-2563EB)
![FFmpeg](https://img.shields.io/badge/FFmpeg-007808?logo=ffmpeg&logoColor=white)

Reelforge Engine is an autonomous, multimodal video intelligence pipeline designed to extract viral short-form clips (Reels/Shorts) from long-form Hindi video content. 

It analyzes audio, visual, and semantic signals to identify the most engaging moments in a video, handling the entire process from raw MP4 to fully reframed, subtitled 9:16 clips.

---

## 🌟 Key Features

*   **Hindi-Optimized ASR:** Uses WhisperX with `facebook/wav2vec2-large-xlsr-53-hindi` for highly accurate Devanagari forced word alignment.
*   **Multimodal Saliency Scoring:** Evaluates engagement based on:
    *   Loudness spikes (acoustic RMS)
    *   Speech pace (calibrated for Hindi conversational rates)
    *   Visual activity (scene changes & crossfades)
    *   Conversational dynamics (speaker diarization via pyannote)
    *   Emotional arousal (pitch variance)
*   **Token-Efficient LLM Pipeline:** Uses overlapping chunk windows and per-second acoustic summaries to keep LLM context sizes small and costs low.
*   **Automated Rendering:** Converts horizontal video to 9:16 portrait mode with burned-in Devanagari subtitles (Stage 4 - Work in Progress).

---

## 🏗️ Architecture

The pipeline is divided into 4 main stages:

### Stage 1: Foundation Layer (Data Extraction)
Runs sublayers in parallel to extract raw signals:
*   **1.1a Audio Extraction:** FFmpeg (16kHz mono WAV)
*   **1.1b Transcription:** WhisperX Hindi ASR + word-level timestamps
*   **1.1c Diarization:** pyannote.audio (speaker timelines)
*   **1.2 Acoustic Profiling:** Librosa (pitch, RMS, silence detection)
*   **1.3 Scene Segmentation:** OpenCV (HSV histogram hard cut/crossfade detection)

### Stage 2: Saliency Scoring & Pre-Filtering
*   **2.1 Synchronizer:** Merges all Stage 1 data onto a unified 1-second time grid.
*   **2.2 Pre-Filter:** 
    *   *Pass 1:* Hard discards (silence >70%, 0 words, inaudible).
    *   *Pass 2:* Engagement scoring (0-100) based on weighted features.
    *   *Pass 3:* 60-second sliding window with overlap merging to output top candidate clips.

### Stage 3: Semantic Evaluation (WIP)
*   LLM-based evaluation of the Stage 2 candidates.
*   Analyzes Devanagari transcript chunks for hook strength, narrative arc, and viral potential.

### Stage 4: Rendering (WIP)
*   FFmpeg-based clip extraction.
*   9:16 automated reframing.
*   Devanagari subtitle burn-in.

---

## 🛠️ Installation & Setup

### Prerequisites
*   Python 3.11+
*   FFmpeg installed and in your system PATH
*   NVIDIA GPU recommended (CUDA 12.x compatible)

### Environment Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/Reelforge_Engine.git
    cd Reelforge_Engine
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/Scripts/activate  # Windows
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If you encounter PyTorch conflicts with `whisperx`, install whisperx without dependencies first: `pip install whisperx --no-deps`.*

4.  **HuggingFace Token (for Diarization):**
    Set your HF token to access `pyannote/speaker-diarization-3.1`.
    ```bash
    set HF_TOKEN=your_token_here
    ```

---

## 🚀 Usage

Run the pipeline using `main.py`.

**Full Pipeline (Stages 1 & 2):**
```bash
python main.py --video path/to/your/video.mp4 --stage all
```

**Run Stage 2 Only (requires Stage 1 outputs):**
```bash
python main.py --video path/to/your/video.mp4 --stage 2
```

**Options:**
*   `--skip-diarize`: Skip speaker diarization (useful if you don't have an HF_TOKEN).
*   `--workers N`: Set thread-pool workers for parallel Stage 1 execution (default: 1).
*   `--verbose`: Enable DEBUG-level logging.

Example:
```bash
python main.py --video sample.mp4 --stage all --skip-diarize --workers 3 --verbose
```

---

## 📁 Project Structure

```
Reelforge_Engine/
├── main.py                 # CLI Orchestrator
├── config.py               # Central configuration & thresholds
├── requirements.txt        # Python dependencies
├── stage1/                 # Data Extraction
│   ├── audio_extractor.py
│   ├── transcriber.py
│   ├── diarizer.py
│   ├── acoustic_profiler.py
│   └── scene_segmenter.py
├── stage2/                 # Scoring & Filtering
│   ├── synchronizer.py
│   └── pre_filter.py
├── outputs/                # Generated data
│   ├── stage1/             # Transcripts, acoustic profiles, etc.
│   └── stage2/             # Metadata vectors and candidate clips
└── logs/                   # System logs
```

---

## 🔧 Hindi-Specific Calibrations

Reelforge Engine is specifically tuned for Hindi content:
*   **Speech Rate:** Baseline normalized to ~4.0 words/sec (Hindi is faster than English).
*   **Pitch Range:** Analyzes 60 Hz to 500 Hz to capture both deep male voices and high-pitched female/Bollywood audio peaks.
*   **Silence Thresholds:** Relaxed (up to 70% per window) and tuned to -55 dB to account for natural pauses in Hindi sentence structures.

---

## 📝 License

[Add License Here]

---

<sub>Built for The Viral Fever (TVF). Code shared with permission; all rights reserved by TVF.</sub>
