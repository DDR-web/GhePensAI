"""
GhePensAI — Configurazione Globale (v0.8.02-beta)
================================================
Parametri centralizzati per tutti i moduli della pipeline 100% locale.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from ghepensai.hardware import HardwareBackendManager
from ghepensai.utils import ensure_ffmpeg_in_path

load_dotenv()
ensure_ffmpeg_in_path()

# Evita rallentamenti Xet su Linux quando si scaricano i modelli da HuggingFace Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

VERSION = "v0.8.02-beta"
APP_NAME = "GhePensAI Studio"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
MODELS_DIR = CACHE_DIR / "models"
PROJECTS_DIR = CACHE_DIR / "projects"
MIXER_DIR = CACHE_DIR / "mixer"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMP_DIR = PROJECT_ROOT / ".tmp"

for _d in (CACHE_DIR, MODELS_DIR, PROJECTS_DIR, MIXER_DIR, OUTPUT_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Hardware Auto-Detection Profile & Auto-Tier
# ---------------------------------------------------------------------------
HW_PROFILE = HardwareBackendManager.detect_profile()
DEFAULT_TIER = os.getenv("GHEPENSAI_TIER", "auto")

# ---------------------------------------------------------------------------
# FASE 1 — Audio Separation (2-Stem SOTA per Canzoniere, 6-Stem On-Demand)
# ---------------------------------------------------------------------------
ROFORMER_STUDIO_2STEM = os.getenv(
    "ROFORMER_STUDIO_2STEM",
    "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
)
MDX_PORTABLE_2STEM = os.getenv(
    "MDX_PORTABLE_2STEM",
    "Kim_Vocal_2.onnx",
)
ROFORMER_STUDIO_6STEM = os.getenv(
    "ROFORMER_STUDIO_6STEM",
    "BS-Roformer-SW.ckpt",
)
ROFORMER_DEREVERB = os.getenv(
    "ROFORMER_DEREVERB",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
)

# Fallback Demucs
DEMUCS_MODEL = os.getenv("DEMUCS_MODEL", "htdemucs")
DEMUCS_DEVICE = os.getenv(
    "DEMUCS_DEVICE",
    HardwareBackendManager.get_device_for_task("demucs", requires_complex_fft=True),
)
DEMUCS_DEVICE_FALLBACK = "cpu"
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "44100"))
DEMUCS_CPU_THREADS = int(
    os.getenv("DEMUCS_CPU_THREADS", str(HW_PROFILE.recommended_cpu_threads))
)
# DemucsAdapter è usato solo come fallback; RoFormer è gestito da SmartAudioSeparator.
USE_ROFORMER_VOCALS = os.getenv("USE_ROFORMER_VOCALS", "0").lower() in ("1", "true", "yes")
ROFORMER_MODEL = ROFORMER_STUDIO_2STEM

# ---------------------------------------------------------------------------
# FASE 2 — Beat Tracking (Beat This!) & Neural BTC Chord Detection
# ---------------------------------------------------------------------------
BTC_NEURAL_REPO = os.getenv("BTC_NEURAL_REPO", "puar-playground/btc-chord")
BTC_DEVICE = os.getenv(
    "BTC_DEVICE",
    HardwareBackendManager.get_device_for_task("btc"),
)
CHROMA_HOP_LENGTH = int(os.getenv("CHROMA_HOP_LENGTH", "512"))
CHROMA_N_FFT = int(os.getenv("CHROMA_N_FFT", "2048"))
CHORD_MIN_DURATION = float(os.getenv("CHORD_MIN_DURATION", "0.45"))
CHORD_SMOOTH_WINDOW = int(os.getenv("CHORD_SMOOTH_WINDOW", "9"))
SNAP_TOLERANCE_MS = int(os.getenv("SNAP_TOLERANCE_MS", "140"))
CHORD_VOCAB_MODE = os.getenv("CHORD_VOCAB_MODE", "full")
USE_BEAT_THIS = os.getenv("USE_BEAT_THIS", "1").lower() in ("1", "true", "yes")
BEAT_THIS_DEVICE = os.getenv(
    "BEAT_THIS_DEVICE",
    HardwareBackendManager.get_device_for_task("beat_this"),
)

# ---------------------------------------------------------------------------
# FASE 3 — Local Multilingual Singing ASR & Forced Alignment (100% Offline Default)
# ---------------------------------------------------------------------------
TRANSCRIBER_ENGINE = os.getenv(
    "GHEPENSAI_TRANSCRIBER",
    os.getenv("TRANSCRIBER_ENGINE", "whisper"),
)
LYRICS_LOOKUP_ENABLED = os.getenv("LYRICS_LOOKUP_ENABLED", "0").lower() in ("1", "true", "yes")
LRCLIB_BASE_URL = os.getenv("LRCLIB_BASE_URL", "https://lrclib.net/api")
LRCLIB_TIMEOUT = float(os.getenv("LRCLIB_TIMEOUT", "6.0"))

QWEN_ASR_STUDIO_MODEL = os.getenv("QWEN_ASR_STUDIO_MODEL", "Qwen/Qwen3-ASR-1.7B")
QWEN_ASR_PORTABLE_MODEL = os.getenv("QWEN_ASR_PORTABLE_MODEL", "Qwen/Qwen3-ASR-0.6B")
QWEN_ASR_MODEL = os.getenv("QWEN_ASR_MODEL", QWEN_ASR_STUDIO_MODEL)
QWEN_ALIGNER_MODEL = os.getenv("QWEN_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B")
QWEN_ASR_DEVICE = os.getenv(
    "QWEN_ASR_DEVICE",
    HardwareBackendManager.get_device_for_task("qwen_asr"),
)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv(
    "WHISPER_DEVICE",
    HardwareBackendManager.get_device_for_task("whisper"),
)
if WHISPER_DEVICE == "mlx" and WHISPER_MODEL != "large-v3-turbo":
    WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = os.getenv(
    "WHISPER_COMPUTE_TYPE",
    "float16" if WHISPER_DEVICE in ("cuda", "mlx") else "int8",
)
WHISPER_CPU_THREADS = int(
    os.getenv("WHISPER_CPU_THREADS", str(HW_PROFILE.recommended_cpu_threads))
)
# None = Auto-detection reale su qualsiasi lingua (non forzare mai 'it' di default)
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "") or None
WHISPER_INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "") or None

# ---------------------------------------------------------------------------
# FASE 4 — Allineamento Chord-Text
# ---------------------------------------------------------------------------
LINE_GAP_THRESHOLD = float(os.getenv("LINE_GAP_THRESHOLD", "0.8"))
LINE_MAX_GAP_SECONDS = float(os.getenv("LINE_MAX_GAP_SECONDS", "2.5"))
MIN_INSTRUMENTAL_GAP = float(os.getenv("MIN_INSTRUMENTAL_GAP", "5.0"))
LINE_MAX_CHARS = int(os.getenv("LINE_MAX_CHARS", "60"))
CHORD_OVERLAP_RATIO = float(os.getenv("CHORD_OVERLAP_RATIO", "0.10"))
CHORD_LEAD_IN_WINDOW = float(os.getenv("CHORD_LEAD_IN_WINDOW", "1.25"))

# ---------------------------------------------------------------------------
# Studio Web Server Defaults
# ---------------------------------------------------------------------------
STUDIO_HOST = os.getenv("GHEPENSAI_HOST", "127.0.0.1")
STUDIO_PORT = int(os.getenv("GHEPENSAI_PORT", "8420"))
