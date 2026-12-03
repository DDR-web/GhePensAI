"""
GhePensAI — Configurazione Globale (v2.0)
==========================================
Parametri centralizzati per tutti i moduli della pipeline.
Modificabili via variabili d'ambiente (con fallback ai default intelligenti
basati sull'auto-rilevamento hardware ROCm / CUDA / MPS / DirectML / CPU).
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

from ghepensai.hardware import HardwareBackendManager

load_dotenv()

VERSION = "v2.0.0"
APP_NAME = "GhePensAI"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMP_DIR = PROJECT_ROOT / ".tmp"

for _d in (CACHE_DIR, OUTPUT_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Hardware Auto-Detection Profile
# ---------------------------------------------------------------------------
HW_PROFILE = HardwareBackendManager.detect_profile()

# ---------------------------------------------------------------------------
# FASE 1 — Audio Separation (Demucs 6-stem + Mel-Band RoFormer Vocal Stem)
# ---------------------------------------------------------------------------
# htdemucs_6s separa: drums, bass, other, vocals, guitar, piano.
# Su ROCm (RX 7800 XT) e CUDA il complesso FFT è supportato nativamente su GPU.
# Su DirectML (Windows) viene effettuato il fallback automatico a CPU per HTDemucs.
DEMUCS_MODEL = os.getenv("DEMUCS_MODEL", "htdemucs_6s")
DEMUCS_DEVICE = os.getenv(
    "DEMUCS_DEVICE",
    HardwareBackendManager.get_device_for_task("demucs", requires_complex_fft=True),
)
DEMUCS_DEVICE_FALLBACK = "cpu"
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "44100"))
DEMUCS_CPU_THREADS = int(
    os.getenv("DEMUCS_CPU_THREADS", str(HW_PROFILE.recommended_cpu_threads))
)
USE_ROFORMER_VOCALS = os.getenv("USE_ROFORMER_VOCALS", "0").lower() in ("1", "true", "yes")
ROFORMER_MODEL = os.getenv(
    "ROFORMER_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
)

# ---------------------------------------------------------------------------
# FASE 2 — Chord Detection (BTC / Extended Templates + Key-Aware Viterbi + Beat This!)
# ---------------------------------------------------------------------------
CHROMA_HOP_LENGTH = int(os.getenv("CHROMA_HOP_LENGTH", "512"))
CHROMA_N_FFT = int(os.getenv("CHROMA_N_FFT", "2048"))
CHORD_MIN_DURATION = float(os.getenv("CHORD_MIN_DURATION", "0.45"))   # secondi
CHORD_SMOOTH_WINDOW = int(os.getenv("CHORD_SMOOTH_WINDOW", "9"))      # frame mediana
# Modalità vocabolario accordi: "full" (maj7, m7, 7, sus4, sus2, add9, slash...)
# oppure "simplified" (solo triadi maggiori/minori e 7 essenziali)
CHORD_VOCAB_MODE = os.getenv("CHORD_VOCAB_MODE", "full")
USE_BEAT_THIS = os.getenv("USE_BEAT_THIS", "1").lower() in ("1", "true", "yes")
BEAT_THIS_DEVICE = os.getenv(
    "BEAT_THIS_DEVICE",
    HardwareBackendManager.get_device_for_task("beat_this"),
)

# ---------------------------------------------------------------------------
# FASE 3 — Speech-To-Text & Forced Alignment (LRCLIB + Qwen3-ASR + Faster-Whisper)
# ---------------------------------------------------------------------------
# Engine: "hybrid" (LRCLIB -> ForcedAligner / Whisper / Qwen3-ASR), "qwen3", "whisper"
TRANSCRIBER_ENGINE = os.getenv("TRANSCRIBER_ENGINE", "hybrid")
LYRICS_LOOKUP_ENABLED = os.getenv("LYRICS_LOOKUP_ENABLED", "1").lower() in ("1", "true", "yes")
LRCLIB_BASE_URL = os.getenv("LRCLIB_BASE_URL", "https://lrclib.net/api")
LRCLIB_TIMEOUT = float(os.getenv("LRCLIB_TIMEOUT", "6.0"))

QWEN_ASR_MODEL = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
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
WHISPER_COMPUTE_TYPE = os.getenv(
    "WHISPER_COMPUTE_TYPE",
    HardwareBackendManager.get_whisper_compute_type(),
)
WHISPER_CPU_THREADS = int(
    os.getenv("WHISPER_CPU_THREADS", str(HW_PROFILE.recommended_cpu_threads))
)
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "it")
# Prompt iniziale per ottimizzare il riconoscimento italiano/dialettale
WHISPER_INITIAL_PROMPT = os.getenv(
    "WHISPER_INITIAL_PROMPT",
    (
        "Trascrivi esattamente il testo cantato in italiano. "
        "Il cantante potrebbe usare espressioni dialettali lombarde o milanesi. "
        "Mantieni le parole dialettali com'è, senza tradurle. "
        "Ignora rumori di fondo, colpi di batteria e chitarre."
    ),
)

# ---------------------------------------------------------------------------
# FASE 4 — LLM Refinement (LM Studio / OpenAI-compatible local server)
# ---------------------------------------------------------------------------
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL    = os.getenv("LM_STUDIO_MODEL",    "unsloth/Qwen3.6-35B-A3B-GGUF")
LM_STUDIO_API_KEY  = os.getenv("LM_STUDIO_API_KEY",  "lm-studio")
LM_STUDIO_TIMEOUT  = int(os.getenv("LM_STUDIO_TIMEOUT", "120"))   # secondi

# Alias backward-compatible (il vecchio nome è ancora usato in alcuni test)
OLLAMA_BASE_URL = LM_STUDIO_BASE_URL
OLLAMA_MODEL    = LM_STUDIO_MODEL
OLLAMA_TIMEOUT  = LM_STUDIO_TIMEOUT

# ---------------------------------------------------------------------------
# Allineamento Chord-Text
# ---------------------------------------------------------------------------
LINE_GAP_THRESHOLD = float(os.getenv("LINE_GAP_THRESHOLD", "0.8"))     # secondi
LINE_MAX_GAP_SECONDS = float(os.getenv("LINE_MAX_GAP_SECONDS", "2.5"))  # hard-break su silenzio lungo
MIN_INSTRUMENTAL_GAP = float(os.getenv("MIN_INSTRUMENTAL_GAP", "5.0"))  # min gap (s) per linea strumentale staccata
LINE_MAX_CHARS = int(os.getenv("LINE_MAX_CHARS", "60"))
CHORD_OVERLAP_RATIO = float(os.getenv("CHORD_OVERLAP_RATIO", "0.10"))  # min overlap 10%
# Finestra di anticipo (lead-in) in secondi prima della prima parola della riga
# per ancorare l'accordo in battere sul primo carattere della riga (colonna 0)
CHORD_LEAD_IN_WINDOW = float(os.getenv("CHORD_LEAD_IN_WINDOW", "1.25"))

