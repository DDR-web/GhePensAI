"""
GhePensAI — Fase 1: Audio I/O
===============================
Responsabilità:
  - Caricare file audio nei formati supportati (MP3, WAV, M4A, FLAC, OGG).
  - Convertire qualsiasi formato in WAV 44100 Hz mono/stereo PCM-16 via pydub/FFmpeg.
  - Normalizzare il volume (peak normalisation a -1 dBFS) prima di passare a Demucs.
  - Fornire metadati (durata, sample rate, n° canali) incapsulati nel dataclass AudioInfo.
  - Gestire errori di file corrotti o formati non supportati con eccezioni custom.

Design:
  - Nessun accoppiamento con Demucs o qualsiasi altra fase.
  - Tutte le operazioni di I/O sono eseguite tramite pydub (frontend) + soundfile (backend
    per WAV ad alta precisione) per massima compatibilità su Windows 11.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from ghepensai import config
from ghepensai.utils import ensure_ffmpeg_in_path

warnings.filterwarnings("ignore", message=".*Couldn't find ff.*", category=RuntimeWarning)

from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

_resolved_ffmpeg = ensure_ffmpeg_in_path()
if _resolved_ffmpeg:
    AudioSegment.converter = _resolved_ffmpeg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Eccezioni Custom
# ---------------------------------------------------------------------------


class AudioLoadError(Exception):
    """Sollevata quando il file audio non può essere caricato o decodificato."""


class UnsupportedFormatError(AudioLoadError):
    """Sollevata quando il formato audio non è tra quelli supportati."""


class AudioTooShortError(AudioLoadError):
    """Sollevata quando il file audio è troppo corto per essere elaborato (<2s)."""


# ---------------------------------------------------------------------------
# Dataclass di output
# ---------------------------------------------------------------------------


@dataclass
class AudioInfo:
    """
    Metadati e dati grezzi del file audio caricato.

    Attributes:
        wav_path:        Percorso assoluto al file WAV convertito (nella cache).
        original_path:   Percorso al file sorgente originale.
        sample_rate:     Frequenza di campionamento in Hz (post-resampling).
        channels:        Numero di canali (1=mono, 2=stereo).
        duration_seconds: Durata totale del brano in secondi.
        peak_db:         Picco di ampiezza originale in dBFS (pre-normalizzazione).
        was_converted:   True se il formato originale non era WAV.
        was_normalized:  True se è stata applicata la peak normalisation.
    """

    wav_path: Path
    original_path: Path
    sample_rate: int
    channels: int
    duration_seconds: float
    peak_db: float = 0.0
    was_converted: bool = False
    was_normalized: bool = False
    format_detected: str = "wav"
    _audio_array: Optional[np.ndarray] = field(default=None, repr=False)

    def load_array(self) -> tuple[np.ndarray, int]:
        """
        Carica i dati audio come array NumPy (float32, shape [samples, channels]).
        Usa soundfile per la massima precisione in lettura WAV.

        Returns:
            (audio_array, sample_rate) — array float32 normalizzato in [-1.0, +1.0]
        """
        if self._audio_array is not None:
            return self._audio_array, self.sample_rate

        logger.debug("Caricamento array NumPy da %s", self.wav_path)
        data, sr = sf.read(str(self.wav_path), dtype="float32", always_2d=True)
        self._audio_array = data
        return data, sr


# ---------------------------------------------------------------------------
# Costanti interne
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".m4a", ".mp4", ".flac", ".ogg", ".aac", ".wma", ".aiff"}
)
TARGET_SAMPLE_RATE: int = config.AUDIO_SAMPLE_RATE  # default: 44100 Hz
TARGET_SAMPLE_WIDTH: int = 2                         # 16 bit
MIN_DURATION_SECONDS: float = 2.0
PEAK_NORMALISE_TARGET_DBFS: float = -1.0


# ---------------------------------------------------------------------------
# Funzione principale
# ---------------------------------------------------------------------------


def load_audio(
    source_path: str | Path,
    *,
    normalize: bool = True,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    cache_dir: Path = config.CACHE_DIR,
    force_mono: bool = False,
) -> AudioInfo:
    """
    Carica un file audio, lo converte in WAV PCM-16 e lo normalizza.

    Il file WAV prodotto viene salvato in ``cache_dir`` con un nome derivato
    dal file sorgente. Se il file WAV è già presente nella cache (conversione
    precedente), viene riutilizzato senza rielaborazione.

    Args:
        source_path:        Percorso al file audio sorgente (MP3, WAV, M4A, ...).
        normalize:          Se True, applica peak normalisation a -1 dBFS.
        target_sample_rate: Frequenza di campionamento desiderata. Default 44100.
        cache_dir:          Directory dove salvare il WAV convertito.
        force_mono:         Se True, converte a mono (sum dei canali).

    Returns:
        AudioInfo con percorso al WAV processato e tutti i metadati.

    Raises:
        FileNotFoundError:      Se il file sorgente non esiste.
        UnsupportedFormatError: Se l'estensione non è supportata.
        AudioLoadError:         Se pydub/FFmpeg non riesce a decodificare il file.
        AudioTooShortError:     Se il brano dura meno di MIN_DURATION_SECONDS.
    """
    source_path = Path(source_path).resolve()

    # ── Validazione esistenza ──────────────────────────────────────────────
    if not source_path.exists():
        raise FileNotFoundError(f"File audio non trovato: {source_path}")

    # ── Validazione formato ────────────────────────────────────────────────
    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise UnsupportedFormatError(
            f"Formato '{ext}' non supportato. Formati accettati: {SUPPORTED_FORMATS}"
        )

    logger.info("Caricamento audio: %s", source_path.name)

    # ── Cache hit: WAV già convertito ──────────────────────────────────────
    cache_dir = Path(cache_dir)
    wav_name = _cache_wav_name(source_path, target_sample_rate, normalize, force_mono)
    cached_wav = cache_dir / wav_name

    if cached_wav.exists():
        logger.info("Cache hit: riutilizzo WAV esistente %s", cached_wav.name)
        return _build_audio_info_from_wav(
            wav_path=cached_wav,
            original_path=source_path,
            was_converted=(ext != ".wav"),
            was_normalized=normalize,
        )

    # ── Caricamento con pydub ──────────────────────────────────────────────
    segment = _load_with_pydub(source_path, ext)

    # ── Validazione durata minima ──────────────────────────────────────────
    duration_s = len(segment) / 1000.0  # pydub usa millisecondi
    if duration_s < MIN_DURATION_SECONDS:
        raise AudioTooShortError(
            f"Il brano dura solo {duration_s:.1f}s (minimo: {MIN_DURATION_SECONDS}s)."
        )

    # ── Registra il picco originale ────────────────────────────────────────
    peak_db = float(segment.max_dBFS)
    logger.debug("Peak originale: %.2f dBFS", peak_db)

    # ── Resampling ─────────────────────────────────────────────────────────
    if segment.frame_rate != target_sample_rate:
        logger.debug(
            "Resampling: %d Hz → %d Hz", segment.frame_rate, target_sample_rate
        )
        segment = segment.set_frame_rate(target_sample_rate)

    # ── Sample width a 16 bit ─────────────────────────────────────────────
    if segment.sample_width != TARGET_SAMPLE_WIDTH:
        segment = segment.set_sample_width(TARGET_SAMPLE_WIDTH)

    # ── Mono opzionale ────────────────────────────────────────────────────
    was_forced_mono = False
    if force_mono and segment.channels > 1:
        logger.debug("Conversione a mono")
        segment = segment.set_channels(1)
        was_forced_mono = True

    # ── Peak normalisation ────────────────────────────────────────────────
    was_normalized = False
    if normalize and segment.max_dBFS < PEAK_NORMALISE_TARGET_DBFS:
        gain = PEAK_NORMALISE_TARGET_DBFS - segment.max_dBFS
        logger.debug("Peak normalisation: +%.2f dBFS", gain)
        segment = segment.apply_gain(gain)
        was_normalized = True
    elif normalize and segment.max_dBFS > PEAK_NORMALISE_TARGET_DBFS:
        # Attenua se il segnale clippa
        gain = PEAK_NORMALISE_TARGET_DBFS - segment.max_dBFS
        logger.debug("Attenuazione clipping: %.2f dBFS", gain)
        segment = segment.apply_gain(gain)
        was_normalized = True

    # ── Esportazione WAV in cache ──────────────────────────────────────────
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Esportazione WAV → %s", cached_wav)
    segment.export(str(cached_wav), format="wav")

    return AudioInfo(
        wav_path=cached_wav,
        original_path=source_path,
        sample_rate=target_sample_rate,
        channels=segment.channels,
        duration_seconds=len(segment) / 1000.0,
        peak_db=peak_db,
        was_converted=(ext != ".wav"),
        was_normalized=was_normalized,
        format_detected=ext.lstrip("."),
    )


# ---------------------------------------------------------------------------
# Helpers privati
# ---------------------------------------------------------------------------


def _load_with_pydub(source_path: Path, ext: str) -> AudioSegment:
    """
    Carica il file con pydub. Se FFmpeg non è installato nel PATH di sistema,
    esegue un fallback automatico su soundfile (libsndfile nativo per FLAC, MP3, OGG, WAV).

    Raises:
        AudioLoadError: se la decodifica fallisce.
    """
    try:
        fmt = _pydub_format(ext)
        logger.debug("Apertura file con pydub (formato: %s)", fmt)
        return AudioSegment.from_file(str(source_path), format=fmt)
    except (CouldntDecodeError, FileNotFoundError) as pydub_exc:
        try:
            logger.info(
                "FFmpeg non disponibile per pydub (%s) — caricamento nativo via soundfile: %s",
                type(pydub_exc).__name__,
                source_path.name,
            )
            pcm_data, sr = sf.read(str(source_path), dtype="int16", always_2d=True)
            channels = int(pcm_data.shape[1])
            raw_bytes = np.ascontiguousarray(pcm_data).tobytes()
            return AudioSegment(
                data=raw_bytes,
                sample_width=2,
                frame_rate=int(sr),
                channels=channels,
            )
        except Exception as sf_exc:
            raise AudioLoadError(
                f"Impossibile decodificare '{source_path.name}' né con pydub/FFmpeg ({pydub_exc}) "
                f"né con soundfile ({sf_exc})."
            ) from sf_exc
    except Exception as exc:
        raise AudioLoadError(
            f"Errore inatteso durante il caricamento di '{source_path.name}': {exc}"
        ) from exc


def _pydub_format(ext: str) -> str:
    """Mappa l'estensione al nome formato atteso da pydub."""
    mapping = {
        ".mp3": "mp3",
        ".wav": "wav",
        ".m4a": "m4a",
        ".mp4": "mp4",   # contenitore MP4 — FFmpeg lo decodifica nativamente
        ".flac": "flac",
        ".ogg": "ogg",
        ".aac": "aac",
        ".wma": "asf",  # pydub usa 'asf' per WMA
        ".aiff": "aiff",
    }
    return mapping.get(ext, ext.lstrip("."))


def _cache_wav_name(
    source_path: Path,
    sample_rate: int,
    normalize: bool,
    force_mono: bool,
) -> str:
    """
    Genera un nome file deterministico per il WAV in cache.
    Include hash del percorso originale per evitare collisioni.
    """
    import hashlib

    path_hash = hashlib.md5(str(source_path).encode()).hexdigest()[:8]
    stem = source_path.stem[:32]  # tronca nomi lunghi
    flags = f"sr{sample_rate}_n{int(normalize)}_m{int(force_mono)}"
    return f"{stem}_{path_hash}_{flags}.wav"


def _build_audio_info_from_wav(
    wav_path: Path,
    original_path: Path,
    was_converted: bool,
    was_normalized: bool,
) -> AudioInfo:
    """Costruisce AudioInfo leggendo i metadati da un WAV già esistente in cache."""
    info = sf.info(str(wav_path))
    return AudioInfo(
        wav_path=wav_path,
        original_path=original_path,
        sample_rate=info.samplerate,
        channels=info.channels,
        duration_seconds=info.duration,
        was_converted=was_converted,
        was_normalized=was_normalized,
        format_detected=original_path.suffix.lstrip("."),
    )


# ---------------------------------------------------------------------------
# Utility pubblica: rimozione cache
# ---------------------------------------------------------------------------


def clear_audio_cache(cache_dir: Path = config.CACHE_DIR) -> int:
    """
    Rimuove tutti i file WAV dalla directory di cache.

    Returns:
        Numero di file eliminati.
    """
    cache_dir = Path(cache_dir)
    removed = 0
    if cache_dir.exists():
        for f in cache_dir.glob("*.wav"):
            f.unlink()
            removed += 1
    logger.info("Cache audio pulita: %d file rimossi", removed)
    return removed


def check_ffmpeg() -> bool:
    """
    Verifica che FFmpeg sia installato e raggiungibile nel PATH di sistema.

    Returns:
        True se FFmpeg è disponibile, False altrimenti.
    """
    return ensure_ffmpeg_in_path() is not None
