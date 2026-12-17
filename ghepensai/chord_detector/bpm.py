"""
GhePensAI — Fase 2: BPM Analyzer
===================================
Responsabilità:
  - Stimare il BPM (battiti al minuto) del brano usando librosa.beat.beat_track().
  - Sfruttare la traccia "drums" (la più affidabile per il tracking del beat)
    se disponibile da Demucs, con fallback sulla traccia "other" o "bass".
  - Calcolare un indice di confidenza basato sulla stabilità degli inter-beat
    intervals (IBI): BPM con bassa varianza degli intervalli → alta confidenza.
  - Restituire (bpm, confidence) come coppia semplice, e opzionalmente
    i beat timestamps per analisi ritmiche avanzate.

Strategia di selezione della traccia sorgente per il beat tracking:
  1. drums.wav  → massima energia percussiva, ottimale per beat tracking
  2. other.wav  → se drums non disponibile (modello 2-stem)
  3. bass.wav   → ultima risorsa, utile per tempi lenti con basso prominente

Note sul beat tracking di librosa:
  - librosa.beat.beat_track() usa una combinazione di onset detection
    (flusso spettrale) e ottimizzazione dinamica (Viterbi sulla griglia
    metronomica) per essere robusto anche su segnali rumosi.
  - Il parametro start_bpm=120 imposta un prior ragionevole; trim=False
    evita che i beat marginali vengano tagliati.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf

from ghepensai import config
from ghepensai.models import SeparatedTracks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Risultato BPM & Downbeat (v2.0)
# ---------------------------------------------------------------------------


@dataclass
class BPMResult:
    """
    Risultato dell'analisi del tempo e della metrica (beat + downbeat).

    Attributes:
        bpm:              BPM stimato (float, es. 128.3).
        bpm_rounded:      BPM arrotondato all'intero più vicino.
        confidence:       Indice [0, 1] basato sulla stabilità degli IBI.
                          0.9+ → metronomo stabile; <0.5 → tempo incerto.
        beat_times:       Timestamp in secondi di ogni beat rilevato.
        source_track:     Nome della traccia usata per il tracking.
        ibi_std_ms:       Deviazione standard degli inter-beat intervals in ms.
        downbeat_times:   Timestamp in secondi del primo quarto di ogni battuta (downbeat).
    """
    bpm:            float
    bpm_rounded:    int
    confidence:     float
    beat_times:     np.ndarray
    source_track:   str
    ibi_std_ms:     float = 0.0
    downbeat_times: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    engine: str = "librosa"

    def __repr__(self) -> str:
        return (
            f"BPMResult(bpm={self.bpm:.1f}, confidence={self.confidence:.2f}, "
            f"source='{self.source_track}', beats={len(self.beat_times)}, "
            f"downbeats={len(self.downbeat_times)}, ibi_std={self.ibi_std_ms:.1f}ms)"
        )


# ---------------------------------------------------------------------------
# BPM & Downbeat Analyzer (Beat This! + Librosa fallback)
# ---------------------------------------------------------------------------


class BPMAnalyzer:
    """
    Stimatore del BPM, dei beat e dei downbeat (inizi battuta).

    In v2.0 supporta `Beat This!` (CPJKU ISMIR) per rilevare con precisione
    sia i singoli movimenti (`beat_times`) sia il primo quarto della battuta
    (`downbeat_times`), con fallback trasparente a `librosa.beat.beat_track`.
    """

    def __init__(
        self,
        start_bpm: float = 120.0,
        sample_rate: int = 44100,
        use_beat_this: Optional[bool] = None,
    ) -> None:
        self.start_bpm = start_bpm
        self.sample_rate = sample_rate
        if use_beat_this is None:
            # In ambiente pytest di base usiamo librosa per test sintetici istantanei,
            # a meno che use_beat_this non sia richiesto esplicitamente.
            self.use_beat_this = config.USE_BEAT_THIS and ("PYTEST_CURRENT_TEST" not in os.environ)
        else:
            self.use_beat_this = use_beat_this

    # ── Metodo pubblico ────────────────────────────────────────────────────

    def analyze(self, tracks: SeparatedTracks) -> BPMResult:
        """
        Stima il BPM, i beat e i downbeat sull'intera traccia.
        """
        signal, track_name, track_path = self._select_source_with_path(tracks)
        return self._analyze(signal, track_name, track_path)

    def analyze_file(self, path: str) -> BPMResult:
        return self._analyze(self._load_mono(path), "score", path)

    def _analyze(self, signal, track_name, track_path) -> BPMResult:
        engine = "librosa"
        logger.info("BPM Analysis — sorgente: %s", track_name)

        beat_times: Optional[np.ndarray] = None
        downbeat_times: Optional[np.ndarray] = None
        bpm_scalar: float = 0.0

        # ── Tentativo 1: Beat This! (CPJKU neural beat + downbeat tracker) ──
        if self.use_beat_this and track_path:
            bt_res = self._try_beat_this(track_path)
            if bt_res is not None:
                bt_beats, bt_downbeats = bt_res
                if len(bt_beats) >= 4:
                    beat_times = bt_beats
                    downbeat_times = bt_downbeats
                    ibis = np.diff(beat_times)
                    valid_ibis = ibis[(ibis > 0.20) & (ibis < 2.0)]
                    if len(valid_ibis) > 0:
                        bpm_scalar = float(60.0 / np.median(valid_ibis))
                        engine = "Beat This!"

        # ── Tentativo 2 / Fallback: Librosa beat_track ────────────────────
        if beat_times is None or bpm_scalar <= 0.0:
            bpm, beat_frames = librosa.beat.beat_track(
                y=signal,
                sr=self.sample_rate,
                start_bpm=self.start_bpm,
                trim=False,
                units="frames",
            )
            bpm_scalar = float(np.squeeze(bpm))
            beat_times = librosa.frames_to_time(
                beat_frames, sr=self.sample_rate
            ).astype(np.float64)
            # Stima griglia downbeat 4/4 a partire dal primo beat forte
            downbeat_times = beat_times[::4].copy() if len(beat_times) > 0 else np.array([], dtype=np.float64)

        confidence, ibi_std_ms = self._compute_confidence(beat_times)

        result = BPMResult(
            bpm=round(bpm_scalar, 2),
            bpm_rounded=int(round(bpm_scalar)),
            confidence=round(confidence, 3),
            beat_times=beat_times,
            source_track=track_name,
            engine=engine,
            ibi_std_ms=round(ibi_std_ms, 1),
            downbeat_times=downbeat_times if downbeat_times is not None else np.array([], dtype=np.float64),
        )

        logger.info(
            "✓ BPM: %.1f (±%.1f ms IBI std)  confidenza: %.2f  beat: %d  downbeat: %d",
            result.bpm,
            result.ibi_std_ms,
            result.confidence,
            len(result.beat_times),
            len(result.downbeat_times),
        )
        return result

    # ── Helpers ───────────────────────────────────────────────────────────

    def _try_beat_this(self, audio_path: str) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """
        Esegue `Beat This!` (`File2Beats`) sul file audio indicato.
        Ritorna `(beat_times, downbeat_times)` in secondi o None se non disponibile.
        """
        try:
            from beat_this.inference import CHECKPOINT_URL, File2Beats  # type: ignore[import]
            from ghepensai.hardware import HardwareBackendManager

            device = config.BEAT_THIS_DEVICE
            use_fp16 = str(device).startswith("cuda")
            logger.info("Avvio Beat This! (CPJKU) su device=%s (fp16=%s)...", device, use_fp16)
            from ghepensai.download_progress import prepare_torch_checkpoint

            prepare_torch_checkpoint(CHECKPOINT_URL + "/final0.ckpt", "beat_this-final0.ckpt")
            f2b = File2Beats(checkpoint_path="final0", device=device, float16=use_fp16, dbn=False)
            beats, downbeats = f2b(audio_path)
            del f2b
            HardwareBackendManager.clear_memory()
            return (
                np.asarray(beats, dtype=np.float64),
                np.asarray(downbeats, dtype=np.float64),
            )
        except Exception as exc:
            logger.warning("Beat This! non disponibile o fallito (%s), uso fallback librosa.", exc)
            return None

    def _select_source(self, tracks: SeparatedTracks) -> tuple[np.ndarray, str]:
        signal, name, _ = self._select_source_with_path(tracks)
        return signal, name

    def _select_source_with_path(
        self, tracks: SeparatedTracks
    ) -> tuple[np.ndarray, str, Optional[str]]:
        """
        Seleziona la traccia più adatta per il beat tracking.
        Ordine di priorità: drums → other → bass.
        """
        candidates: list[tuple[Optional[str], str]] = [
            (tracks.drums_path,         "drums"),
            (tracks.accompaniment_path, "other"),
            (tracks.bass_path,          "bass"),
        ]

        for path, name in candidates:
            if path and Path(path).exists():
                logger.debug("Selezione traccia BPM: %s (%s)", name, path)
                signal = self._load_mono(path)
                return signal, name, str(path)

        raise ValueError(
            "BPMAnalyzer: nessuna traccia valida trovata in SeparatedTracks. "
            "Assicurati che DemucsAdapter abbia prodotto almeno uno dei file: "
            "drums, other, bass."
        )

    def _load_mono(self, path: str) -> np.ndarray:
        """
        Carica il file WAV come segnale mono float32.
        Downmix stereo via media dei canali.
        """
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]

        if sr != self.sample_rate:
            logger.debug("BPM resampling: %d → %d Hz", sr, self.sample_rate)
            mono = librosa.resample(mono, orig_sr=sr, target_sr=self.sample_rate)

        return mono.astype(np.float32)

    @staticmethod
    def _compute_confidence(beat_times: np.ndarray) -> tuple[float, float]:
        if len(beat_times) < 3:
            return 0.5, 999.0

        ibis = np.diff(beat_times) * 1000.0   # Inter-Beat Intervals in ms
        ibi_std = float(np.std(ibis))
        confidence = float(np.exp(-ibi_std / 50.0))
        return float(np.clip(confidence, 0.0, 1.0)), ibi_std


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def analyze_bpm(
    tracks: SeparatedTracks,
    start_bpm: float = 120.0,
    use_beat_this: Optional[bool] = None,
) -> BPMResult:
    """
    Entry point semplificato per l'analisi del BPM e dei downbeat.
    """
    analyzer = BPMAnalyzer(start_bpm=start_bpm, use_beat_this=use_beat_this)
    return analyzer.analyze(tracks)

