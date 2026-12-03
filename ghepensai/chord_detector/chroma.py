"""
GhePensAI — Fase 2: Chroma Extractor (CQT-based)
==================================================
Responsabilità:
  - Caricare le tracce "other" (chitarre/tastiere) e "bass" (basso elettrico)
    prodotte da Demucs e combinarle secondo una strategia configurabile.
  - Applicare HPSS (Harmonic-Percussive Source Separation) per isolare il
    componente armonico residuo e ridurre il rumore delle registrazioni live.
  - Estrarre il Chromagram via CQT (Constant-Q Transform) per ottenere una
    rappresentazione pitch-class robusta sulle 12 note della scala cromatica.
  - Restituire una ChromaResult con la matrice [12 × n_frames] e i timestamp
    di ogni frame pronti per il template matching in ChordRecognizer.

Motivazione MIR per la combinazione bass + other:
  - La traccia "bass" porta la fondamentale dell'accordo con energia concentrata
    nelle ottave basse (C2–C4), spesso la componente più stabile nelle
    registrazioni live rumorose.
  - La traccia "other" porta le armonie superiori (terza, settima) necessarie
    per distinguere accordi omofoni (es. C vs Am che condividono la quinta G).
  - Combinare le due sorgenti prima dell'estrazione CQT massimizza
    l'informazione armonica disponibile al riconoscitore.

Strategie di mix disponibili (MixStrategy):
  ┌─────────────────────┬──────────────────────────────────────────────────────┐
  │ OTHER_ONLY          │ Solo traccia "other". Baseline rapida.               │
  │ BASS_ONLY           │ Solo basso. Utile per tonalità e fondamentali.       │
  │ WEIGHTED_MIX        │ Somma pesata dei segnali prima della CQT.            │
  │                     │ Bass enfatizza la fondamentale, other le armonie.    │
  │ CHROMA_BLEND        │ CQT separata su ciascuna traccia → blend dei chroma. │
  │                     │ Più costoso ma massima separazione delle contribuzioni│
  └─────────────────────┴──────────────────────────────────────────────────────┘

Pipeline interna per ogni traccia:
  WAV → mono → HPSS harmonic component → chroma_cqt → l2-norm → smooth (mediana)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from ghepensai import config
from ghepensai.models import SeparatedTracks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enumerazione strategie di mix
# ---------------------------------------------------------------------------


class MixStrategy(str, Enum):
    """
    Strategia di combinazione delle tracce bass e other per l'estrazione chroma.

    Attributi della stringa per serializzabilità JSON/Pydantic.
    """
    OTHER_ONLY   = "other_only"    # solo chitarre/tastiere
    BASS_ONLY    = "bass_only"     # solo basso (fondamentale pura)
    WEIGHTED_MIX = "weighted_mix"  # mix pesato dei segnali audio (default)
    CHROMA_BLEND = "chroma_blend"  # blend dei chromagrammi separati (più preciso)


# ---------------------------------------------------------------------------
# Parametri CQT e HPSS
# ---------------------------------------------------------------------------


@dataclass
class ChromaConfig:
    """
    Parametri di configurazione per l'estrazione del Chromagram.

    Attributes:
        hop_length:       Frame hop in campioni. 512 @ 44100 Hz → ~11.6ms/frame.
        n_chroma:         Numero di bin pitch-class (sempre 12 per la scala cromatica).
        n_octaves:        Ottave coperte dalla CQT. 7 copre C1–C8.
        bins_per_octave:  Risoluzione frequenziale CQT. 36 = 3 bin/semitono.
        fmin:             Frequenza minima CQT. C1 (~32.7 Hz) include il basso profondo.
        chroma_norm:      Norma per la normalizzazione dei frame chroma (L2 default).
        hpss_margin:      Margine HPSS. Valori alti → separazione più aggressiva.
        median_size:      Finestra (in frame) del filtro mediano post-estrazione.
        mix_strategy:     Strategia di combinazione delle tracce.
        bass_weight:      Peso del basso nel WEIGHTED_MIX e CHROMA_BLEND [0.0–1.0].
        other_weight:     Peso di "other" nel WEIGHTED_MIX e CHROMA_BLEND [0.0–1.0].
    """
    hop_length:      int         = config.CHROMA_HOP_LENGTH   # default: 512
    n_chroma:        int         = 12
    n_octaves:       int         = 7
    bins_per_octave: int         = 36                          # 3 per semitono
    fmin:            float       = field(default_factory=lambda: float(librosa.note_to_hz("C1")))
    chroma_norm:     Optional[int] = 2                         # norma L2
    hpss_margin:     float       = 4.0    # 4.0: separazione armonica aggressiva per studio
    median_size:     int         = config.CHORD_SMOOTH_WINDOW  # default: 9 frame
    # CHROMA_BLEND: CQT separata su ogni stem poi blend dei chromagrammi.
    # Evita che il basso sovrasti le armonie della chitarra (ottimale per studio).
    mix_strategy:    MixStrategy = MixStrategy.CHROMA_BLEND
    bass_weight:     float       = 0.40   # studio: chitarra porta più info armonica
    other_weight:    float       = 0.60   # chitarre/tastiere = armonie superiori

    def __post_init__(self) -> None:
        if not (0.0 <= self.bass_weight <= 1.0):
            raise ValueError("bass_weight deve essere in [0.0, 1.0]")
        if not (0.0 <= self.other_weight <= 1.0):
            raise ValueError("other_weight deve essere in [0.0, 1.0]")


# ---------------------------------------------------------------------------
# Risultato dell'estrazione
# ---------------------------------------------------------------------------


@dataclass
class ChromaResult:
    """
    Output del ChromaExtractor: matrice chroma e metadati di frame.

    Attributes:
        chroma:             Matrice [12, n_frames] float32, valori in [0, 1].
                            Asse 0: pitch-class (C, C#, D, ..., B).
                            Asse 1: frame temporali.
        frame_times:        Array [n_frames] con il timestamp (secondi) del
                            centro di ogni frame.
        hop_length:         Hop length usato per la CQT (in campioni).
        sample_rate:        Sample rate del segnale processato (Hz).
        mix_strategy:       Strategia di combinazione usata.
        source_description: Descrizione leggibile delle sorgenti combinate.
        percussive_energy:  Energia percussiva per frame (opzionale).
        bass_chroma:        Matrice [12, n_frames] del solo basso (opzionale, usata per slash chords).
        n_frames:           Numero totale di frame chroma.
    """
    chroma:             np.ndarray
    frame_times:        np.ndarray
    hop_length:         int
    sample_rate:        int
    mix_strategy:       MixStrategy
    source_description: str
    percussive_energy:  Optional[np.ndarray] = None
    bass_chroma:        Optional[np.ndarray] = None
    n_frames:           int = field(init=False)

    def __post_init__(self) -> None:
        self.n_frames = self.chroma.shape[1]
        if self.chroma.shape[0] != 12:
            raise ValueError(f"chroma.shape[0] deve essere 12, non {self.chroma.shape[0]}")

    def time_to_frame(self, t: float) -> int:
        """Converte un timestamp in secondi nell'indice frame più vicino."""
        idx = int(np.round(t * self.sample_rate / self.hop_length))
        return int(np.clip(idx, 0, self.n_frames - 1))

    def frame_to_time(self, frame_idx: int) -> float:
        """Converte un indice frame in timestamp secondi."""
        return float(frame_idx * self.hop_length / self.sample_rate)

    @property
    def duration_seconds(self) -> float:
        return float(self.frame_times[-1]) if self.n_frames > 0 else 0.0


# ---------------------------------------------------------------------------
# ChromaExtractor — classe principale
# ---------------------------------------------------------------------------


class ChromaExtractor:
    """
    Estrae il Chromagram CQT dalle tracce armoniche Demucs (4-stem o 6-stem).
    Con `htdemucs_6s`, combina `guitar + piano + other` per le armonie superiori
    e conserva `bass_chroma` per il rilevamento della fondamentale e degli slash chords.
    """

    def __init__(self, cfg: Optional[ChromaConfig] = None) -> None:
        self.cfg = cfg or ChromaConfig()

    # ── Metodo pubblico ────────────────────────────────────────────────────

    def extract(self, tracks: SeparatedTracks) -> ChromaResult:
        sr = tracks.sample_rate
        strategy = self.cfg.mix_strategy
        logger.info("ChromaExtractor — strategia: %s  SR: %d Hz", strategy.value, sr)

        bass_chroma: Optional[np.ndarray] = None
        if strategy == MixStrategy.CHROMA_BLEND:
            chroma, perc, desc, bass_chroma = self._blend_chromas_with_bass(tracks, sr)
        else:
            signal, desc = self._mix_signals(tracks, sr)
            chroma, perc = self._chroma_from_signal(signal, sr)

        # Smoothing temporale (filtro mediano su asse frame)
        if self.cfg.median_size > 1:
            chroma = median_filter(chroma, size=(1, self.cfg.median_size))
            if perc is not None:
                perc = median_filter(perc, size=self.cfg.median_size)
            if bass_chroma is not None:
                bass_chroma = self._normalize_chroma(
                    median_filter(bass_chroma, size=(1, self.cfg.median_size))
                )

        # Ri-normalizza dopo lo smoothing
        chroma = self._normalize_chroma(chroma)

        frame_times = librosa.frames_to_time(
            np.arange(chroma.shape[1]),
            sr=sr,
            hop_length=self.cfg.hop_length,
        ).astype(np.float32)

        logger.info(
            "✓ Chroma estratto: %d frame (%.1fs)  sorgente: %s",
            chroma.shape[1],
            float(frame_times[-1]) if len(frame_times) > 0 else 0.0,
            desc,
        )

        return ChromaResult(
            chroma=chroma.astype(np.float32),
            frame_times=frame_times,
            hop_length=self.cfg.hop_length,
            sample_rate=sr,
            mix_strategy=strategy,
            source_description=desc,
            percussive_energy=perc.astype(np.float32) if perc is not None else None,
            bass_chroma=bass_chroma.astype(np.float32) if bass_chroma is not None else None,
        )

    # ── Strategie di mix dei segnali ──────────────────────────────────────

    def _load_harmonic_upper(self, tracks: SeparatedTracks, sr: int) -> tuple[np.ndarray, str]:
        """
        Carica il segnale armonico superiore:
        - Se sono presenti le stem 6s (`guitar_path` / `piano_path`), combina
          `guitar + piano + 0.4 * other` per massimizzare la nitidezza di chitarre e tastiere.
        - Altrimenti usa `accompaniment_path` (`other.wav`).
        """
        other = self._load_mono(tracks.accompaniment_path, sr)
        has_guitar = bool(tracks.guitar_path and Path(tracks.guitar_path).exists())
        has_piano = bool(tracks.piano_path and Path(tracks.piano_path).exists())

        if not has_guitar and not has_piano:
            return other, "other (chitarre/tastiere)"

        parts = [0.40 * other]
        labels = ["other×0.4"]
        if has_guitar and tracks.guitar_path:
            g = self._load_mono(tracks.guitar_path, sr)
            parts.append(1.0 * g)
            labels.append("guitar")
        if has_piano and tracks.piano_path:
            p = self._load_mono(tracks.piano_path, sr)
            parts.append(1.0 * p)
            labels.append("piano")

        min_len = min(len(x) for x in parts)
        combined = sum(x[:min_len] for x in parts)
        peak = np.abs(combined).max()
        if peak > 1e-6:
            combined = combined / peak
        return combined.astype(np.float32), "+".join(labels)

    def _mix_signals(
        self, tracks: SeparatedTracks, sr: int
    ) -> tuple[np.ndarray, str]:
        strategy = self.cfg.mix_strategy

        if strategy == MixStrategy.OTHER_ONLY:
            signal, label = self._load_harmonic_upper(tracks, sr)
            return signal, label

        if strategy == MixStrategy.BASS_ONLY:
            if not tracks.bass_path:
                logger.warning("bass_path non disponibile; fallback a other_only.")
                signal, _ = self._load_harmonic_upper(tracks, sr)
                return signal, "other (bass non disponibile)"
            signal = self._load_mono(tracks.bass_path, sr)
            return signal, "bass (fondamentale)"

        # WEIGHTED_MIX — somma pesata dei segnali nel dominio tempo
        other, upper_label = self._load_harmonic_upper(tracks, sr)

        if not tracks.bass_path:
            logger.warning("bass_path non disponibile; WEIGHTED_MIX → other_only.")
            return other, f"{upper_label} (bass non disponibile)"

        bass = self._load_mono(tracks.bass_path, sr)
        bass, other = self._align_lengths(bass, other)

        bw = self.cfg.bass_weight
        ow = self.cfg.other_weight
        mixed = bw * bass + ow * other

        peak = np.abs(mixed).max()
        if peak > 1e-6:
            mixed /= peak

        desc = f"weighted_mix (bass×{bw:.2f} + {upper_label}×{ow:.2f})"
        logger.debug("Mix pesato: bass×%.2f + %s×%.2f", bw, upper_label, ow)
        return mixed, desc

    def _blend_chromas(
        self, tracks: SeparatedTracks, sr: int
    ) -> tuple[np.ndarray, np.ndarray, str]:
        blended, blended_perc, desc, _ = self._blend_chromas_with_bass(tracks, sr)
        return blended, blended_perc, desc

    def _blend_chromas_with_bass(
        self, tracks: SeparatedTracks, sr: int
    ) -> tuple[np.ndarray, np.ndarray, str, Optional[np.ndarray]]:
        """
        Strategia CHROMA_BLEND:
        Estrae il chromagramma separatamente da bass (ottave basse C1-C4) e dal
        mix armonico superiore (`guitar + piano + other`), poi li combina.
        Restituisce anche `chroma_bass` isolato per il rilevamento degli slash chords.
        """
        other, upper_label = self._load_harmonic_upper(tracks, sr)
        chroma_other, perc_other = self._chroma_from_signal(other, sr)

        if not tracks.bass_path:
            logger.warning("bass_path non disponibile; CHROMA_BLEND → solo %s.", upper_label)
            return chroma_other, perc_other, f"chroma_blend (solo {upper_label}, bass non disponibile)", None

        bass = self._load_mono(tracks.bass_path, sr)
        chroma_bass, perc_bass = self._chroma_from_signal(bass, sr)

        n_frames = min(chroma_bass.shape[1], chroma_other.shape[1], len(perc_bass), len(perc_other))
        chroma_bass  = chroma_bass[:, :n_frames]
        chroma_other = chroma_other[:, :n_frames]
        perc_bass    = perc_bass[:n_frames]
        perc_other   = perc_other[:n_frames]

        bw = self.cfg.bass_weight
        ow = self.cfg.other_weight
        blended = bw * chroma_bass + ow * chroma_other
        blended_perc = bw * perc_bass + ow * perc_other

        desc = f"chroma_blend (bass×{bw:.2f} + {upper_label}×{ow:.2f})"
        logger.debug("Blend chroma: bass×%.2f + %s×%.2f  frame: %d", bw, upper_label, ow, n_frames)
        return blended, blended_perc, desc, chroma_bass

    # ── Pipeline di estrazione CQT ────────────────────────────────────────

    def _chroma_from_signal(self, signal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Pipeline completa: HPSS → chroma_cqt → normalizzazione L2.

        Applica la HPSS prima della CQT per ridurre il rumore percussivo
        residuo (cassa, rullante, transienti) che inquina il chromagramma
        nelle registrazioni live.

        Args:
            signal: Segnale mono float32 1D.
            sr:     Sample rate in Hz.

        Returns:
            (chroma [12, n_frames], percussive_rms [n_frames]) float32.
        """
        # ── HPSS: isola il componente armonico e percussivo ───────────────
        logger.debug("HPSS (margin=%.1f)...", self.cfg.hpss_margin)
        harmonic, percussive = librosa.effects.hpss(signal, margin=self.cfg.hpss_margin)

        # Calcoliamo la RMS dell'energia percussiva per frame
        hop = self.cfg.hop_length
        flen = hop * 4
        perc_rms = librosa.feature.rms(y=percussive, frame_length=flen, hop_length=hop)[0]

        # ── Chroma CQT ────────────────────────────────────────────────────
        # Usa CQT invece di STFT chroma perché:
        #  - Risoluzione logaritmica in frequenza → bin più larghi nelle basse
        #    ottave e più stretti nelle alte (corrisponde alla percezione umana).
        #  - Maggiore sensibilità alle fondamentali del basso (fmin basso).
        #  - Meno artefatti di leakage spettrale su segnali tonali puri.
        logger.debug(
            "Chroma CQT: hop=%d  n_octaves=%d  bins/oct=%d  fmin=%.1fHz",
            self.cfg.hop_length,
            self.cfg.n_octaves,
            self.cfg.bins_per_octave,
            self.cfg.fmin,
        )
        chroma = librosa.feature.chroma_cqt(
            y=harmonic,
            sr=sr,
            hop_length=self.cfg.hop_length,
            fmin=self.cfg.fmin,
            n_chroma=self.cfg.n_chroma,
            n_octaves=self.cfg.n_octaves,
            bins_per_octave=self.cfg.bins_per_octave,
            norm=None,   # normalizzazione manuale dopo per controllo preciso
        )

        # Allineamento lunghezze
        n_frames = min(chroma.shape[1], len(perc_rms))
        chroma = chroma[:, :n_frames]
        perc_rms = perc_rms[:n_frames]

        chroma_norm = self._normalize_chroma(chroma)
        return chroma_norm, perc_rms

    # ── Helpers ───────────────────────────────────────────────────────────

    def _load_mono(self, path: str, target_sr: int) -> np.ndarray:
        """
        Carica un file WAV come segnale mono float32.

        Se il file è stereo, i canali vengono sommati e la media viene
        calcolata (downmix standard). Il segnale viene ricampionato se
        il sample rate differisce dal target.

        Args:
            path:      Percorso assoluto al file WAV.
            target_sr: Sample rate target in Hz.

        Returns:
            Array float32 1D normalizzato in [-1.0, +1.0].
        """
        logger.debug("Caricamento mono: %s", Path(path).name)
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)

        # Downmix stereo → mono (media dei canali)
        if data.shape[1] > 1:
            mono = data.mean(axis=1)
        else:
            mono = data[:, 0]

        # Resampling se necessario
        if sr != target_sr:
            logger.debug("Resampling %d → %d Hz", sr, target_sr)
            mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)

        return mono.astype(np.float32)

    @staticmethod
    def _align_lengths(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Allinea due segnali 1D alla lunghezza del più corto tramite troncamento.

        Due tracce separate da Demucs hanno sempre la stessa lunghezza, ma
        piccole differenze di rounding possono emergere dopo il resampling.
        """
        n = min(len(a), len(b))
        return a[:n], b[:n]

    @staticmethod
    def _normalize_chroma(chroma: np.ndarray) -> np.ndarray:
        """
        Normalizza ogni colonna (frame) del chromagramma con norma L2.

        Frame con energia molto bassa (silenzio, pausa) vengono lasciati a zero
        invece di amplificare il rumore di fondo.

        Args:
            chroma: Matrice [12, n_frames].

        Returns:
            Matrice normalizzata [12, n_frames], valori in [0, 1].
        """
        norms = np.linalg.norm(chroma, axis=0, keepdims=True)  # [1, n_frames]
        # Evita divisione per zero su frame silenziosi
        norms = np.where(norms < 1e-6, 1.0, norms)
        return (chroma / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def extract_chroma(
    tracks: SeparatedTracks,
    strategy: MixStrategy = MixStrategy.WEIGHTED_MIX,
    bass_weight: float = 0.55,
    other_weight: float = 0.45,
) -> ChromaResult:
    """
    Entry point semplificato per l'estrazione chroma.

    Args:
        tracks:       SeparatedTracks da DemucsAdapter.
        strategy:     Strategia di combinazione delle tracce.
        bass_weight:  Peso del basso (usato in WEIGHTED_MIX e CHROMA_BLEND).
        other_weight: Peso di "other" (usato in WEIGHTED_MIX e CHROMA_BLEND).

    Returns:
        ChromaResult pronto per ChordRecognizer.
    """
    cfg = ChromaConfig(
        mix_strategy=strategy,
        bass_weight=bass_weight,
        other_weight=other_weight,
    )
    return ChromaExtractor(cfg).extract(tracks)
