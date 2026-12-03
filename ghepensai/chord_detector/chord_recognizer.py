"""
GhePensAI — Fase 2: Chord Recognizer (Template Matching)
=========================================================
Responsabilità:
  - Costruire una libreria di 24 template armonici (12 maggiori + 12 minori)
    come vettori pitch-class normalizzati nello spazio chroma a 12 dimensioni.
  - Riconoscere l'accordo più probabile per ogni frame della ChromaResult
    tramite similarità del coseno tra il frame chroma e ciascun template.
  - Applicare smoothing temporale (filtro mediano) sulla sequenza di etichette
    per eliminare flickering nell'identificazione degli accordi.
  - Raggruppare frame consecutivi con lo stesso accordo in ChordEvent con
    timestamps precisi (run-length encoding sulla sequenza smussata).
  - Filtrare accordi troppo brevi (< CHORD_MIN_DURATION) come artefatti.
  - Stimare la tonalità del brano con l'algoritmo Krumhansl-Schmuckler
    (correlazione di Pearson tra il profilo chroma medio e i 24 profili
    tonali maggiori/minori).
  - Restituire un ChordTimeline completo pronto per l'allineatore testo-accordi.

Matematica del Template Matching:
  Per ogni frame chroma c ∈ ℝ¹² (normalizzato L2):
    similarity(c, t_i) = cos(θ) = (c · t_i) / (‖c‖ · ‖t_i‖)
  Poiché c è già normalizzato L2 e i template sono pre-normalizzati:
    similarity(c, t_i) = c · t_i   ∈ [0, 1]
  Il riconoscimento è: chord* = argmax_i similarity(c, t_i)

Template Armonici (profilo binario smussato con kernel Gaussiano):
  Accordo maggiore (es. C): pesi concentrati su {0, 4, 7} (root, M3, P5)
  Accordo minore (es. Cm):  pesi concentrati su {0, 3, 7} (root, m3, P5)
  Lo smearing Gaussiano (σ=1.0 semitono) modella la tolleranza di intonazione
  tipica di una registrazione live (imprecisioni di accordatura).

Algoritmo Krumhansl-Schmuckler per Key Estimation:
  Usa i profili empirici di Krumhansl e Kessler (1982) che rappresentano
  la gerarchia di prominenza delle 12 altezze in una tonalità.
  Per ogni tonalità k ∈ {C maj, C# maj, ..., B min}:
    score(k) = Pearson(mean_chroma, profile_k_rotated)
  La tonalità stimata è quella con il massimo score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter
from scipy.stats import pearsonr

from ghepensai import config
from ghepensai.chord_detector.chroma import ChromaResult
from ghepensai.models import ChordEvent, ChordTimeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Nomenclatura musicale
# ---------------------------------------------------------------------------

# Nomi delle 12 pitch-class (notazione anglosassone), indice 0 = C
NOTE_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)

# Label dell'accordo "no chord" (silenzio o sezione non identificata)
NO_CHORD_LABEL = "N"


# ---------------------------------------------------------------------------
# Profili tonali Krumhansl-Kessler (1982)
# ---------------------------------------------------------------------------

# Profilo maggiore: peso di ogni grado scalare in una tonalità maggiore
# Valori empirici derivati da esperimenti percettivi (probe tone paradigm)
_KK_MAJOR_PROFILE = np.array([
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
    2.52, 5.19, 2.39, 3.66, 2.29, 2.88
], dtype=np.float64)

# Profilo minore (scala naturale armonica)
_KK_MINOR_PROFILE = np.array([
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
    2.54, 4.75, 3.98, 2.69, 3.34, 3.17
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Template degli accordi
# ---------------------------------------------------------------------------


def _gaussian_smear(indices: list[int], size: int = 12, sigma: float = 1.0) -> np.ndarray:
    """
    Costruisce un vettore di lunghezza `size` con picchi Gaussiani nelle
    posizioni `indices` e code che si avvolgono circolarmente (modulo 12).

    Il wrap circolare è essenziale per la struttura pitch-class: il semitono
    B (indice 11) e il C (indice 0) sono adiacenti nella scala cromatica.

    Args:
        indices: Posizioni dei picchi (gradi dell'accordo in semitoni dal root).
        size:    Dimensione del vettore (12 per pitch-class).
        sigma:   Deviazione standard del kernel Gaussiano in semitoni.

    Returns:
        Vettore float64 normalizzato a norma unitaria.
    """
    template = np.zeros(size, dtype=np.float64)
    for idx in indices:
        for j in range(size):
            # Distanza circolare (shortest path sul circle of semitones)
            dist = min(abs(j - idx), size - abs(j - idx))
            template[j] += np.exp(-0.5 * (dist / sigma) ** 2)
    # Normalizzazione L2
    norm = np.linalg.norm(template)
    return template / norm if norm > 1e-8 else template


def _build_chord_templates(sigma: float = 1.0) -> tuple[np.ndarray, list[str]]:
    """
    Costruisce la matrice dei template per i 24 accordi standard
    (12 maggiori + 12 minori), ciascuno espresso come vettore pitch-class.

    Struttura degli accordi:
      Maggiore: root (0), terza maggiore (+4 semitoni), quinta (+7)
      Minore:   root (0), terza minore (+3 semitoni),  quinta (+7)

    I template vengono ruotati per ogni root (C, C#, D, ..., B).

    Args:
        sigma: Ampiezza dello smearing Gaussiano in semitoni.
               Aumentare per tollerare più imprecisione di intonazione live.

    Returns:
        (template_matrix [24, 12], chord_labels [24])
        Ordine: [C_maj, C#_maj, ..., B_maj, C_min, C#_min, ..., B_min]
    """
    templates: list[np.ndarray] = []
    labels: list[str] = []

    # ── Accordi Maggiori ──────────────────────────────────────────────────
    for root in range(12):
        # Gradi in semitoni dal root: root, M3, P5
        degrees = [root % 12, (root + 4) % 12, (root + 7) % 12]
        templates.append(_gaussian_smear(degrees, sigma=sigma))
        labels.append(f"{NOTE_NAMES[root]}")

    # ── Accordi Minori ────────────────────────────────────────────────────
    for root in range(12):
        # Gradi in semitoni dal root: root, m3, P5
        degrees = [root % 12, (root + 3) % 12, (root + 7) % 12]
        templates.append(_gaussian_smear(degrees, sigma=sigma))
        labels.append(f"{NOTE_NAMES[root]}m")

    return np.array(templates, dtype=np.float64), labels


# ---------------------------------------------------------------------------
# Configurazione riconoscitore
# ---------------------------------------------------------------------------


@dataclass
class RecognizerConfig:
    """
    Parametri di configurazione per ChordRecognizer.

    Attributes:
        template_sigma:    σ dello smearing Gaussiano sui template. Default 1.0
                           semitono. Aumentare per registrazioni live fuori
                           accordo (es. 1.5–2.0).
        smooth_window:     Finestra (frame) del filtro mediano sulla sequenza
                           di etichette. Riduce il flickering rapido.
        min_chord_duration: Durata minima (secondi) di un ChordEvent valido.
                           Accordi più brevi vengono uniti al precedente o rimossi.
        no_chord_threshold: Soglia di confidenza sotto la quale un frame viene
                           classificato come NO_CHORD invece dell'accordo più
                           simile. Utile per sezioni strumentali assenti/silenziose.
        include_no_chord:  Se True, include eventi NO_CHORD nell'output finale.
    """
    # sigma 0.8: smearing più stretto per audio studio in accordatura — riduce
    # i falsi positivi su accordi adiacenti (es. F vs F#, Am vs A)
    template_sigma:     float = 0.8
    smooth_window:      int   = config.CHORD_SMOOTH_WINDOW  # default: 9
    min_chord_duration: float = config.CHORD_MIN_DURATION   # default: 0.5s
    # Soglia più alta: scarta frame ambigui invece di assegnare l'accordo sbagliato
    no_chord_threshold: float = 0.30
    include_no_chord:   bool  = False
    minor_penalty_alpha: float = 0.5


# ---------------------------------------------------------------------------
# ChordRecognizer
# ---------------------------------------------------------------------------


class ChordRecognizer:
    """
    Riconoscitore di accordi per template matching su chromagramma CQT.

    La classe costruisce i template una volta sola al momento dell'istanziazione
    (pattern Eager Initialization) per ottimizzare le chiamate ripetute a recognize().

    Attributes:
        cfg:            Configurazione del riconoscitore.
        template_matrix: Matrice [24, 12] dei template pre-normalizzati.
        chord_labels:   Lista [24] delle etichette accordo (es. "Am", "G").
    """

    def __init__(self, cfg: Optional[RecognizerConfig] = None) -> None:
        self.cfg = cfg or RecognizerConfig()
        self.template_matrix, self.chord_labels = _build_chord_templates(
            sigma=self.cfg.template_sigma
        )
        logger.debug(
            "ChordRecognizer inizializzato: %d template  σ=%.1f  smooth=%d frame",
            len(self.chord_labels),
            self.cfg.template_sigma,
            self.cfg.smooth_window,
        )

    # ── Metodo pubblico ────────────────────────────────────────────────────

    def recognize(self, chroma_result: ChromaResult, bpm: float = 120.0) -> ChordTimeline:
        """
        Esegue il riconoscimento degli accordi su tutti i frame chroma.

        Pipeline interna:
          1. Similarity matrix: dot product [n_frames, 24] = chroma.T @ templates.T
          2. Argmax per frame → sequenza di etichette accordo
          3. Filtro mediano sulla sequenza → elimina flickering
          4. Run-length encoding → lista di ChordEvent con timestamps
          5. Filtraggio durata minima
          6. Stima tonalità (Krumhansl-Schmuckler)

        Args:
            chroma_result: Output di ChromaExtractor.extract().
            bpm:           BPM stimato (usato per contestualizzare il risultato
                           nel ChordTimeline ma non influenza il riconoscimento).

        Returns:
            ChordTimeline con lista di ChordEvent e stima della tonalità.
        """
        chroma  = chroma_result.chroma.astype(np.float64)   # [12, n_frames]
        times   = chroma_result.frame_times                   # [n_frames]
        n_frames = chroma_result.n_frames

        logger.info(
            "ChordRecognizer — %d frame  %.1fs  SR:%d  hop:%d",
            n_frames,
            chroma_result.duration_seconds,
            chroma_result.sample_rate,
            chroma_result.hop_length,
        )

        # ── Step 1: Matrice di similarità ─────────────────────────────────
        # similarity_matrix: [n_frames, 24]
        # Ogni riga = similarità del frame con i 24 template
        similarity_matrix = (chroma.T @ self.template_matrix.T)  # [n_frames, 24]

        # ── Penalizzazione Asimmetrica della Terza Minore (PAM) — Vettorializzata ─
        # Sostituisce il loop Python su 12 root con indexing matriciale NumPy.
        # roots=[0..11], M3_bins e m3_bins sono array [12] di indici pitch-class.
        # excess: [12, n_frames] — eccesso energia terza maggiore su terza minore.
        # penalty.T: [n_frames, 12] — sottratto in-place alle colonne minori [12:24].
        _roots   = np.arange(12)
        _M3_bins = (_roots + 4) % 12   # bin della terza maggiore per ogni root
        _m3_bins = (_roots + 3) % 12   # bin della terza minore per ogni root
        _excess  = np.maximum(0.0, chroma[_M3_bins, :] - chroma[_m3_bins, :])  # [12, n_frames]
        _penalty = self.cfg.minor_penalty_alpha * _excess                        # [12, n_frames]
        similarity_matrix[:, 12:] -= _penalty.T                                  # [n_frames, 12]

        # ── Step 2: Argmax per frame → etichette grezze ───────────────────
        best_indices    = np.argmax(similarity_matrix, axis=1)       # [n_frames]
        best_confidence = similarity_matrix[np.arange(n_frames), best_indices]  # [n_frames]

        # Applica soglia NO_CHORD
        raw_labels = np.where(
            best_confidence >= self.cfg.no_chord_threshold,
            best_indices,
            -1,  # -1 = NO_CHORD
        )

        # ── Step 3: Smoothing (filtro mediano sulla sequenza di indici) ───
        if self.cfg.smooth_window > 1:
            # Il filtro mediano su indici interi produce risultati stabili
            # perché le etichette numeriche sono già ordinate per similarità
            if chroma_result.percussive_energy is not None:
                # Calcoliamo smoothed con la finestra standard (es. 9)
                smoothed_standard = median_filter(
                    raw_labels.astype(np.float64),
                    size=self.cfg.smooth_window,
                    mode="nearest",
                ).astype(np.int32)
                # Calcoliamo smoothed con la finestra corta (es. 3) per passaggi rapidi
                smoothed_short = median_filter(
                    raw_labels.astype(np.float64),
                    size=3,
                    mode="nearest",
                ).astype(np.int32)

                # Flux dell'energia percussiva — vettorializzato con sliding_window_view.
                # Sostituisce il loop Python frame-by-frame con una finestra scorrevole [n-2, 3].
                pe = chroma_result.percussive_energy
                flux = np.zeros_like(pe)
                if len(pe) > 2:
                    _windows      = sliding_window_view(pe, 3)           # [n_frames-2, 3]
                    flux[1:-1]    = _windows.max(axis=1) - _windows.min(axis=1)
                    flux[0]       = flux[1]    # padding bordo sinistro
                    flux[-1]      = flux[-2]   # padding bordo destro

                # Se flux > 0.15, riduciamo lo smoothing per catturare attacchi netti/transizioni rapide
                smoothed_labels = np.where(flux > 0.15, smoothed_short, smoothed_standard)
            else:
                smoothed_labels = median_filter(
                    raw_labels.astype(np.float64),
                    size=self.cfg.smooth_window,
                    mode="nearest",
                ).astype(np.int32)
        else:
            smoothed_labels = raw_labels.astype(np.int32)

        # Confidenza smoothed — boolean masking O(1) in luogo della list comprehension O(n).
        # smoothed_labels >= 0: True dove c'è un accordo valido, False per NO_CHORD (-1).
        smoothed_confidence = np.where(
            smoothed_labels >= 0, best_confidence, 0.0
        ).astype(np.float64)

        # ── Step 4: Run-length encoding → ChordEvent ──────────────────────
        events = self._labels_to_events(smoothed_labels, smoothed_confidence, times)

        # ── Step 5: Filtraggio durata minima ──────────────────────────────
        events = self._filter_short_events(events)

        # ── Step 6: Stima tonalità ────────────────────────────────────────
        mean_chroma = chroma.mean(axis=1)  # [12]
        estimated_key = self._estimate_key(mean_chroma)

        # ── Logging riepilogo ─────────────────────────────────────────────
        unique_chords = {e.chord_label for e in events if e.chord_label != NO_CHORD_LABEL}
        logger.info(
            "✓ Riconoscimento completato: %d eventi  tonalità: %s  accordi: {%s}",
            len(events),
            estimated_key,
            ", ".join(sorted(unique_chords)),
        )

        return ChordTimeline(
            bpm=bpm,
            estimated_key=estimated_key,
            events=events,
        )

    # ── Helpers interni ────────────────────────────────────────────────────

    def _labels_to_events(
        self,
        labels:      np.ndarray,  # [n_frames] int32, -1=NO_CHORD
        confidences: np.ndarray,  # [n_frames] float64
        times:       np.ndarray,  # [n_frames] float32
    ) -> list[ChordEvent]:
        """
        Converte la sequenza di etichette frame in ChordEvent tramite
        run-length encoding: frame consecutivi con la stessa etichetta
        vengono aggregati in un unico evento.

        Args:
            labels:      Indice template per frame (-1 = NO_CHORD).
            confidences: Confidenza per frame.
            times:       Timestamp del centro di ogni frame in secondi.

        Returns:
            Lista ordinata di ChordEvent con start_time e end_time.
        """
        if len(labels) == 0:
            return []

        events: list[ChordEvent] = []
        hop_sec = float(times[1] - times[0]) if len(times) > 1 else 0.025

        current_label = labels[0]
        current_start = float(times[0])
        current_confs: list[float] = [float(confidences[0])]

        for i in range(1, len(labels)):
            if labels[i] == current_label:
                current_confs.append(float(confidences[i]))
            else:
                # Chiudi l'evento corrente
                event = self._make_event(
                    label=current_label,
                    start=current_start,
                    end=float(times[i]),      # start del prossimo frame = fine di questo
                    conf=float(np.mean(current_confs)),
                )
                if event and (self.cfg.include_no_chord or event.chord_label != NO_CHORD_LABEL):
                    events.append(event)

                # Apri il nuovo evento
                current_label = labels[i]
                current_start = float(times[i])
                current_confs = [float(confidences[i])]

        # Chiudi l'ultimo segmento (end = ultimo timestamp + un hop)
        last_event = self._make_event(
            label=current_label,
            start=current_start,
            end=float(times[-1]) + hop_sec,
            conf=float(np.mean(current_confs)),
        )
        if last_event and (self.cfg.include_no_chord or last_event.chord_label != NO_CHORD_LABEL):
            events.append(last_event)

        return events

    def _make_event(
        self, label: int, start: float, end: float, conf: float
    ) -> Optional[ChordEvent]:
        """Crea un ChordEvent da un indice template e un intervallo temporale."""
        if end <= start:
            return None
        chord_label = NO_CHORD_LABEL if label < 0 else self.chord_labels[int(label)]
        return ChordEvent(
            start_time=round(start, 4),
            end_time=round(end, 4),
            chord_label=chord_label,
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
        )

    def _filter_short_events(self, events: list[ChordEvent]) -> list[ChordEvent]:
        """
        Rimuove eventi più corti di min_chord_duration.

        Gli accordi brevissimi (< 0.5s) sono tipicamente artefatti di
        transizione tra un accordo e il successivo, non accordi reali.
        Vengono silenziati ma NON uniti al precedente per mantenere la
        pulizia della timeline.
        """
        min_dur = self.cfg.min_chord_duration
        filtered = [e for e in events if e.duration >= min_dur]

        removed = len(events) - len(filtered)
        if removed > 0:
            logger.debug(
                "Rimossi %d accordi brevi (< %.2fs)", removed, min_dur
            )
        return filtered

    def _estimate_key(self, mean_chroma: np.ndarray) -> str:
        """
        Stima la tonalità del brano con l'algoritmo Krumhansl-Schmuckler.

        Calcola la correlazione di Pearson tra il profilo chroma medio
        (vettore di 12 energie pitch-class accumulate sull'intero brano)
        e ciascuno dei 24 profili tonali (12 maj + 12 min) ruotati.

        La rotazione di k posizioni simula la trasposizione del profilo
        nella tonalità con root k (es. rotazione 7 → tonalità G).

        Returns:
            Stringa tonalità (es. "Am", "G", "F#m") o "?" se non determinabile.
        """
        if mean_chroma.sum() < 1e-8:
            return "?"

        best_key  = "?"
        best_corr = -np.inf

        for root in range(12):
            # Profilo Maggiore ruotato al root
            rotated_major = np.roll(_KK_MAJOR_PROFILE, root)
            corr_major, _ = pearsonr(mean_chroma, rotated_major)
            if corr_major > best_corr:
                best_corr = corr_major
                best_key  = NOTE_NAMES[root]

            # Profilo Minore ruotato al root
            rotated_minor = np.roll(_KK_MINOR_PROFILE, root)
            corr_minor, _ = pearsonr(mean_chroma, rotated_minor)
            if corr_minor > best_corr:
                best_corr = corr_minor
                best_key  = f"{NOTE_NAMES[root]}m"

        logger.debug(
            "Tonalità stimata: %s  (Pearson=%.3f)", best_key, best_corr
        )
        return best_key

    # ── Proprietà di diagnostica ──────────────────────────────────────────

    def get_template_matrix(self) -> np.ndarray:
        """Restituisce la matrice template [24, 12] per ispezione e test."""
        return self.template_matrix.copy()

    def get_chord_labels(self) -> list[str]:
        """Restituisce la lista delle 24 etichette accordo."""
        return self.chord_labels.copy()


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def recognize_chords(
    chroma_result: ChromaResult,
    bpm: float = 120.0,
    template_sigma: float = 0.8,
    min_chord_duration: float = config.CHORD_MIN_DURATION,
    smooth_window: int = config.CHORD_SMOOTH_WINDOW,
    vocab_mode: str = config.CHORD_VOCAB_MODE,
    beat_times: Optional[np.ndarray] = None,
    downbeat_times: Optional[np.ndarray] = None,
    use_extended_viterbi: bool = True,
) -> ChordTimeline:
    """
    Entry point semplificato per il riconoscimento accordi (v2.0).

    Se `use_extended_viterbi=True` (default in v2.0), utilizza `BTCChordRecognizer`
    con vocabolario esteso (170+ accordi, slash chords), prior tonale Krumhansl-Kessler
    e decodifica di Viterbi sincronizzata ai beat/downbeat, applicando `vocab_mode`
    ("full" o "simplified").
    """
    if use_extended_viterbi:
        from ghepensai.chord_detector.btc_recognizer import (
            BTCChordRecognizer,
            BTCRecognizerConfig,
        )
        btc_cfg = BTCRecognizerConfig(
            template_sigma=min(template_sigma, 0.70),
            min_chord_duration=min_chord_duration,
            vocab_mode=vocab_mode,
        )
        return BTCChordRecognizer(btc_cfg).recognize(
            chroma_result,
            bpm=bpm,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
        )

    cfg = RecognizerConfig(
        template_sigma=template_sigma,
        min_chord_duration=min_chord_duration,
        smooth_window=smooth_window,
    )
    return ChordRecognizer(cfg).recognize(chroma_result, bpm=bpm)

