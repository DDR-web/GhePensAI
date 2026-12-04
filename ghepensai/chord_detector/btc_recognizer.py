"""
GhePensAI — Fase 2: BTC / Extended Key-Aware Viterbi Chord Recognizer (v2.0)
=============================================================================
Sostituisce/affianca il template matching statico a 24 accordi con:
  1. Vocabolario Esteso (170+ accordi):
     - 12 tonalità × 10 qualità armoniche (120 accordi base):
       `maj`, `m`, `7`, `maj7`, `m7`, `sus4`, `sus2`, `dim`, `aug`, `add9`
     - Risoluzione dinamica degli Slash Chords (`/basso`, es. `D/F#`, `C/G`, `Am/G`)
       tramite analisi dedicata del `bass_chroma` separato (60+ inversioni).
  2. Prior Armonico Tonale (Key-Aware Diatonic Prior):
     - Stima la tonalità del brano (Krumhansl-Schmuckler pesato) e favorisce
       gli accordi diatonici e le dominanti secondarie della tonalità,
       eliminando i falsi positivi cromatici (es. `G#` o `F#` spurio su un giro in `Am`).
  3. Decodifica di Viterbi Beat-Synchronized:
     - Modella le probabilità di transizione tra accordi nel tempo.
     - I cambi di accordo sono incoraggiati in corrispondenza dei `beat_times`
       e soprattutto dei `downbeat_times` (inizi battuta da `Beat This!`),
       eliminando il flickering infra-battuta.
  4. Switch Vocabolario ("full" vs "simplified"):
     - `simplify_chord_label(label, mode)` permette di passare istantaneamente
       dagli accordi ricchi (`Fmaj7`, `Am7`, `Dsus4`, `G/B`) alle triadi base
       (`F`, `Am`, `D`, `G`) senza dover rielaborare l'audio.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import pearsonr

from ghepensai import config
from ghepensai.chord_detector.chroma import ChromaResult
from ghepensai.models import ChordEvent, ChordTimeline

logger = logging.getLogger(__name__)

NOTE_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)
NO_CHORD_LABEL = "N"

# Profili Krumhansl-Kessler (1982)
_KK_MAJOR_PROFILE = np.array([
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
    2.52, 5.19, 2.39, 3.66, 2.29, 2.88
], dtype=np.float64)

_KK_MINOR_PROFILE = np.array([
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
    2.54, 4.75, 3.98, 2.69, 3.34, 3.17
], dtype=np.float64)


# Definizioni delle 10 qualità armoniche per ogni root:
# (suffisso, [(semitono_dal_root, peso_relativo)], prior_bias)
# Il prior_bias leggermente negativo per quadriadi/sospesi evita che una triade
# pura venga etichettata come maj7/add9/sus per semplice rumore sugli armonici.
CHORD_QUALITY_SPECS: list[tuple[str, list[tuple[int, float]], float]] = [
    ("",     [(0, 1.00), (4, 0.90), (7, 0.85)],               0.00),   # Maggiore
    ("m",    [(0, 1.00), (3, 0.90), (7, 0.85)],               0.00),   # Minore
    ("7",    [(0, 1.00), (4, 0.85), (7, 0.75), (10, 0.80)],  -0.040),  # Dominante 7
    ("maj7", [(0, 1.00), (4, 0.85), (7, 0.75), (11, 0.80)],  -0.040),  # Settima maggiore
    ("m7",   [(0, 1.00), (3, 0.85), (7, 0.75), (10, 0.80)],  -0.040),  # Minore 7
    ("sus4", [(0, 1.00), (5, 0.95), (7, 0.85)],              -0.065),  # Sospeso 4
    ("sus2", [(0, 1.00), (2, 0.95), (7, 0.85)],              -0.065),  # Sospeso 2
    ("dim",  [(0, 1.00), (3, 0.90), (6, 0.90)],              -0.060),  # Diminuito
    ("aug",  [(0, 1.00), (4, 0.90), (8, 0.90)],              -0.065),  # Aumentato
    ("add9", [(0, 1.00), (2, 0.75), (4, 0.85), (7, 0.80)],   -0.060),  # Add9
]


def simplify_chord_label(label: str, mode: str = "full") -> str:
    """
    Converte un'etichetta accordo in base alla modalità scelta dall'utente:
      - `mode="full"`: mantiene l'accordo completo (es. `Fmaj7`, `Am7`, `Gsus4`, `D/F#`).
      - `mode="simplified"`: semplifica alle triadi maggiori/minori (es. `F`, `Am`, `G`, `D`).
    """
    if not label or label == NO_CHORD_LABEL or mode == "full":
        return label

    # Rimuovi eventuale slash bass (es. D/F# -> D, Am/G -> Am)
    base = label.split("/")[0].strip()

    # Estrai root (es. C, C#, Bb) + qualità
    m = re.match(r"^([A-G][#b]?)(.*)$", base)
    if not m:
        return base

    root, qual = m.group(1), m.group(2)
    if qual in ("m", "min", "m7", "m9", "m6", "dim", "dim7", "m7b5"):
        return f"{root}m"
    # Tutte le altre qualità (maj7, 7, sus4, sus2, add9, aug, "") -> Maggiore
    return root


def build_extended_templates(
    sigma: float = 0.65,
) -> tuple[np.ndarray, list[str], np.ndarray, list[int], list[str]]:
    """
    Costruisce i 120 template armonici estesi (12 root × 10 qualità).

    Returns:
        - templates: [120, 12] float64 normalizzati L2
        - labels: lista di 120 etichette (es. 'C', 'Cm', 'C7', 'Cmaj7', ...)
        - prior_biases: [120] float64 bias di complessità per ciascun template
        - roots: lista di 120 indici pitch-class [0..11]
        - qualities: lista di 120 suffissi qualità
    """
    templates: list[np.ndarray] = []
    labels: list[str] = []
    biases: list[float] = []
    roots: list[int] = []
    qualities: list[str] = []

    for qual_suffix, intervals, bias in CHORD_QUALITY_SPECS:
        for root in range(12):
            vec = np.zeros(12, dtype=np.float64)
            for semitone_offset, weight in intervals:
                center = (root + semitone_offset) % 12
                for j in range(12):
                    dist = min(abs(j - center), 12 - abs(j - center))
                    vec[j] += weight * np.exp(-0.5 * (dist / sigma) ** 2)
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                vec /= norm
            templates.append(vec)
            labels.append(f"{NOTE_NAMES[root]}{qual_suffix}")
            biases.append(bias)
            roots.append(root)
            qualities.append(qual_suffix)

    return (
        np.array(templates, dtype=np.float64),
        labels,
        np.array(biases, dtype=np.float64),
        roots,
        qualities,
    )


@dataclass
class BTCRecognizerConfig:
    """Configurazione per BTCChordRecognizer (v2.0)."""
    template_sigma: float = 0.65
    min_chord_duration: float = config.CHORD_MIN_DURATION
    no_chord_threshold: float = 0.28
    include_no_chord: bool = False
    minor_penalty_alpha: float = 0.45
    key_prior_weight: float = 0.065
    viterbi_self_transition: float = 0.94
    viterbi_beat_transition_discount: float = 0.45
    viterbi_downbeat_transition_discount: float = 0.20
    enable_slash_chords: bool = True
    slash_bass_threshold: float = 0.52
    vocab_mode: str = config.CHORD_VOCAB_MODE  # "full" oppure "simplified"


class BTCChordRecognizer:
    """
    Riconoscitore armonico avanzato v2.0 con vocabolario a 170+ accordi,
    Key-Aware Prior, Beat-Synchronized Viterbi Decoding e supporto Slash Chords.
    """

    def __init__(self, cfg: Optional[BTCRecognizerConfig] = None) -> None:
        self.cfg = cfg or BTCRecognizerConfig()
        (
            self.template_matrix,
            self.chord_labels,
            self.prior_biases,
            self.chord_roots,
            self.chord_qualities,
        ) = build_extended_templates(sigma=self.cfg.template_sigma)

    def recognize(
        self,
        chroma_result: ChromaResult,
        bpm: float = 120.0,
        beat_times: Optional[np.ndarray] = None,
        downbeat_times: Optional[np.ndarray] = None,
    ) -> ChordTimeline:
        """
        Riconosce la sequenza di accordi usando Key-Aware Viterbi e Beat Snapping.
        """
        chroma = chroma_result.chroma.astype(np.float64)   # [12, n_frames]
        times = chroma_result.frame_times                   # [n_frames]
        n_frames = chroma_result.n_frames

        if n_frames == 0:
            return ChordTimeline(bpm=bpm, estimated_key="?", events=[])

        # ── Step 1: Stima della Tonalità (Key Estimation) ─────────────────
        mean_chroma = chroma.mean(axis=1)
        estimated_key, key_root, key_is_minor = self._estimate_key_detailed(mean_chroma)

        # ── Step 2: Emission Matrix [n_frames, 120] ───────────────────────
        sim_matrix = (chroma.T @ self.template_matrix.T) + self.prior_biases[None, :]

        # Penalizzazione Asimmetrica Terza Minore/Maggiore per tutti i template con 3a
        _roots = np.arange(12)
        _M3_bins = (_roots + 4) % 12
        _m3_bins = (_roots + 3) % 12
        _excess_maj = np.maximum(0.0, chroma[_M3_bins, :] - chroma[_m3_bins, :])  # [12, n_frames]
        _excess_min = np.maximum(0.0, chroma[_m3_bins, :] - chroma[_M3_bins, :])  # [12, n_frames]

        for idx, (root, qual) in enumerate(zip(self.chord_roots, self.chord_qualities)):
            if qual in ("m", "m7", "dim"):
                sim_matrix[:, idx] -= self.cfg.minor_penalty_alpha * _excess_maj[root, :]
            elif qual in ("", "7", "maj7", "aug", "add9"):
                sim_matrix[:, idx] -= (self.cfg.minor_penalty_alpha * 0.7) * _excess_min[root, :]

        # ── Step 3: Key-Aware Harmonic Prior ──────────────────────────────
        if estimated_key != "?" and self.cfg.key_prior_weight > 0:
            key_bonuses = self._compute_diatonic_bonuses(key_root, key_is_minor)
            sim_matrix += key_bonuses[None, :]

        # ── Step 4: Rilevamento frame NO_CHORD (silenzio) ─────────────────
        max_sim_per_frame = np.max(sim_matrix, axis=1)
        is_silent_frame = max_sim_per_frame < self.cfg.no_chord_threshold

        # ── Step 5: Decodifica di Viterbi Beat-Synchronized ───────────────
        decoded_indices = self._viterbi_decode(
            sim_matrix=sim_matrix,
            times=times,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
        )
        decoded_conf = np.clip(
            sim_matrix[np.arange(n_frames), decoded_indices], 0.0, 1.0
        )
        decoded_indices = np.where(is_silent_frame, -1, decoded_indices)
        decoded_conf = np.where(is_silent_frame, 0.0, decoded_conf)

        # ── Step 6: Run-Length Encoding + Slash Chords + Vocab Mode ───────
        events = self._build_events(
            indices=decoded_indices,
            confidences=decoded_conf,
            times=times,
            bass_chroma=chroma_result.bass_chroma,
        )

        # ── Step 7: Snap ai Beat/Downbeat e filtro durata minima ──────────
        events = self._filter_and_merge_short_events(events)
        if beat_times is not None and len(beat_times) > 0:
            snap_tol = max(0.03, float(getattr(config, "SNAP_TOLERANCE_MS", 140)) / 1000.0)
            events = self._snap_events_to_beats(
                events, beat_times, downbeat_times, snap_tolerance=snap_tol
            )

        b_list = [round(float(t), 3) for t in beat_times] if beat_times is not None else []
        db_list = [round(float(t), 3) for t in downbeat_times] if downbeat_times is not None else []

        return ChordTimeline(
            bpm=bpm,
            estimated_key=estimated_key,
            events=events,
            beat_times=b_list,
            downbeat_times=db_list,
        )

    def _estimate_key_detailed(self, mean_chroma: np.ndarray) -> tuple[str, int, bool]:
        if mean_chroma.sum() < 1e-8:
            return "?", 0, False

        best_key = "?"
        best_root = 0
        best_is_minor = False
        best_corr = -np.inf

        for root in range(12):
            corr_maj, _ = pearsonr(mean_chroma, np.roll(_KK_MAJOR_PROFILE, root))
            if corr_maj > best_corr:
                best_corr = corr_maj
                best_key = NOTE_NAMES[root]
                best_root = root
                best_is_minor = False

            corr_min, _ = pearsonr(mean_chroma, np.roll(_KK_MINOR_PROFILE, root))
            if corr_min > best_corr:
                best_corr = corr_min
                best_key = f"{NOTE_NAMES[root]}m"
                best_root = root
                best_is_minor = True

        return best_key, best_root, best_is_minor

    def _compute_diatonic_bonuses(self, key_root: int, is_minor: bool) -> np.ndarray:
        """
        Calcola un bonus armonico per gli accordi diatonici della tonalità stimata.
        Ad esempio, in La Minore (Am) / Do Maggiore (C):
          - Diatonici primari: C, Dm, Em, F, G, Am (+ relative 7/maj7/m7/sus)
          - Dominante armonica in minore: E, E7
        """
        rel_major_root = (key_root + 3) % 12 if is_minor else key_root
        # Gradi della scala maggiore relativa:
        # I (0): maj/maj7, ii (2): m/m7, iii (4): m/m7, IV (5): maj/maj7, V (7): maj/7, vi (9): m/m7, vii° (11): dim
        diatonic_map: dict[int, set[str]] = {
            (rel_major_root + 0) % 12: {"", "maj7", "add9", "sus4", "sus2"},
            (rel_major_root + 2) % 12: {"m", "m7", "sus4", "sus2"},
            (rel_major_root + 4) % 12: {"m", "m7", "", "7"},  # include III7 (dominante di vi, es. E/E7 in Am)
            (rel_major_root + 5) % 12: {"", "maj7", "add9", "m"},
            (rel_major_root + 7) % 12: {"", "7", "sus4", "sus2", "add9"},
            (rel_major_root + 9) % 12: {"m", "m7", "sus4", "sus2"},
            (rel_major_root + 11) % 12: {"dim"},
        }

        bonuses = np.zeros(len(self.chord_labels), dtype=np.float64)
        w = self.cfg.key_prior_weight
        for idx, (root, qual) in enumerate(zip(self.chord_roots, self.chord_qualities)):
            if root in diatonic_map:
                if qual in diatonic_map[root]:
                    bonuses[idx] = w
                else:
                    bonuses[idx] = w * 0.25  # root diatonico ma qualità secondaria
            else:
                bonuses[idx] = -w * 0.35     # accordo fuori tonalità (penalità anti-rumore)
        return bonuses

    def _viterbi_decode(
        self,
        sim_matrix: np.ndarray,
        times: np.ndarray,
        beat_times: Optional[np.ndarray],
        downbeat_times: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Decodifica di Viterbi vettorializzata O(T × K) con penalità di cambio
        modulata dalla griglia ritmica (beat e downbeat).
        """
        n_frames, n_states = sim_matrix.shape
        base_penalty = 0.22  # costo di cambio accordo fra due frame normali

        # Costruiamo il vettore dei costi di transizione per ogni frame t
        change_penalties = np.full(n_frames, base_penalty, dtype=np.float64)

        if beat_times is not None and len(beat_times) > 0:
            beat_frames = np.searchsorted(times, beat_times)
            beat_frames = np.clip(beat_frames, 0, n_frames - 1)
            for bf in beat_frames:
                lo = max(0, bf - 1)
                hi = min(n_frames, bf + 2)
                change_penalties[lo:hi] = base_penalty * self.cfg.viterbi_beat_transition_discount

        if downbeat_times is not None and len(downbeat_times) > 0:
            db_frames = np.searchsorted(times, downbeat_times)
            db_frames = np.clip(db_frames, 0, n_frames - 1)
            for dbf in db_frames:
                lo = max(0, dbf - 1)
                hi = min(n_frames, dbf + 2)
                change_penalties[lo:hi] = base_penalty * self.cfg.viterbi_downbeat_transition_discount

        backpointers = np.zeros((n_frames, n_states), dtype=np.int32)
        viterbi = sim_matrix[0].copy()

        for t in range(1, n_frames):
            pen = change_penalties[t]
            # Per ogni stato j: max(viterbi[j], max_{i != j}(viterbi[i] - pen))
            best_prev_state = int(np.argmax(viterbi))
            best_prev_score = viterbi[best_prev_state] - pen

            stay_scores = viterbi
            switch_moved = stay_scores < best_prev_score
            backpointers[t] = np.where(switch_moved, best_prev_state, np.arange(n_states))
            viterbi = sim_matrix[t] + np.where(switch_moved, best_prev_score, stay_scores)

        # Backtracking
        path = np.zeros(n_frames, dtype=np.int32)
        path[-1] = int(np.argmax(viterbi))
        for t in range(n_frames - 1, 0, -1):
            path[t - 1] = backpointers[t, path[t]]

        return path

    def _build_events(
        self,
        indices: np.ndarray,
        confidences: np.ndarray,
        times: np.ndarray,
        bass_chroma: Optional[np.ndarray],
    ) -> list[ChordEvent]:
        if len(indices) == 0:
            return []

        events: list[ChordEvent] = []
        hop_sec = float(times[1] - times[0]) if len(times) > 1 else 0.0116

        start_idx = 0
        for i in range(1, len(indices) + 1):
            if i == len(indices) or indices[i] != indices[start_idx]:
                state = int(indices[start_idx])
                t_start = float(times[start_idx])
                t_end = float(times[i]) if i < len(indices) else float(times[-1]) + hop_sec
                conf = float(np.mean(confidences[start_idx:i]))

                if state < 0:
                    label = NO_CHORD_LABEL
                else:
                    label = self.chord_labels[state]
                    # Controllo Slash Chord (/bass) se abilitato e se siamo in modalità "full"
                    if (
                        self.cfg.enable_slash_chords
                        and self.cfg.vocab_mode == "full"
                        and bass_chroma is not None
                        and (t_end - t_start) >= 0.8
                    ):
                        label = self._maybe_add_slash_bass(
                            base_label=label,
                            chord_root=self.chord_roots[state],
                            chord_qual=self.chord_qualities[state],
                            bass_slice=bass_chroma[:, start_idx:i],
                        )
                    label = simplify_chord_label(label, mode=self.cfg.vocab_mode)

                if t_end > t_start and (self.cfg.include_no_chord or label != NO_CHORD_LABEL):
                    events.append(
                        ChordEvent(
                            start_time=round(t_start, 4),
                            end_time=round(t_end, 4),
                            chord_label=label,
                            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
                        )
                    )
                start_idx = i

        return events

    def _maybe_add_slash_bass(
        self,
        base_label: str,
        chord_root: int,
        chord_qual: str,
        bass_slice: np.ndarray,
    ) -> str:
        """
        Determina se il basso sta suonando stabilmente un primo o terzo rivolto
        (terza o settima al basso, es. D/F#, C/E, Am/G) diverso dalla fondamentale.
        Esclude la quinta giusta (interval=7) per non etichettare il normale
        accompagnamento alternato fondamentale-quinta del basso rock/pop come slash chord.
        """
        if bass_slice.shape[1] == 0:
            return base_label
        mean_bass = bass_slice.mean(axis=1)
        norm = np.linalg.norm(mean_bass)
        if norm < 1e-4:
            return base_label
        mean_bass = mean_bass / norm

        bass_note = int(np.argmax(mean_bass))
        bass_strength = float(mean_bass[bass_note])
        root_strength = float(mean_bass[chord_root])

        if (
            bass_note != chord_root
            and bass_strength >= self.cfg.slash_bass_threshold
            and bass_strength > root_strength * 2.0
        ):
            interval = (bass_note - chord_root) % 12
            if interval in {3, 4, 10}:
                return f"{base_label}/{NOTE_NAMES[bass_note]}"
            # Per la quinta al basso (secondo rivolto, es. C/G), richiedi assenza totale
            # della fondamentale nel basso (pedale/rivolto puro), evitando di etichettare
            # il normale basso rock alternato root-5th (es. Am -> E) come Am/E.
            if interval == 7 and root_strength < 0.02 and bass_strength >= 0.80:
                return f"{base_label}/{NOTE_NAMES[bass_note]}"
        return base_label

    def _filter_and_merge_short_events(self, events: list[ChordEvent]) -> list[ChordEvent]:
        """Filtra accordi troppo brevi e unisce eventi adiacenti con la stessa etichetta."""
        min_dur = self.cfg.min_chord_duration
        filtered = [e for e in events if e.duration >= min_dur]
        if not filtered:
            return []

        merged: list[ChordEvent] = [filtered[0]]
        for ev in filtered[1:]:
            prev = merged[-1]
            if ev.chord_label == prev.chord_label and (ev.start_time - prev.end_time) < 0.35:
                merged[-1] = ChordEvent(
                    start_time=prev.start_time,
                    end_time=ev.end_time,
                    chord_label=prev.chord_label,
                    confidence=round((prev.confidence + ev.confidence) / 2.0, 4),
                )
            else:
                merged.append(ev)
        return merged

    @staticmethod
    def _snap_events_to_beats(
        events: list[ChordEvent],
        beat_times: np.ndarray,
        downbeat_times: Optional[np.ndarray] = None,
        snap_tolerance: float = 0.14,
    ) -> list[ChordEvent]:
        """
        Aggancia l'inizio e la fine degli accordi al beat o downbeat più vicino
        se cade entro `snap_tolerance` secondi (140ms).
        """
        if not events or len(beat_times) == 0:
            return events

        snapped: list[ChordEvent] = []
        for idx, ev in enumerate(events):
            new_start = ev.start_time
            new_end = ev.end_time

            # Priorità assoluta di snap al downbeat (inizio battuta)
            if downbeat_times is not None and len(downbeat_times) > 0:
                db_dists = np.abs(downbeat_times - new_start)
                min_db_idx = int(np.argmin(db_dists))
                if db_dists[min_db_idx] <= snap_tolerance * 1.25:
                    new_start = float(downbeat_times[min_db_idx])
                else:
                    b_dists = np.abs(beat_times - new_start)
                    min_b_idx = int(np.argmin(b_dists))
                    if b_dists[min_b_idx] <= snap_tolerance:
                        new_start = float(beat_times[min_b_idx])
            else:
                b_dists = np.abs(beat_times - new_start)
                min_b_idx = int(np.argmin(b_dists))
                if b_dists[min_b_idx] <= snap_tolerance:
                    new_start = float(beat_times[min_b_idx])

            if new_end <= new_start + 0.05:
                new_end = ev.end_time
            if new_end > new_start:
                snapped.append(
                    ChordEvent(
                        start_time=round(new_start, 4),
                        end_time=round(new_end, 4),
                        chord_label=ev.chord_label,
                        confidence=ev.confidence,
                    )
                )
        return snapped
