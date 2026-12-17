"""
GhePensAI — Fase 4: Chord-Text Aligner
=========================================
Responsabilità:
  - Raggruppare i WordEvent in linee testuali in base a soglie di pausa
    temporale e lunghezza massima (Word Grouping).
  - Rilevare automaticamente le sezioni strumentali (pause prolungate in cui
    la timeline degli accordi avanza ma Whisper non produce parole) e
    inserirle come linee "[Strumentale]" o "[Assolo]" per mantenere la
    sincronizzazione temporale del brano intatta.
  - Per ogni linea testuale, trovare i ChordEvent sovrapposti tramite
    Interval Overlap e computare la posizione di carattere di ciascun
    cambio accordo rispetto al testo della linea.
  - Gestire il caso limite dei passaggi armonici veloci (più accordi durante
    una singola parola) tramite stima dell'offset sub-parola proporzionale
    alla frazione temporale del cambio (Edge Case 2).
  - Deduplicare le posizioni accordo che si sovrapporrebbero visivamente.

Edge Cases implementati:
  ┌──────────────────────────────┬────────────────────────────────────────────┐
  │ EC-1: Sezioni strumentali   │ Gap ≥ min_instrumental_gap senza parole:   │
  │       prolungate            │ → inserisce _LineSegment(is_instrumental)  │
  │                             │ con label "[Assolo]" se gap ≥ 8s,          │
  │                             │ "[Strumentale]" altrimenti.                │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ EC-2: Accordi multipli      │ Più cambi accordo durante una parola lunga:│
  │       su stessa parola      │ rel = (t_chord − w.start)/(w.end − w.start)│
  │                             │ sub_offset = int(rel × len(word.text))     │
  │                             │ → posizione dentro la parola.              │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ EC-3: Trascrizione vuota    │ transcript.words == [] → l'intera durata  │
  │       (brano strumentale)   │ viene convertita in una singola sezione   │
  │                             │ "[Strumentale]".                           │
  ├──────────────────────────────┼────────────────────────────────────────────┤
  │ EC-4: EOF Outro guard       │ Se chord timeline supera l'ultimo verso   │
  │       (v1.6.6)              │ di ≥ min_instrumental_gap, inserisce un    │
  │                             │ blocco [Instrumental / Outro] esplicito.  │
  └──────────────────────────────┴────────────────────────────────────────────┘

Algoritmo di posizionamento del carattere:
  Data una linea con words [w₀, w₁, …, wₙ] e un ChordEvent che inizia a t_chord:

  1. Calcola char_offset_k = Σᵢ₌₀ᵏ⁻¹ (len(wᵢ.text) + 1)  [+1 = spazio]
  2. Per ogni word wₖ:
       • Se t_chord ≤ wₖ.start  → posizione = char_offset_k         [prima della parola]
       • Se wₖ.start < t_chord ≤ wₖ.end
           rel = (t_chord − wₖ.start) / (wₖ.end − wₖ.start)
           posizione = char_offset_k + ⌊rel × len(wₖ.text)⌋        [sub-word, EC-2]
       • Altrimenti → avanza a wₖ₊₁
  3. Se t_chord > fine di tutti i words → ultima posizione disponibile
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from ghepensai import config
from ghepensai.models import (
    AlignedChord,
    AlignedLine,
    ChordEvent,
    ChordTimeline,
    SongSheet,
    Transcript,
    WordEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Struttura interna: _LineSegment
# ---------------------------------------------------------------------------


@dataclass
class _LineSegment:
    """
    Raggruppamento interno di WordEvent in una linea pre-allineamento.

    Questa struttura è usata esclusivamente all'interno di ChordTextAligner
    e non viene mai esposta all'esterno. Viene poi convertita in AlignedLine.

    Attributes:
        words:               Lista di WordEvent nella linea (vuota se strumentale).
        start_time:          Inizio temporale della linea (secondi).
        end_time:            Fine temporale della linea (secondi).
        is_instrumental:     True se la linea è una sezione senza vocale.
        instrumental_label:  Etichetta testuale ("[Strumentale]", "[Assolo]").
    """
    words:               list[WordEvent]
    start_time:          float
    end_time:            float
    is_instrumental:     bool  = False
    instrumental_label:  str   = "[Strumentale]"

    @property
    def text(self) -> str:
        """Testo da visualizzare: parole unite o label strumentale."""
        if self.is_instrumental:
            return self.instrumental_label
        return " ".join(w.text for w in self.words) if self.words else ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------


@dataclass
class AlignerConfig:
    """
    Parametri di configurazione per ChordTextAligner.

    Attributes:
        gap_threshold:           Pausa (s) tra parole che separa due linee.
        max_chars_per_line:      Massimo numero di caratteri per linea testuale.
        min_overlap_ratio:       Overlap minimo [0,1] tra un ChordEvent e una
                                 linea per considerare l'accordo "attivo" su di essa.
        min_instrumental_gap:    Gap senza parole (s) oltre cui inserire una
                                 linea strumentale. Gap più brevi = respiro normale.
        assolo_threshold:        Gap (s) oltre cui il label diventa "[Assolo]"
                                 anziché "[Strumentale]".
        chord_min_spacing_chars: Distanza minima in caratteri tra due accordi
                                 adiacenti nel rendering. Previene la sovrapposizione
                                 delle label nell'output Markdown.
    """
    gap_threshold:            float = config.LINE_GAP_THRESHOLD    # 0.8s
    max_chars_per_line:       int   = config.LINE_MAX_CHARS         # 60
    min_overlap_ratio:        float = config.CHORD_OVERLAP_RATIO    # 0.10
    min_instrumental_gap:     float = config.MIN_INSTRUMENTAL_GAP
    assolo_threshold:         float = 16.0
    chord_min_spacing_chars:  int   = 3
    beat_quantize:            bool  = True                          # SNAP alla griglia metrica
    beat_snap_ms:             float = config.SNAP_TOLERANCE_MS / 1000.0  # tolleranza in secondi
    snap_tolerance_ms:        Optional[float] = None                # override in millisecondi (es. 140)
    max_line_gap_seconds:     float = config.LINE_MAX_GAP_SECONDS   # hard-break su silenzio lungo (v1.6.6)
    lead_in_window:           float = config.CHORD_LEAD_IN_WINDOW   # anticipo accordo sul battere (v2.0)

    def __post_init__(self) -> None:
        if self.snap_tolerance_ms is not None:
            self.beat_snap_ms = max(0.02, float(self.snap_tolerance_ms) / 1000.0)


# ---------------------------------------------------------------------------
# ChordTextAligner
# ---------------------------------------------------------------------------


def _italian_anchors(text: str) -> list[int]:
    """Stima gli attacchi sillabici, senza attribuire tempi acustici alle lettere."""
    word = text.lower()
    vowels = [i for i, c in enumerate(word) if c in "aeiouàèéìòóù"]
    if not vowels or not word.isalpha():
        return []
    starts = [0]
    for left, right in zip(vowels, vowels[1:]):
        cluster = word[left + 1:right]
        if not cluster:
            if word[left] not in "iu" and word[right] not in "iu":
                starts.append(right)
            continue
        # Le doppie si dividono, mentre br, tr, ch, gn, str ecc. restano uniti.
        onset = 1
        if cluster.endswith(("br","cr","dr","fr","gr","pr","tr","bl","cl","fl","gl","pl","gn","ch","gh")):
            onset = 2
        if len(cluster) > onset and cluster[-onset-1] == "s" and cluster[-onset] != "s":
            onset += 1
        starts.append(right - onset)
    return starts


class ChordTextAligner:
    """
    Allineatore testo-accordi con gestione dei quattro edge case principali
    e Lead-in Downbeat Chord Anchoring (v2.0).
    """

    def __init__(self, cfg: Optional[AlignerConfig] = None) -> None:
        self.cfg = cfg or AlignerConfig()

    # ── Metodo pubblico ────────────────────────────────────────────────────

    def align(
        self,
        chord_timeline: ChordTimeline,
        transcript:     Transcript,
        beat_times:     list[float] | None = None,
    ) -> list[AlignedLine]:
        """
        Esegue l'allineamento completo chord-text.
        """
        if beat_times is None and chord_timeline.beat_times:
            beat_times = chord_timeline.beat_times

        # ── Step 1: Word Grouping ─────────────────────────────────────────
        word_lines = self._group_words(transcript.words, raw_text=transcript.raw_text)

        # ── Step 2: Inserimento sezioni strumentali (EC-1 + EC-3) ─────────
        all_segments = self._insert_instrumental_gaps(word_lines, chord_timeline)

        # ── Step 3: Risoluzione proprietà univoca degli accordi sui confini ─
        # Ogni ChordEvent appartiene a UNA SOLA riga (evita di duplicare l'ultimo
        # accordo di una strofa come primo accordo del ritornello o dello strumentale).
        per_seg_events = self._resolve_segment_chords(all_segments, chord_timeline)

        # ── Step 4: Allineamento accordi per ogni segmento ────────────────
        aligned: list[AlignedLine] = []
        for seg_idx, (seg, seg_chords) in enumerate(zip(all_segments, per_seg_events)):
            aligned.append(
                self._align_segment(
                    seg,
                    chord_timeline,
                    beat_times,
                    line_index=seg_idx,
                    preselected_chords=seg_chords,
                    language=transcript.language,
                )
            )

        n_text  = sum(1 for s in all_segments if not s.is_instrumental)
        n_instr = sum(1 for s in all_segments if s.is_instrumental)
        logger.info(
            "✓ Allineamento: %d linee totali (%d testuali, %d strumentali)",
            len(aligned), n_text, n_instr,
        )
        return aligned

    # ── Step 1: Word Grouping ─────────────────────────────────────────────

    def _group_words(
        self,
        words: list[WordEvent],
        raw_text: str = "",
    ) -> list[_LineSegment]:
        if not words:
            return []

        # Se raw_text contiene ritorni a capo espliciti (es. testo ufficiale LRCLIB,
        # file .lrc/.txt o testo incollato dall'utente) e il numero di token coincide,
        # rispetta esattamente i versi poetici originali senza spezzarli a 55 caratteri.
        if raw_text and "\n" in raw_text:
            poetic_lines = [ln.split() for ln in raw_text.splitlines() if ln.strip()]
            total_poetic_tokens = sum(len(ln) for ln in poetic_lines)
            if len(poetic_lines) >= 2 and total_poetic_tokens == len(words):
                segments: list[_LineSegment] = []
                idx = 0
                for ln_tokens in poetic_lines:
                    n_tok = len(ln_tokens)
                    ln_words = words[idx : idx + n_tok]
                    idx += n_tok
                    if not ln_words:
                        continue
                    # Spezza solo se all'interno dello stesso verso c'è un silenzio strumentale lungo
                    sub_words: list[WordEvent] = [ln_words[0]]
                    for prev_w, curr_w in zip(ln_words, ln_words[1:]):
                        if (curr_w.start_time - prev_w.end_time) > self.cfg.max_line_gap_seconds:
                            segments.append(_LineSegment(
                                words=list(sub_words),
                                start_time=sub_words[0].start_time,
                                end_time=sub_words[-1].end_time,
                            ))
                            sub_words = [curr_w]
                        else:
                            sub_words.append(curr_w)
                    segments.append(_LineSegment(
                        words=list(sub_words),
                        start_time=sub_words[0].start_time,
                        end_time=sub_words[-1].end_time,
                    ))
                return segments

        lines:         list[_LineSegment] = []
        current_words: list[WordEvent]    = [words[0]]

        for prev, curr in zip(words, words[1:]):
            gap = curr.start_time - prev.end_time

            # 1. HARD SHORT-CIRCUIT: Pausa temporale assoluta su silenzio lungo
            if gap > self.cfg.max_line_gap_seconds:
                lines.append(_LineSegment(
                    words=list(current_words),
                    start_time=current_words[0].start_time,
                    end_time=current_words[-1].end_time,
                ))
                current_words = [curr]
                continue

            # 2. Soglia di pausa standard o superamento lunghezza massima caratteri
            acc_len = sum(len(w.text) + 1 for w in current_words) + len(curr.text)
            new_line = (
                gap > self.cfg.gap_threshold
                or acc_len > self.cfg.max_chars_per_line
            )
            if new_line:
                lines.append(_LineSegment(
                    words=list(current_words),
                    start_time=current_words[0].start_time,
                    end_time=current_words[-1].end_time,
                ))
                current_words = [curr]
            else:
                current_words.append(curr)

        # Chiudi l'ultima linea
        lines.append(_LineSegment(
            words=list(current_words),
            start_time=current_words[0].start_time,
            end_time=current_words[-1].end_time,
        ))
        return lines

    # ── Step 2: Inserimento sezioni strumentali ───────────────────────────

    def _insert_instrumental_gaps(
        self,
        word_lines:     list[_LineSegment],
        chord_timeline: ChordTimeline,
    ) -> list[_LineSegment]:
        if not chord_timeline.events:
            return word_lines

        song_start = chord_timeline.events[0].start_time
        song_end   = chord_timeline.events[-1].end_time

        # EC-3: nessun verso → tutto strumentale
        if not word_lines:
            logger.info("EC-3: trascrizione vuota — brano interamente strumentale.")
            return [_LineSegment(
                words=[],
                start_time=song_start,
                end_time=song_end,
                is_instrumental=True,
                instrumental_label="[Strumentale] __INSTRUMENTAL_ZONE__",
            )]

        result: list[_LineSegment] = []

        # Gap prima del primo verso (es. Intro strumentale)
        self._try_add_gap(
            result, song_start, word_lines[0].start_time, chord_timeline
        )

        # Linee testuali + gap intermedi
        for i, line in enumerate(word_lines):
            result.append(line)
            if i < len(word_lines) - 1:
                self._try_add_gap(
                    result,
                    line.end_time,
                    word_lines[i + 1].start_time,
                    chord_timeline,
                )

        # Gap dopo l'ultimo verso (es. Outro / coda strumentale - EOF Guard Matrix)
        last_word_time = word_lines[-1].end_time
        outro_gap = song_end - last_word_time
        if outro_gap >= self.cfg.min_instrumental_gap:
            label = "[Instrumental / Outro] __INSTRUMENTAL_ZONE__"
            logger.debug(
                "EC-4: Outro gap %.1fs [%.2f–%.2f] → %s (EOF guard hardened)",
                outro_gap, last_word_time, song_end, label,
            )
            result.append(_LineSegment(
                words=[],
                start_time=last_word_time,
                end_time=song_end,
                is_instrumental=True,
                instrumental_label=label,
            ))
        else:
            self._try_add_gap(
                result, last_word_time, song_end, chord_timeline
            )

        return result

    def _try_add_gap(
        self,
        result:         list[_LineSegment],
        gap_start:      float,
        gap_end:        float,
        chord_timeline: ChordTimeline,
    ) -> None:
        gap_dur = gap_end - gap_start
        if gap_dur < self.cfg.min_instrumental_gap:
            return

        chords_in_gap = [
            c for c in chord_timeline.events
            if c.start_time < gap_end and c.end_time > gap_start
        ]
        if not chords_in_gap:
            return

        base_label = "[Assolo]" if gap_dur >= self.cfg.assolo_threshold else "[Strumentale]"
        label = f"{base_label} __INSTRUMENTAL_ZONE__"

        logger.debug(
            "EC-1: gap strumentale %.1fs [%.2f–%.2f] → %s",
            gap_dur, gap_start, gap_end, label,
        )
        result.append(_LineSegment(
            words=[],
            start_time=gap_start,
            end_time=gap_end,
            is_instrumental=True,
            instrumental_label=label,
        ))


    # ── Step 3: Proprietà univoca degli accordi sui confini tra righe ─────

    def _resolve_segment_chords(
        self,
        segments:       list[_LineSegment],
        chord_timeline: ChordTimeline,
    ) -> list[list[ChordEvent]]:
        """
        Assegna ciascun `ChordEvent` a UNA SOLA riga (segmento), eliminando le
        duplicazioni tipiche sui confini tra strofa/ritornello o riga/strumentale
        (es. l'ultimo accordo di una strofa che ricompare come primo accordo del ritornello).

        Regola musicale:
          - Se un `ChordEvent` si sovrappone sia a `seg_a` sia a `seg_b`:
            * Se inizia negli ultimi `0.35s` di `seg_a` (o nell'ultimo 30% di `seg_a`
              quando `seg_a` ha già almeno un altro accordo) e risuona prevalentemente
              dentro `seg_b` → è un'anticipazione del battere di `seg_b` → assegnalo SOLO a `seg_b`.
            * Altrimenti è l'accordo che ha attaccato dentro `seg_a` e semplicemente
              risuona oltre la fine della riga → assegnalo SOLO a `seg_a`.
        """
        if not segments:
            return []

        id_map: dict[int, int] = {id(ev): idx for idx, ev in enumerate(chord_timeline.events)}
        raw_per_seg: list[list[ChordEvent]] = [
            self._find_overlapping_chords(seg, chord_timeline) for seg in segments
        ]
        if len(segments) <= 1:
            return raw_per_seg

        # Mappa ogni ChordEvent (per indice) ai segmenti candidati
        event_to_segs: dict[int, list[int]] = {}
        for s_idx, evs in enumerate(raw_per_seg):
            for ev in evs:
                ev_idx = id_map.get(id(ev))
                if ev_idx is not None:
                    event_to_segs.setdefault(ev_idx, []).append(s_idx)

        owner_of: dict[int, int] = {}
        for ev_idx, cand_segs in event_to_segs.items():
            if len(cand_segs) == 1:
                owner_of[ev_idx] = cand_segs[0]
                continue

            ev = chord_timeline.events[ev_idx]
            # Sceglie il segmento proprietario con regola di attacco/anticipazione
            chosen = cand_segs[0]
            for next_s in cand_segs[1:]:
                seg_a = segments[chosen]
                seg_b = segments[next_s]
                ov_a = max(0.0, min(ev.end_time, seg_a.end_time) - max(ev.start_time, seg_a.start_time))
                ov_b = max(0.0, min(ev.end_time, seg_b.end_time) - max(ev.start_time, seg_b.start_time))
                tail_in_a = seg_a.end_time - ev.start_time
                post_a = max(0.0, ev.end_time - seg_a.end_time)

                starts_near_tail_a = tail_in_a <= 0.35
                seg_a_has_other = len(raw_per_seg[chosen]) > 1
                late_in_a = (
                    seg_a_has_other
                    and seg_a.duration > 0
                    and ev.start_time >= seg_a.start_time + seg_a.duration * 0.65
                )

                # Anticipazione sul battere verso una nuova riga CANTATA (es. fine [Strumentale]/Ritornello -> Strofa):
                # nel rock/pop la chitarra attacca spesso 1-2 battiti (<= 1.15s) prima dell'ingresso vocale.
                # Non spostare mai un accordo da una riga cantata dentro uno [Strumentale].
                downbeat_lead_into_sung = (
                    not seg_b.is_instrumental
                    and seg_a_has_other
                    and 0.0 < tail_in_a <= 1.15
                    and ov_b >= 0.35
                    and (
                        (seg_a.is_instrumental and ov_b >= ov_a * 0.85)
                        or (ov_b >= ov_a)
                        or (post_a >= ov_a * 1.35)
                    )
                )

                if (
                    (starts_near_tail_a and ov_b >= ov_a)
                    or (late_in_a and ov_b > ov_a * 1.4)
                    or downbeat_lead_into_sung
                ):
                    chosen = next_s
                else:
                    # L'accordo ha attaccato in seg_a: non passarlo ai segmenti successivi
                    break
            owner_of[ev_idx] = chosen

        resolved: list[list[ChordEvent]] = []
        for s_idx, evs in enumerate(raw_per_seg):
            kept = [
                ev
                for ev in evs
                if owner_of.get(id_map.get(id(ev), -1), s_idx) == s_idx
            ]
            resolved.append(kept)

        # Passata 2 (Sustained Pedal Chord Reminder):
        # Se una riga CANTATA è rimasta completamente priva di accordi perché un singolo
        # accordo pedale lungo (es. riff palm-muted di 8 battute su A) era già stato
        # assegnato allo [Strumentale] o alla prima riga della strofa, ri-ancora l'accordo
        # sostenuto all'inizio della riga senza duplicare gli accordi di confine.
        for s_idx, seg in enumerate(segments):
            if seg.is_instrumental or resolved[s_idx] or not raw_per_seg[s_idx] or seg.duration <= 0:
                continue

            best_ev: Optional[ChordEvent] = None
            best_ov = 0.0
            for ev in raw_per_seg[s_idx]:
                ov = max(0.0, min(ev.end_time, seg.end_time) - max(ev.start_time, seg.start_time))
                if ov > best_ov:
                    best_ov = ov
                    best_ev = ev

            if best_ev is None:
                continue

            is_sustained_pedal = (
                (best_ov >= 0.60 and (best_ov / seg.duration) >= 0.45)
                or (best_ov >= 0.35 and (best_ov / seg.duration) >= 0.85)
            )
            if is_sustained_pedal:
                resolved[s_idx].append(
                    ChordEvent(
                        start_time=round(max(best_ev.start_time, seg.start_time), 4),
                        end_time=best_ev.end_time,
                        chord_label=best_ev.chord_label,
                        confidence=best_ev.confidence,
                        candidates=list(best_ev.candidates),
                    )
                )

        return resolved

    # ── Step 4: Allineamento singolo segmento ─────────────────────────────

    def _align_segment(
        self,
        segment:            _LineSegment,
        chord_timeline:     ChordTimeline,
        beat_times:         list[float] | None = None,
        line_index:         int = 0,
        preselected_chords: Optional[list[ChordEvent]] = None,
        language: str = "",
    ) -> AlignedLine:
        overlapping = (
            preselected_chords
            if preselected_chords is not None
            else self._find_overlapping_chords(segment, chord_timeline)
        )

        if not overlapping:
            return AlignedLine(
                line_text=segment.text,
                start_time=segment.start_time,
                end_time=segment.end_time,
                words=list(segment.words),
                chords_detail=[],
            )

        # Calcola posizioni di carattere per ogni accordo conservando i metadati neurali Top-3
        rich_items: list[tuple[int, ChordEvent]] = []
        for chord in overlapping:
            pos = self._chord_to_char_position(chord, segment, beat_times, language)
            if segment.is_instrumental and rich_items and rich_items[-1][1].chord_label == chord.chord_label:
                continue
            rich_items.append((pos, chord))

        # Deduplicazione visuale preservando i riferimenti ai ChordEvent originali
        rich_items = self._deduplicate_rich_items(rich_items)

        details: list[AlignedChord] = []
        for c_idx, (pos, ev) in enumerate(rich_items):
            details.append(
                AlignedChord(
                    id=f"c_{line_index}_{c_idx}",
                    chord_label=ev.chord_label,
                    char_position=max(0, pos),
                    start_time=ev.start_time,
                    end_time=ev.end_time,
                    confidence=ev.confidence,
                    candidates=list(ev.candidates),
                )
            )

        return AlignedLine(
            line_text=segment.text,
            start_time=segment.start_time,
            end_time=segment.end_time,
            chords_above=[d.chord_label for d in details],
            chord_positions=[d.char_position for d in details],
            words=list(segment.words),
            chords_detail=details,
        )

    def _find_overlapping_chords(
        self,
        segment:        _LineSegment,
        chord_timeline: ChordTimeline,
    ) -> list[ChordEvent]:
        """
        Restituisce i ChordEvent attivi sul segmento testuale o strumentale.

        Miglioramento v2.0 (Lead-in Downbeat Chord Anchoring):
          - Nella musica pop/rock, l'accordo di inizio verso viene suonato sul
            downbeat (1° movimento), mentre il cantante spesso attacca sul 2° movimento
            (0.2s–1.0s dopo). Se un accordo è già attivo a `segment.start_time` (o è
            iniziato nel `lead_in_window` immediatamente precedente e risuona sull'inizio
            della prima parola), viene sempre ancorato alla colonna 0 della riga,
            anche se il suo overlap frazionario residuo rispetto a una riga lunga è < 10%.
        """
        result: list[ChordEvent] = []
        seg_dur = segment.duration
        if seg_dur <= 0:
            return result

        lead_in_candidate: Optional[ChordEvent] = None

        for chord in chord_timeline.events:
            if chord.start_time >= segment.end_time:
                continue

            # Caso Lead-in: l'accordo inizia prima (o all'inizio) del verso e termina
            # appena prima o poco dopo l'attacco vocale
            if (
                not segment.is_instrumental
                and chord.start_time <= segment.start_time + 0.10
                and chord.end_time >= segment.start_time - 0.20
                and (segment.start_time - chord.start_time) <= self.cfg.lead_in_window
            ):
                lead_in_candidate = chord

            if chord.end_time <= segment.start_time:
                continue

            overlap_start = max(chord.start_time, segment.start_time)
            overlap_end   = min(chord.end_time,   segment.end_time)
            overlap_dur   = overlap_end - overlap_start
            ratio         = overlap_dur / seg_dur

            # Se l'accordo è già attivo all'inizio esatto della riga e dura almeno 120ms
            # sulla prima parola, includilo anche se la riga è molto lunga
            is_active_at_line_start = (
                not segment.is_instrumental
                and chord.start_time <= segment.start_time + 0.08
                and overlap_dur >= 0.12
            )
            # Nelle sezioni strumentali lunghe (es. assolo da 30-50s), un accordo di 1-2 battute
            # dura ~1-2.5s (< 10% di 49s): includilo sempre se dura almeno 0.50s.
            is_valid_instrumental_chord = (
                segment.is_instrumental and overlap_dur >= 0.50
            )
            if ratio >= self.cfg.min_overlap_ratio or is_active_at_line_start or is_valid_instrumental_chord:
                result.append(chord)

        # Se il primo accordo trovato inizia molto dopo la prima parola (> 0.45s)
        # e avevamo un accordo di lead-in sul battere, ancoriamo il lead-in a inizio riga!
        if (
            not segment.is_instrumental
            and lead_in_candidate is not None
            and lead_in_candidate not in result
        ):
            if not result or result[0].start_time > segment.start_time + 0.45:
                result.insert(0, lead_in_candidate)

        return result

    def _chord_to_char_position(
        self,
        chord:      ChordEvent,
        segment:    _LineSegment,
        beat_times: list[float] | None = None,
        language: str = "",
    ) -> int:
        t_chord = chord.start_time

        # Snap alla griglia dei beat
        if self.cfg.beat_quantize and beat_times:
            t_chord = self._snap_to_grid(t_chord, beat_times, self.cfg.beat_snap_ms)

        # ── Linee strumentali: distribuzione proporzionale ────────────────
        if segment.is_instrumental:
            label_len = len(segment.instrumental_label)
            seg_dur   = segment.duration
            if seg_dur > 0 and label_len > 0:
                rel = (t_chord - segment.start_time) / seg_dur
                return max(0, min(int(rel * label_len), label_len - 1))
            return 0

        # ── Linee testuali: scansione word per word ───────────────────────
        if not segment.words:
            return 0

        char_offset = 0
        for word in segment.words:
            word_len = len(word.text)

            # Accordo arriva prima di questa parola (o nei primi 60ms d'attacco consonantico)
            if t_chord <= word.start_time + 0.06:
                return char_offset

            # Accordo cade DENTRO questa parola  (EC-2)
            if word.start_time < t_chord <= word.end_time:
                word_dur = word.end_time - word.start_time
                if word_dur > 0 and word_len > 1:
                    rel = (t_chord - word.start_time) / word_dur
                    if language in ("it", "it-lmo", "lmo"):
                        anchors = _italian_anchors(word.text)
                        if anchors:
                            return char_offset + anchors[min(int(rel * len(anchors)), len(anchors)-1)]
                    sub_offset = min(word_len - 1, int(rel * word_len))
                    return char_offset + sub_offset
                return char_offset

            # Accordo dopo questa parola: avanza
            char_offset += word_len + 1   # +1 per lo spazio

        # Accordo dopo l'ultima parola: ultima posizione disponibile
        return max(0, char_offset - 1)

    def _deduplicate_positions(
        self,
        pairs: list[tuple[int, str]],
    ) -> list[tuple[int, str]]:
        """
        Elimina sovrapposizioni visive tra label accordo adiacenti e rimuove
        ripetizioni identiche consecutive ravvicinate sulla stessa parola.
        """
        if not pairs:
            return []

        sorted_pairs = sorted(pairs, key=lambda x: x[0])
        result: list[tuple[int, str]] = [sorted_pairs[0]]

        for pos, label in sorted_pairs[1:]:
            prev_pos, prev_label = result[-1]
            # Se lo stesso identico accordo viene ribattuto a pochi caratteri di distanza,
            # evita di duplicare l'etichetta sopra la stessa parola
            if label == prev_label and (pos - prev_pos) < 8:
                continue
            min_spacing = len(prev_label) + self.cfg.chord_min_spacing_chars
            if pos - prev_pos < min_spacing:
                new_pos = prev_pos + min_spacing
                result.append((new_pos, label))
            else:
                result.append((pos, label))

        return result

    def _deduplicate_rich_items(
        self,
        items: list[tuple[int, ChordEvent]],
    ) -> list[tuple[int, ChordEvent]]:
        """Deduplicazione visuale che preserva i `ChordEvent` completi (candidati Top-3, tempi)."""
        if not items:
            return []

        sorted_items = sorted(items, key=lambda x: (x[0], x[1].start_time))
        result: list[tuple[int, ChordEvent]] = [sorted_items[0]]

        for pos, ev in sorted_items[1:]:
            prev_pos, prev_ev = result[-1]
            if ev.chord_label == prev_ev.chord_label and (pos - prev_pos) < 8:
                continue
            # La geometria delle etichette dipende dalla notazione del lettore.
            result.append((pos, ev))
        return result


    @staticmethod
    def _snap_to_grid(t: float, beats: list[float], window: float) -> float:
        """Sposta t al beat più vicino entro la finestra di tolleranza."""
        if not beats:
            return t
        diffs = np.abs(np.array(beats) - t)
        idx = np.argmin(diffs)
        if diffs[idx] <= window:
            return float(beats[idx])
        return t


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def align_chords_to_text(
    chord_timeline: ChordTimeline,
    transcript:     Transcript,
    gap_threshold:  float = config.LINE_GAP_THRESHOLD,
    min_instrumental_gap: float = 2.0,
    beat_times:     list[float] | None = None,
) -> list[AlignedLine]:
    """
    Entry point semplificato per l'allineamento chord-text.
    """
    cfg = AlignerConfig(
        gap_threshold=gap_threshold,
        min_instrumental_gap=min_instrumental_gap,
    )
    return ChordTextAligner(cfg).align(chord_timeline, transcript, beat_times=beat_times)


def apply_chord_edit(
    song_sheet: SongSheet,
    chord_id: str,
    *,
    new_label: Optional[str] = None,
    new_char_position: Optional[int] = None,
    delete: bool = False,
) -> SongSheet:
    """
    Applica in <1ms una modifica interattiva su un singolo accordo del `SongSheet`
    (cambio da Top-3 IA, label personalizzata, spostamento sillaba ← / → o rimozione).
    """
    found = False
    for sec in song_sheet.sections:
        for line in sec.lines:
            for idx, cd in enumerate(line.chords_detail):
                if cd.id == chord_id:
                    found = True
                    if delete:
                        line.chords_detail.pop(idx)
                    else:
                        if new_label is not None and new_label.strip():
                            cd.chord_label = new_label.strip()
                        if new_char_position is not None:
                            cd.char_position = max(0, int(new_char_position))
                    line.sync_from_details()
                    break
            if found:
                break
        if found:
            break

    if not found:
        raise KeyError(f"Accordo con id '{chord_id}' non trovato nel canzoniere.")
    return song_sheet

