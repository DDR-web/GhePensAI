"""
GhePensAI Studio v3.0 — Music Theory & "Accordi e Spartiti" Toolkit
===================================================================
Utility deterministiche per:
  - Conversione bidirezionale tra notazione Internazionale (C, D, E...) e Italiana (Do, Re, Mi...).
  - Trasposizione di accordi e slash chords su [-12, +12] semitoni.
  - Calcolatore intelligente del Capotasto (massimizza gli accordi aperti da chitarra).
  - Trasformazione completa di un `SongSheet` (notazione, trasposizione, semplificazione)
    pronta per export PDF, Markdown e ChordPro.
"""

from __future__ import annotations

import copy
import re
from typing import Optional

from ghepensai.chord_detector.btc_recognizer import simplify_chord_label
from ghepensai.models import SongSheet

# ---------------------------------------------------------------------------
# Scale cromatiche e tabelle di conversione
# ---------------------------------------------------------------------------

EN_SHARPS: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
EN_FLATS: tuple[str, ...]  = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

IT_SHARPS: tuple[str, ...] = ("Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si")
IT_FLATS: tuple[str, ...]  = ("Do", "Reb", "Re", "Mib", "Mi", "Fa", "Solb", "Sol", "Lab", "La", "Sib", "Si")

_EN_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

_IT_TO_PC: dict[str, int] = {
    "Do": 0, "Si#": 0,
    "Do#": 1, "Reb": 1,
    "Re": 2,
    "Re#": 3, "Mib": 3,
    "Mi": 4, "Fab": 4,
    "Fa": 5, "Mi#": 5,
    "Fa#": 6, "Solb": 6,
    "Sol": 7,
    "Sol#": 8, "Lab": 8,
    "La": 9,
    "La#": 10, "Sib": 10,
    "Si": 11, "Dob": 11,
}

# Match prima i nomi italiani (più lunghi, es. "Sol#"), poi quelli anglosassoni
_IT_NOTE_RE = re.compile(r"^(Sol|Do|Re|Mi|Fa|La|Si)([#b]?)(.*)$", re.IGNORECASE)
_EN_NOTE_RE = re.compile(r"^([A-G])([#b]?)(.*)$")

# Accordi aperti comodi sulla chitarra acustica/elettrica (usati dallo Smart Capo)
_OPEN_GUITAR_CHORDS: frozenset[str] = frozenset({
    "C", "Cmaj7", "Cadd9", "C7",
    "A", "Am", "A7", "Am7", "Asus2", "Asus4",
    "G", "G7", "G6", "Gadd9",
    "E", "Em", "E7", "Em7", "Esus4",
    "D", "Dm", "D7", "Dm7", "Dsus2", "Dsus4", "Dmaj7",
    "Fmaj7",
})


def _parse_single_note_prefix(token: str) -> Optional[tuple[int, bool, str, str]]:
    """
    Analizza un prefisso nota (IT o EN) e restituisce:
      (pitch_class: int, is_flat: bool, rest: str, detected_notation: 'en'|'it')
    """
    t = token.strip()
    if not t:
        return None

    m_it = _IT_NOTE_RE.match(t)
    if m_it:
        name = m_it.group(1).capitalize()
        acc = m_it.group(2)
        rest = m_it.group(3)
        full = f"{name}{acc}"
        if full in _IT_TO_PC:
            return _IT_TO_PC[full], (acc == "b"), rest, "it"

    m_en = _EN_NOTE_RE.match(t)
    if m_en:
        name = m_en.group(1).upper()
        acc = m_en.group(2)
        rest = m_en.group(3)
        full = f"{name}{acc}"
        if full in _EN_TO_PC:
            return _EN_TO_PC[full], (acc == "b"), rest, "en"

    return None


def _format_pc(pc: int, notation: str = "en", prefer_flats: bool = False) -> str:
    pc = pc % 12
    if notation == "it":
        return IT_FLATS[pc] if prefer_flats else IT_SHARPS[pc]
    return EN_FLATS[pc] if prefer_flats else EN_SHARPS[pc]


def _convert_quality(qual: str, target: str) -> str:
    """Normalizza suffissi caratteristici tra stile Internazionale e Italiano."""
    if target == "it":
        # In Italia maj7 si scrive spesso 7+ (es. Fa7+, Do7+)
        if qual == "maj7":
            return "7+"
        return qual
    else:
        if qual == "7+":
            return "maj7"
        return qual


def convert_chord_notation(label: str, target: str = "it") -> str:
    """
    Converte un simbolo accordo (inclusi slash chords) tra notazione
    Internazionale (`target="en"`) e Italiana (`target="it"`).

    Esempi:
      - convert_chord_notation("Am7", "it")     -> "Lam7"
      - convert_chord_notation("Fmaj7", "it")   -> "Fa7+"
      - convert_chord_notation("Bm7/F#", "it")  -> "Sim7/Fa#"
      - convert_chord_notation("Sol/Si", "en")  -> "G/B"
      - convert_chord_notation("Fa7+", "en")    -> "Fmaj7"
    """
    if not label or label.strip() in ("N", "X", "?", "-"):
        return label
    if target not in ("en", "it"):
        raise ValueError("target deve essere 'en' oppure 'it'")

    parts = label.strip().split("/")
    main_parsed = _parse_single_note_prefix(parts[0])
    if main_parsed is None:
        return label

    pc, is_flat, qual, _ = main_parsed
    out_root = _format_pc(pc, notation=target, prefer_flats=is_flat)
    out_qual = _convert_quality(qual, target)
    out = f"{out_root}{out_qual}"

    if len(parts) > 1 and parts[1].strip():
        bass_parsed = _parse_single_note_prefix(parts[1])
        if bass_parsed is not None:
            b_pc, b_flat, b_rest, _ = bass_parsed
            out_bass = _format_pc(b_pc, notation=target, prefer_flats=b_flat)
            out = f"{out}/{out_bass}{b_rest}"
        else:
            out = f"{out}/{parts[1].strip()}"

    return out


def transpose_chord(
    label: str,
    semitones: int,
    prefer_flats: Optional[bool] = None,
    target_notation: Optional[str] = None,
) -> str:
    """
    Traspone un accordo (e l'eventuale basso negli slash chords) di `semitones` semitoni.
    Mantiene la notazione originale (EN o IT) se `target_notation` è None.
    """
    if not label or label.strip() in ("N", "X", "?", "-"):
        return label

    parts = label.strip().split("/")
    main_parsed = _parse_single_note_prefix(parts[0])
    if main_parsed is None:
        return label

    pc, was_flat, qual, detected_notation = main_parsed
    out_notation = target_notation or detected_notation
    use_flats = was_flat if prefer_flats is None else prefer_flats

    new_pc = (pc + semitones) % 12
    out_root = _format_pc(new_pc, notation=out_notation, prefer_flats=use_flats)
    out_qual = _convert_quality(qual, out_notation)
    out = f"{out_root}{out_qual}"

    if len(parts) > 1 and parts[1].strip():
        bass_parsed = _parse_single_note_prefix(parts[1])
        if bass_parsed is not None:
            b_pc, b_flat, b_rest, _ = bass_parsed
            b_use_flats = b_flat if prefer_flats is None else prefer_flats
            out_bass = _format_pc((b_pc + semitones) % 12, notation=out_notation, prefer_flats=b_use_flats)
            out = f"{out}/{out_bass}{b_rest}"
        else:
            out = f"{out}/{parts[1].strip()}"

    return out


def suggest_capo(chord_labels: list[str], max_fret: int = 9) -> dict:
    """
    Valuta il posizionamento ottimale del capotasto sulla chitarra (tasti 0..9)
    per massimizzare la percentuale di accordi aperti (senza barré).

    Returns:
      {
        "best_fret": int,           # 0 se non serve capotasto
        "open_ratio": float,        # frazione [0..1] di accordi aperti col capo
        "original_open_ratio": float,
        "mapped_chords": dict[str, str],  # accordo reale -> forma da suonare
      }
    """
    valid = [c.strip() for c in chord_labels if c and c.strip() not in ("N", "X", "?")]
    if not valid:
        return {
            "best_fret": 0,
            "open_ratio": 1.0,
            "original_open_ratio": 1.0,
            "mapped_chords": {},
        }

    # Normalizza tutti gli accordi in notazione EN per la valutazione
    en_chords = [convert_chord_notation(c, "en") for c in valid]

    def _is_open(en_label: str) -> bool:
        base = en_label.split("/")[0]
        if base in _OPEN_GUITAR_CHORDS:
            return True
        simp = simplify_chord_label(base, "simplified")
        return simp in {"C", "A", "Am", "G", "E", "Em", "D", "Dm"}

    def _score_fret(fret: int) -> tuple[float, dict[str, str]]:
        hits = 0
        mapping: dict[str, str] = {}
        for orig, en_c in zip(valid, en_chords):
            shaped = transpose_chord(en_c, -fret, prefer_flats=False, target_notation="en")
            mapping[orig] = shaped
            if _is_open(shaped):
                hits += 1
        return hits / len(valid), mapping

    orig_ratio, orig_map = _score_fret(0)
    best_fret = 0
    best_ratio = orig_ratio
    best_map = orig_map
    best_score = orig_ratio

    for fret in range(1, max_fret + 1):
        ratio, mapping = _score_fret(fret)
        # Lieve preferenza per tasti più bassi (1-5 suonano più naturali sulla chitarra)
        comfort_score = ratio - (fret * 0.012)
        if ratio >= orig_ratio + 0.20 and comfort_score > best_score:
            best_fret = fret
            best_ratio = ratio
            best_map = mapping
            best_score = comfort_score

    return {
        "best_fret": best_fret,
        "open_ratio": round(best_ratio, 3),
        "original_open_ratio": round(orig_ratio, 3),
        "mapped_chords": best_map,
    }


def _deduplicate_line_positions(chords: list[str], positions: list[int], min_gap: int = 2) -> list[int]:
    """Assicura che dopo la conversione a nomi più lunghi (es. Sol#m7) non ci siano sovrapposizioni."""
    if not chords:
        return []
    out_pos: list[int] = [max(0, positions[0])]
    for i in range(1, len(chords)):
        prev_end = out_pos[-1] + len(chords[i - 1]) + min_gap
        desired = max(0, positions[i])
        out_pos.append(max(desired, prev_end))
    return out_pos


def transform_song_sheet(
    sheet: SongSheet,
    *,
    semitones: int = 0,
    notation: str = "en",
    vocab_mode: str = "full",
) -> SongSheet:
    """
    Restituisce una copia del `SongSheet` con accordi e tonalità trasformati
    secondo semitoni di trasposizione, notazione ('en'|'it') e complessità ('full'|'simplified').
    """
    out = copy.deepcopy(sheet)

    def _xform(label: str) -> str:
        if not label or label in ("N", "X", "?"):
            return label
        en_lbl = convert_chord_notation(label, "en")
        if vocab_mode == "simplified":
            en_lbl = simplify_chord_label(en_lbl, "simplified")
        if semitones != 0:
            en_lbl = transpose_chord(en_lbl, semitones, target_notation="en")
        if notation == "it":
            return convert_chord_notation(en_lbl, "it")
        return en_lbl

    if out.estimated_key:
        out.estimated_key = _xform(out.estimated_key)

    for sec in out.sections:
        for line in sec.lines:
            if line.chords_detail:
                for cd in line.chords_detail:
                    cd.chord_label = _xform(cd.chord_label)
                    for cand in cd.candidates:
                        cand.chord_label = _xform(cand.chord_label)
                line.sync_from_details()
                if line.chords_above:
                    new_pos = _deduplicate_line_positions(line.chords_above, line.chord_positions)
                    line.chord_positions = new_pos
                    for cd, p in zip(line.chords_detail, new_pos):
                        cd.char_position = p
            elif line.chords_above:
                line.chords_above = [_xform(c) for c in line.chords_above]
                line.chord_positions = _deduplicate_line_positions(
                    line.chords_above, line.chord_positions
                )

    return out
