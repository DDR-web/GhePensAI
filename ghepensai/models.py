"""
GhePensAI — Modelli Dati Condivisi (Pydantic v2)
=================================================
Contratti tipizzati che fluiscono tra i 4 moduli della pipeline.
Ogni fase consuma e produce esclusivamente questi tipi: nessun
accoppiamento diretto tra separator, chord_detector, transcriber
e aggregator.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# FASE 1 — Audio Separation
# ---------------------------------------------------------------------------


class SeparatedTracks(BaseModel):
    """Output di DemucsAdapter: percorsi ai file WAV separati (4-stem o 6-stem)."""

    vocals_path: str = Field(..., description="Percorso assoluto alla traccia vocals.wav")
    accompaniment_path: str = Field(
        ..., description="Percorso assoluto alla traccia 'other' o mix armonico."
    )
    bass_path: Optional[str] = Field(None, description="Traccia bass.wav (4-stem / 6-stem).")
    drums_path: Optional[str] = Field(None, description="Traccia drums.wav (4-stem / 6-stem).")
    guitar_path: Optional[str] = Field(None, description="Traccia guitar.wav (6-stem htdemucs_6s).")
    piano_path: Optional[str] = Field(None, description="Traccia piano.wav (6-stem htdemucs_6s).")
    sample_rate: int = Field(..., ge=8000, le=192000, description="Sample rate in Hz.")
    duration_seconds: float = Field(..., gt=0.0, description="Durata totale in secondi.")
    source_path: str = Field(..., description="Percorso al file audio originale.")


# ---------------------------------------------------------------------------
# FASE 2 — Chord Detection & BPM
# ---------------------------------------------------------------------------


class ChordEvent(BaseModel):
    """Un accordo rilevato con la sua finestra temporale."""

    start_time: float = Field(..., ge=0.0, description="Inizio accordo in secondi.")
    end_time: float = Field(..., gt=0.0, description="Fine accordo in secondi.")
    chord_label: str = Field(
        ..., description="Label dell'accordo (es. 'Am', 'G', 'Cmaj7', 'N' per no-chord)."
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidenza del riconoscimento [0, 1]."
    )

    @field_validator("end_time")
    @classmethod
    def end_after_start(cls, v: float, info) -> float:
        if "start_time" in info.data and v <= info.data["start_time"]:
            raise ValueError("end_time deve essere > start_time")
        return v

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class ChordTimeline(BaseModel):
    """Output completo di ChordDetector."""

    bpm: float = Field(..., gt=0.0, description="BPM medio stimato del brano.")
    bpm_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    estimated_key: Optional[str] = Field(None, description="Tonalità stimata (es. 'Am', 'C').")
    events: list[ChordEvent] = Field(default_factory=list)
    beat_times: list[float] = Field(
        default_factory=list, description="Timestamp dei beat rilevati (in secondi)."
    )
    downbeat_times: list[float] = Field(
        default_factory=list, description="Timestamp dei downbeat / inizi battuta (in secondi)."
    )


# ---------------------------------------------------------------------------
# FASE 3 — Speech-To-Text & Forced Alignment
# ---------------------------------------------------------------------------


class WordEvent(BaseModel):
    """Una singola parola trascritta con timestamp precisi."""

    start_time: float = Field(..., ge=0.0, description="Inizio parola in secondi.")
    end_time: float = Field(..., gt=0.0, description="Fine parola in secondi.")
    text: str = Field(..., description="Testo della parola.")
    probability: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Probabilità di trascrizione/allineamento."
    )

    @property
    def center_time(self) -> float:
        return (self.start_time + self.end_time) / 2.0


class Transcript(BaseModel):
    """Output completo del modulo Transcriber (Hybrid LRCLIB / Qwen3-ASR / Whisper)."""

    language: str = Field(default="it", description="Lingua rilevata o impostata.")
    language_probability: float = Field(default=1.0, ge=0.0, le=1.0)
    words: list[WordEvent] = Field(default_factory=list)
    raw_text: str = Field(default="", description="Testo grezzo completo del brano.")
    lyrics_source: str = Field(
        default="asr",
        description="Origine del testo ('lrclib_synced', 'lrclib_plain', 'local_file', 'manual', 'qwen3_asr', 'whisper').",
    )


# ---------------------------------------------------------------------------
# FASE 4 — Aggregazione & Rendering
# ---------------------------------------------------------------------------


class AlignedLine(BaseModel):
    """Una linea di testo con gli accordi posizionati sopra."""

    line_text: str = Field(..., description="Testo della linea (es. 'Oggi piove e il sole').")
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    chords_above: list[str] = Field(
        default_factory=list,
        description="Accordi attivi durante la linea, in ordine temporale.",
    )
    chord_positions: list[int] = Field(
        default_factory=list,
        description="Indici di carattere (colonna) dove inserire ogni accordo nel testo.",
    )

    @property
    def clean_line_text(self) -> str:
        """Restituisce il testo della linea ripulito da token di tracciamento interni."""
        return self.line_text.replace(" __INSTRUMENTAL_ZONE__", "").replace("__INSTRUMENTAL_ZONE__", "").rstrip()

    def render_chord_line(self) -> str:
        """Genera la riga con gli accordi allineati sopra il testo (stile canzoniere)."""
        if not self.chords_above:
            return ""
        clean_text = self.clean_line_text
        max_required = max(
            (max(0, pos) + len(chord) for chord, pos in zip(self.chords_above, self.chord_positions)),
            default=0,
        )
        buf_len = max(len(clean_text) + 20, max_required + 2)
        chord_line = list(" " * buf_len)
        for chord, pos in zip(self.chords_above, self.chord_positions):
            safe_pos = max(0, min(pos, len(chord_line) - len(chord)))
            for i, ch in enumerate(chord):
                if safe_pos + i < len(chord_line):
                    chord_line[safe_pos + i] = ch
        return "".join(chord_line).rstrip()


class SongSection(BaseModel):
    """Una sezione del brano (Intro, Strofa, Ritornello, Bridge...)."""

    label: str = Field(..., description="Etichetta della sezione (es. 'Strofa A', 'Ritornello').")
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    lines: list[AlignedLine] = Field(default_factory=list)
    repeat_count: int = Field(
        default=1, ge=1, description="Numero di ripetizioni rilevate nella canzone."
    )


class SongSheet(BaseModel):
    """Documento finale del canzoniere — input per il renderer Markdown."""

    title: str = Field(default="Brano Sconosciuto")
    bpm: float = Field(..., gt=0.0)
    estimated_key: Optional[str] = None
    language: str = Field(default="it")
    duration_seconds: float = Field(..., gt=0.0)
    sections: list[SongSection] = Field(default_factory=list)
    source_audio: str = Field(default="", description="Percorso del file audio originale.")
    generated_at: Optional[str] = None  # ISO timestamp
