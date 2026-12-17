"""
GhePensAI Studio v3.0 — Modelli Dati Condivisi (Pydantic v2)
============================================================
Contratti tipizzati che fluiscono tra i moduli della pipeline e il backend FastAPI:
  - Fase 1: Canzoniere AI (2-stem, Beat This!, Neural BTC Top-3, Qwen3-ASR, AlignedChord)
  - Fase 2 (pronto): Sala Prove Mini-Mixer (MixerState, StemChannelState)
  - Fase 3 (pronto): Spartiti & Tablature (InstrumentScoreMeta)
  - Progetto persistito unificato: SongProject
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# FASE 1 — Audio Separation
# ---------------------------------------------------------------------------


class SeparatedTracks(BaseModel):
    """Output della separazione audio (2-stem per Canzoniere, 4/6-stem on-demand)."""

    vocals_path: str = Field(..., description="Percorso assoluto alla traccia vocals.wav")
    accompaniment_path: str = Field(
        ..., description="Percorso assoluto alla traccia instrumental.wav o other.wav."
    )
    bass_path: Optional[str] = Field(None, description="Traccia bass.wav (4-stem / 6-stem).")
    drums_path: Optional[str] = Field(None, description="Traccia drums.wav (4-stem / 6-stem).")
    guitar_path: Optional[str] = Field(None, description="Traccia guitar.wav (6-stem).")
    piano_path: Optional[str] = Field(None, description="Traccia piano.wav (6-stem).")
    sample_rate: int = Field(..., ge=8000, le=192000, description="Sample rate in Hz.")
    duration_seconds: float = Field(..., gt=0.0, description="Durata totale in secondi.")
    source_path: str = Field(..., description="Percorso al file audio originale.")


# ---------------------------------------------------------------------------
# FASE 2 — Chord Detection & BPM
# ---------------------------------------------------------------------------


class ChordCandidate(BaseModel):
    """Una singola ipotesi accordo con probabilità dal classificatore neurale BTC."""

    chord_label: str = Field(..., description="Etichetta accordo (es. 'F', 'Dm7', 'Fmaj7').")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probabilità stimata [0, 1].")


class ChordEvent(BaseModel):
    """Un accordo rilevato con finestra temporale e candidati alternativi Top-3."""

    start_time: float = Field(..., ge=0.0, description="Inizio accordo in secondi.")
    end_time: float = Field(..., gt=0.0, description="Fine accordo in secondi.")
    chord_label: str = Field(
        ..., description="Label dell'accordo (es. 'Am', 'G', 'Cmaj7', 'N' per no-chord)."
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidenza del riconoscimento [0, 1]."
    )
    candidates: list[ChordCandidate] = Field(
        default_factory=list,
        description="Top-3 accordi candidati dal modello neurale con probabilità.",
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
    """Output completo di ChordDetector / NeuralBTCChordRecognizer."""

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
    """Output completo del modulo Transcriber (Qwen3-ASR + ForcedAligner / Whisper / Manual)."""

    language: str = Field(default="it", description="Lingua rilevata o impostata.")
    language_probability: float = Field(default=1.0, ge=0.0, le=1.0)
    words: list[WordEvent] = Field(default_factory=list)
    raw_text: str = Field(default="", description="Testo grezzo completo del brano.")
    lyrics_source: str = Field(
        default="asr",
        description="Origine del testo ('qwen3_asr', 'whisper', 'local_lrc', 'local_txt', 'manual', 'lrclib_synced', 'lrclib_plain').",
    )


# ---------------------------------------------------------------------------
# FASE 4 — Aggregazione, Editing Interattivo & Rendering
# ---------------------------------------------------------------------------


class AlignedChord(BaseModel):
    """Singolo accordo posizionato su una riga del canzoniere, modificabile via UI."""

    id: str = Field(..., description="Identificativo univoco dell'accordo nel canzoniere.")
    chord_label: str = Field(..., description="Etichetta accordo (notazione internazionale base).")
    char_position: int = Field(..., ge=0, description="Colonna carattere sulla riga di testo.")
    start_time: float = Field(..., ge=0.0, description="Inizio temporale in secondi.")
    end_time: float = Field(..., gt=0.0, description="Fine temporale in secondi.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    candidates: list[ChordCandidate] = Field(default_factory=list)


class AlignedLine(BaseModel):
    """Una linea di testo con gli accordi posizionati sopra e metadati interattivi."""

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
    words: list[WordEvent] = Field(
        default_factory=list,
        description="WordEvent della riga per click-to-seek e karaoke highlight.",
    )
    chords_detail: list[AlignedChord] = Field(
        default_factory=list,
        description="Dettagli completi di ciascun accordo (ID, timing, Top-3 candidati).",
    )

    def sync_from_details(self) -> None:
        """Sincronizza `chords_above` e `chord_positions` a partire da `chords_detail`."""
        ordered = sorted(self.chords_detail, key=lambda c: (c.char_position, c.start_time))
        self.chords_detail = ordered
        self.chords_above = [c.chord_label for c in ordered]
        self.chord_positions = [c.char_position for c in ordered]

    @property
    def clean_line_text(self) -> str:
        """Restituisce il testo della linea ripulito da token di tracciamento interni."""
        return (
            self.line_text.replace(" __INSTRUMENTAL_ZONE__", "")
            .replace("__INSTRUMENTAL_ZONE__", "")
            .rstrip()
        )

    def render_chord_line(self) -> str:
        """Genera la riga con gli accordi allineati sopra il testo (stile canzoniere)."""
        if not self.chords_above:
            return ""
        rows: list[str] = []
        for pos, chord in sorted(zip(self.chord_positions, self.chords_above), key=lambda x: x[0]):
            pos = max(0, pos)
            for i, row in enumerate(rows):
                if len(row) < pos:
                    rows[i] = row.ljust(pos) + chord
                    break
            else:
                rows.append(" " * pos + chord)
        return "\n".join(rows)


class SongSection(BaseModel):
    """Una sezione del brano (Intro, Strofa, Ritornello, Ponte, Assolo...)."""

    label: str = Field(..., description="Etichetta della sezione (es. 'Strofa A', 'Ritornello').")
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    lines: list[AlignedLine] = Field(default_factory=list)
    repeat_count: int = Field(
        default=1, ge=1, description="Numero di ripetizioni rilevate nella canzone."
    )


class SongSheet(BaseModel):
    """Documento finale del canzoniere — input per Markdown, PDF, ChordPro e Studio UI."""

    title: str = Field(default="Brano Sconosciuto")
    bpm: float = Field(..., gt=0.0)
    estimated_key: Optional[str] = None
    language: str = Field(default="it")
    duration_seconds: float = Field(..., gt=0.0)
    sections: list[SongSection] = Field(default_factory=list)
    source_audio: str = Field(default="", description="Percorso del file audio originale.")
    generated_at: Optional[str] = None  # ISO timestamp


# ---------------------------------------------------------------------------
# FASE 2 & FASE 3 READY — Contratti Mini-Mixer, Spartiti & Progetto Unificato
# ---------------------------------------------------------------------------


class StemChannelState(BaseModel):
    """Stato di un canale nel Mini-Mixer da Sala Prove (Fase 2)."""

    stem_name: str = Field(..., description="vocals | guitar | bass | drums | piano | other")
    volume_db: float = Field(default=0.0, ge=-60.0, le=12.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    warmth: float = Field(default=0.0, ge=0.0, le=100.0)
    punch: float = Field(default=0.0, ge=0.0, le=100.0)
    space: float = Field(default=0.0, ge=0.0, le=100.0)
    reverb_type: str = Field(default="room", description="room | hall | church")
    gate_threshold_db: float = Field(default=-70.0, ge=-70.0, le=-12.0)
    dereverb: bool = False


class MixerState(BaseModel):
    """Configurazione complessiva del Mini-Mixer per il progetto (Fase 2)."""

    preset: str = Field(default="clean_demo")
    target_lufs: float = Field(default=-14.0, ge=-24.0, le=-6.0)
    room_cleanup: bool = False
    master_gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    channels: dict[str, StemChannelState] = Field(default_factory=dict)


class MixerSession(BaseModel):
    """Sessione persistita del Sala Prove Mini-Mixer (6-stem + De-Reverb + stato DSP)."""

    session_id: str
    title: str
    created_at: str
    source_audio: str
    duration_seconds: float = Field(..., gt=0.0)
    sample_rate: int = Field(default=44100, gt=0)
    tier_used: str = "studio"
    separation_engine: str = "bs_roformer_6s"
    stems: dict[str, str] = Field(default_factory=dict)
    dereverbed_stems: dict[str, str] = Field(default_factory=dict)
    dereverb_stats: dict[str, float] = Field(default_factory=dict)
    mixer_state: MixerState = Field(default_factory=MixerState)
    linked_project_id: Optional[str] = None


class InstrumentScoreMeta(BaseModel):
    """Metadati di uno spartito/tablatura generato per uno strumento (Fase 3)."""

    instrument: str = Field(..., description="guitar | bass | piano | drums | vocals")
    tuning: str = Field(default="E-A-D-G-B-E")
    musicxml_path: Optional[str] = None
    gp5_path: Optional[str] = None
    midi_path: Optional[str] = None
    pdf_path: Optional[str] = None


class ChordCorrection(BaseModel):
    start_time: float
    end_time: float
    label: str | None = None
    position: int | None = None
    line_text: str = ""
    deleted: bool = False


class SongProject(BaseModel):
    """Progetto unificato persistito su disco da GhePensAI Studio v3.0."""

    project_id: str
    title: str
    created_at: str
    tier_used: str = "studio"
    separated_tracks: SeparatedTracks
    chord_timeline: ChordTimeline
    transcript: Transcript
    song_sheet: SongSheet
    mixer_state: MixerState = Field(default_factory=MixerState)
    snap_tolerance_ms: int | None = None
    chord_corrections: list[ChordCorrection] = Field(default_factory=list)
    scores: list[InstrumentScoreMeta] = Field(default_factory=list)
