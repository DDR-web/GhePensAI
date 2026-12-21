"""Lettura di una linea monofonica MusicXML e conversione in TAB verificata."""

from dataclasses import asdict, replace
from fractions import Fraction
from io import BytesIO
from typing import Literal
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, Field

from .bass import Note, RawPerformance
from .rhythm import duration_label
from .tablature import DEFAULT_FRETS, TUNINGS, fingering


class Event(BaseModel):
    pitch: int | None = Field(ge=0, le=127)
    ticks: int = Field(ge=1, le=48)
    tied: bool = False


class Part(BaseModel):
    name: str = Field(max_length=180)
    meter: int = Field(ge=2, le=4)
    bpm: int = Field(ge=30, le=300)
    bars: list[list[Event]] = Field(min_length=1, max_length=1500)


class TimedNote(BaseModel):
    pitch: int = Field(ge=0, le=127)
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)


class SequenceEdit(BaseModel):
    parent_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    title: str = Field(min_length=1, max_length=180)
    tuning: Literal["standard", "drop_d", "eb"]
    notes: list[TimedNote] = Field(min_length=1, max_length=50000)


def edit_sequence(sheet, recording):
    if not recording or recording.get("rhythm"):
        raise ValueError("Serve una registrazione senza griglia.")
    notes = []
    for i, n in enumerate(sheet.notes, 1):
        if not (0 <= n.start < n.end <= recording["duration"]) or (notes and n.start < notes[-1].end):
            raise ValueError(f"Controlla i tempi della nota {i}.")
        if not any(0 <= n.pitch - p <= DEFAULT_FRETS for p in TUNINGS[sheet.tuning].pitches):
            raise ValueError(f"Nota {i} fuori estensione.")
        notes.append(Note(n.pitch, n.start, n.end, 88, 1.0))
    return RawPerformance(recording["duration"], notes), None


class ImportScore(BaseModel):
    part: Part
    parent_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    title: str = Field(min_length=1, max_length=180)
    tuning: Literal["standard", "drop_d", "eb"]
    octave: int = Field(ge=-3, le=3)


def xml(data):
    if len(data) > 16_000_000 or b"<!ENTITY" in data.replace(b"\0", b"").upper():
        raise ValueError("XML troppo grande o con entità non consentite.")
    root = ET.fromstring(data)
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    return root


def read_part(node, name, warnings, fallback_meter=None):
    divisions = meter = bpm = None
    if fallback_meter and node.find("measure/attributes/time") is None:
        meter = fallback_meter
        warnings.append(f"{name} · Metro non rilevato. Verifica il {meter}/4 selezionato.")
    transpose = 0
    bars = []
    for number, measure in enumerate(node.findall("measure"), 1):
        events = []
        for item in measure:
            if item.tag == "attributes":
                divisions = int(item.findtext("divisions", divisions or 0))
                time = item.find("time")
                if time is not None:
                    beats = int(time.findtext("beats", "0"))
                    if (
                        beats not in (2, 3, 4)
                        or time.findtext("beat-type") != "4"
                        or meter
                        and meter != beats
                    ):
                        raise ValueError("Serve un metro costante in 2/4, 3/4 o 4/4.")
                    meter = beats
                tr = item.find("transpose")
                if tr is not None:
                    transpose = int(tr.findtext("chromatic", "0")) + 12 * int(
                        tr.findtext("octave-change", "0")
                    )
            if item.tag in ("backup", "forward") or item.find("chord") is not None:
                raise ValueError(
                    f"Battuta {number} con più voci o salti temporali. Isola la linea di basso."
                )
            if item.tag != "note":
                continue
            if not meter or divisions <= 0:
                raise ValueError("Metro o divisioni mancanti. Verifica la prima battuta.")
            ticks = Fraction(item.findtext("duration", "0")) * 12 / divisions
            if not 0 < ticks <= 48 or ticks.denominator != 1:
                raise ValueError(f"Durata non rappresentabile alla battuta {number}.")
            pitch = None
            if item.find("rest") is None:
                p = item.find("pitch")
                if p is None:
                    raise ValueError(f"Nota senza altezza alla battuta {number}.")
                step = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[p.findtext("step")]
                alter = Fraction(p.findtext("alter", "0"))
                if alter.denominator != 1:
                    raise ValueError("Microtoni non supportati.")
                pitch = 12 * (int(p.findtext("octave")) + 1) + step + int(alter) + transpose
            tied = any(
                t.get("type") == "stop"
                for t in item.findall("tie") + item.findall("notations/tied")
            )
            events.append(Event(pitch=pitch, ticks=int(ticks), tied=tied))
        if not meter:
            raise ValueError("Metro assente. Includi l’inizio dello spartito.")
        missing = meter * 12 - sum(e.ticks for e in events)
        if missing > 0:
            warnings.append(
                f"{name}, battuta {number} incompleta. Aggiunta una pausa finale da verificare."
            )
            events.append(Event(pitch=None, ticks=missing))
        if missing < 0:
            warnings.append(f"{name}, battuta {number} troppo lunga. Correggi le durate.")
        bars.append(events)
    if not any(e.pitch is not None for bar in bars for e in bar):
        raise ValueError("Nessuna nota leggibile.")
    tempos = {round(float(s.get("tempo"))) for s in node.iter("sound") if s.get("tempo")}
    if len(tempos) == 1 and 30 <= next(iter(tempos)) <= 300:
        bpm = tempos.pop()
    else:
        warnings.append(
            f"{name} · Tempo assente, variabile o fuori intervallo. Imposta i BPM per l’ascolto."
        )
    if node.find(".//repeat") is not None:
        warnings.append(f"{name} · Le battute sono lette in ordine, senza ripetizioni.")
    return Part(name=name, meter=meter, bpm=bpm or 100, bars=bars)


def read_musicxml(data, compressed=False, *, fallback_meter=None):
    warnings = []
    parts = []
    try:
        if compressed:
            with ZipFile(BytesIO(data)) as archive:

                def read(path):
                    with archive.open(path) as file:
                        return file.read(16_000_001)

                container = xml(read("META-INF/container.xml"))
                data = read(container.find("rootfiles/rootfile").attrib["full-path"])
        root = xml(data)
        if root.tag != "score-partwise":
            raise ValueError("Serve un file MusicXML per parti.")
        names = {p.get("id"): p.findtext("part-name") for p in root.findall("part-list/score-part")}
        for i, node in enumerate(root.findall("part"), 1):
            name = (names.get(node.get("id")) or f"Parte {i}")[:180]
            try:
                parts.append(read_part(node, name, warnings, fallback_meter))
            except (TypeError, KeyError, ArithmeticError, ValueError) as exc:
                warnings.append(f"{name} esclusa · {str(exc)[:160]}")
    except (
        ET.ParseError,
        LookupError,
        AttributeError,
        BadZipFile,
        RuntimeError,
        NotImplementedError,
        OverflowError,
    ) as exc:
        raise ValueError("File MusicXML o MXL illeggibile.") from exc
    if not parts:
        raise ValueError(" ".join(warnings[:6]) or "Nessuna parte trovata.")
    return dict(parts=parts, warnings=warnings)


def convert(sheet, recording=None):
    part = sheet.part
    tuning = TUNINGS[sheet.tuning]
    width = 12 * part.meter
    second = 5 / part.bpm
    grid = recording.get("rhythm") if recording else None
    if recording and (not grid or grid["meter"] != part.meter or len(grid["bars"]) != len(part.bars)):
        raise ValueError("La correzione deve mantenere la griglia della registrazione.")
    notes = []
    bars = []
    previous = None
    for i, bar in enumerate(part.bars):
        if sum(e.ticks for e in bar) != width:
            raise ValueError(f"Controlla la durata della battuta {i + 1}.")
        beats = [(i * width + j * 12) * second for j in range(part.meter + 1)]
        if grid:
            beats = grid["bars"][i]["beats"]

        def timestamp(tick, beats=beats):
            index, fraction = divmod(tick, 12)
            if not fraction:
                return beats[index]
            return beats[index] + (beats[index + 1] - beats[index]) * fraction / 12

        events = []
        offset = 0
        for e in bar:
            index = None
            pitch = None if e.pitch is None else e.pitch + 12 * sheet.octave
            if e.tied and (pitch is None or pitch != previous):
                raise ValueError(f"Legatura incoerente alla battuta {i + 1}.")
            if pitch is not None:
                if not any(0 <= pitch - p <= DEFAULT_FRETS for p in tuning.pitches):
                    raise ValueError(
                        f"Battuta {i + 1}, nota {len(events) + 1} fuori estensione. Verifica ottava e accordatura."
                    )
                start = max(0, timestamp(offset))
                end = timestamp(offset + e.ticks)
                if recording:
                    end = min(recording["duration"], end)
                    if end <= start and not e.tied:
                        raise ValueError(f"Nota fuori dalla registrazione alla battuta {i + 1}.")
                if e.tied:
                    notes[-1] = replace(notes[-1], end=end)
                else:
                    notes.append(Note(pitch, start, end, 88, 1.0))
                index = len(notes) - 1
            previous = pitch
            events.append(
                dict(
                    note=index,
                    offset=offset,
                    length=e.ticks,
                    label=duration_label(e.ticks),
                    tied=e.tied,
                )
            )
            offset += e.ticks
        bars.append(dict(start=max(0, beats[0]), end=beats[-1], beats=beats, events=events))
    if not notes:
        raise ValueError("La parte contiene solo pause.")
    positions = fingering([asdict(n) for n in notes], tuning)
    for n, pos in zip(notes, positions, strict=True):
        if not pos or tuning.pitches[pos.string - 1] + pos.fret != n.pitch:
            raise ValueError("Diteggiatura non verificata.")
    if recording:
        # A pitch-only correction should keep the actual attacks, releases and dynamics.
        if len(notes) == len(recording["notes"]) and all(
            old["events"] == new["events"] for old, new in zip(grid["bars"], bars, strict=True)
        ):
            notes = [
                replace(Note(**old), pitch=new.pitch)
                for old, new in zip(recording["notes"], notes, strict=True)
            ]
        return RawPerformance(recording["duration"], notes), {**grid, "bars": bars}
    return RawPerformance(bars[-1]["end"], notes), dict(
        engine="Spartito", bpm=part.bpm, meter=part.meter, ppq=12, bars=bars
    )


def synthesize(performance, path, stop):
    import numpy as np
    import soundfile as sf

    rate = 22050
    with sf.SoundFile(path, "w", rate, 1, subtype="PCM_16") as out:
        for n in performance.notes:
            if stop.is_set():
                raise ValueError("Sintesi annullata.")
            out.seek(round(n.start * rate))
            size = round(n.end * rate) - out.tell()
            for offset in range(0, size, rate):
                samples = np.arange(offset, min(size, offset + rate))
                phase = 2 * np.pi * 440 * 2 ** ((n.pitch - 69) / 12) * samples / rate
                envelope = np.minimum(1, np.minimum(samples, size - 1 - samples) / 110)
                out.write(
                    envelope
                    * (0.45 * np.sin(phase) + 0.23 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase))
                )
        if out.tell() < round(performance.duration * rate):
            out.seek(round(performance.duration * rate) - 1)
            out.write(np.zeros(1))
