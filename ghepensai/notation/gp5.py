"""Esportazione Guitar Pro 5.1 per basso monofonico a quattro corde."""

from io import BytesIO

import guitarpro
from guitarpro import models as gp

from .musicxml import figures
from .tablature import DEFAULT_FRETS, fingering


def gp5(score, tuning) -> bytes:
    rhythm = score["rhythm"]
    positions = fingering(score["notes"], tuning, frets=DEFAULT_FRETS)
    # GP5 usa stringhe Windows con lunghezza limitata a un byte.
    title = score["title"].replace("⧸", "/").encode("cp1252", "replace")[:255].decode("cp1252")
    song = gp.Song(title=title, tempo=round(rhythm["bpm"]))
    track = song.tracks[0]
    track.name = "Basso - " + tuning.name.replace("♭", "b")
    track.channel.instrument = 33  # General MIDI, Electric Bass (finger), base zero
    track.fretCount = DEFAULT_FRETS
    track.strings = [gp.GuitarString(i, pitch) for i, pitch in enumerate(tuning.pitches, 1)]
    unit = gp.Duration.quarterTime // rhythm["ppq"]
    start = gp.Duration.quarterTime
    for number, bar in enumerate(rhythm["bars"], 1):
        if number > 1:
            song.newMeasure()
        measure = track.measures[-1]
        measure.header.number = number
        measure.header.start = start
        measure.header.timeSignature.numerator = rhythm["meter"]
        voice = measure.voices[0]
        for event in bar["events"]:
            idx = event["note"]
            pos = positions[idx] if idx is not None else None
            for part, ticks in enumerate(figures(event["length"])):
                duration = gp.Duration.fromTime(ticks * unit)
                beat = gp.Beat(voice, duration=duration, start=start, status=gp.BeatStatus.rest)
                if pos:
                    beat.status = gp.BeatStatus.normal
                    kind = gp.NoteType.tie if part or event["tied"] else gp.NoteType.normal
                    beat.notes.append(gp.Note(
                        beat, string=pos.string, value=pos.fret, type=kind,
                        velocity=score["notes"][idx]["velocity"],
                    ))
                elif idx is not None and not part:
                    beat.text = f"Fuori estensione: MIDI {score['notes'][idx]['pitch']}"
                voice.beats.append(beat)
                start += duration.time
    stream = BytesIO()
    guitarpro.write(song, stream, version=(5, 1, 0))
    return stream.getvalue()
