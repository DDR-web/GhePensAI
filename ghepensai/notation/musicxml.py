"""MusicXML 4.0 per basso elettrico monofonico, scritto un'ottava sopra il suono."""
from xml.etree import ElementTree as ET

from .tablature import fingering

# Durata in dodicesimi di quarto, tipo, punto, terzina.
FIGURES = {
    48: ("whole", False, False), 36: ("half", True, False), 24: ("half", False, False),
    18: ("quarter", True, False), 12: ("quarter", False, False), 9: ("eighth", True, False),
    8: ("quarter", False, True), 6: ("eighth", False, False), 4: ("eighth", False, True),
    3: ("16th", False, False), 2: ("16th", False, True), 1: ("32nd", False, True),
}


def figures(length):
    while length:
        ticks = length if length in FIGURES else next(k for k in FIGURES if k < length)
        yield ticks
        length -= ticks


def child(parent, tag, value=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if value is not None:
        node.text = str(value)
    return node


def musicxml(score, tuning):
    rhythm = score["rhythm"]
    positions = fingering(score["notes"], tuning)
    root = ET.Element("score-partwise", version="4.0")
    child(root, "movement-title", "".join(c for c in score["title"] if ord(c) >= 32))
    meta = child(child(root, "part-list"), "score-part", id="P1")
    child(meta, "part-name", "Basso elettrico · " + tuning.name)
    instrument = child(meta, "score-instrument", id="P1-I1")
    child(instrument, "instrument-name", "Electric Bass")
    child(instrument, "instrument-sound", "pluck.bass.electric")
    midi = child(meta, "midi-instrument", id="P1-I1")
    child(midi, "midi-channel", 1)
    child(midi, "midi-program", 34)
    part = child(root, "part", id="P1")
    for number, bar in enumerate(rhythm["bars"], 1):
        measure = child(part, "measure", number=str(number))
        if number == 1:
            attr = child(measure, "attributes")
            child(attr, "divisions", rhythm["ppq"])
            time = child(attr, "time")
            child(time, "beats", rhythm["meter"])
            child(time, "beat-type", 4)
            clef = child(attr, "clef")
            child(clef, "sign", "F")
            child(clef, "line", 4)
            trans = child(attr, "transpose")
            child(trans, "chromatic", 0)
            child(trans, "octave-change", -1)
            direction = child(measure, "direction", placement="above")
            mark = child(child(direction, "direction-type"), "metronome")
            child(mark, "beat-unit", "quarter")
            child(mark, "per-minute", rhythm["bpm"])
            child(direction, "sound", tempo=str(rhythm["bpm"]))
        accidentals = set()
        for j, event in enumerate(bar["events"]):
            idx = event["note"]
            following = bar["events"][j + 1:j + 2]
            if not following and number < len(rhythm["bars"]):
                following = rhythm["bars"][number]["events"][:1]
            parts = list(figures(event["length"]))
            for k, ticks in enumerate(parts):
                note = child(measure, "note")
                ties = []
                pos = None
                if idx is None:
                    child(note, "rest")
                else:
                    pos = positions[idx]
                    key = score["notes"][idx]["pitch"]
                    pitch = child(note, "pitch")
                    child(pitch, "step", "CCDDEFFGGAAB"[key % 12])
                    if key % 12 in (1, 3, 6, 8, 10):
                        child(pitch, "alter", 1)
                    child(pitch, "octave", key // 12)
                    if event["tied"] or k:
                        ties.append("stop")
                    if k + 1 < len(parts) or (following and following[0]["tied"]):
                        ties.append("start")
                child(note, "duration", ticks)
                for tie in ties:
                    child(note, "tie", type=tie)
                kind, dotted, triplet = FIGURES[ticks]
                child(note, "type", kind)
                if dotted:
                    child(note, "dot")
                if idx is not None and "stop" not in ties:
                    sharp = key % 12 in (1, 3, 6, 8, 10)
                    natural = key - int(sharp)
                    if sharp and natural not in accidentals:
                        child(note, "accidental", "sharp")
                        accidentals.add(natural)
                    elif not sharp and natural in accidentals:
                        child(note, "accidental", "natural")
                        accidentals.remove(natural)
                if triplet:
                    mod = child(note, "time-modification")
                    child(mod, "actual-notes", 3)
                    child(mod, "normal-notes", 2)
                if ties or pos:
                    notation = child(note, "notations")
                    for tie in ties:
                        child(notation, "tied", type=tie)
                    if pos:
                        tech = child(notation, "technical")
                        child(tech, "string", pos.string)
                        child(tech, "fret", pos.fret)
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
