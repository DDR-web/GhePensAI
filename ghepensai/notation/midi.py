"""Standard MIDI File tipo 0, basso elettrico, un millisecondo per tick."""

from pathlib import Path
from struct import pack

from .bass import RawPerformance


def _delta(value: int) -> bytes:
    if not 0 <= value <= 0x0FFFFFFF:
        raise ValueError("Intervallo MIDI non valido")
    data = [value & 127]
    while value := value >> 7:
        data.append(128 | (value & 127))
    return bytes(reversed(data))


def write_midi(performance: RawPerformance, path: Path) -> None:
    track = bytearray.fromhex("00 FF 51 03 07 A1 20 00 C0 21")
    last = 0
    for note in performance.notes:
        start, end = round(note.start * 1000), round(note.end * 1000)
        track.extend(_delta(start - last))
        track.extend((0x90, note.pitch, note.velocity))
        track.extend(_delta(end - start))
        track.extend((0x80, note.pitch, 0))
        last = end
    track.extend(_delta(round(performance.duration * 1000) - last))
    track.extend(b"\xff\x2f\x00")
    header = pack(">4sIHHH4sI", b"MThd", 6, 0, 1, 500, b"MTrk", len(track))
    path.write_bytes(header + track)
