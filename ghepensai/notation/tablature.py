"""Diteggiatura monofonica a costo minimo. Corda 1 = la più acuta."""

from typing import NamedTuple


class Tuning(NamedTuple):
    name: str
    labels: tuple[str, ...]
    pitches: tuple[int, ...]


TUNINGS = {
    "standard": Tuning("Standard", ("G", "D", "A", "E"), (43, 38, 33, 28)),
    "drop_d": Tuning("Drop D", ("G", "D", "A", "D"), (43, 38, 33, 26)),
    "eb": Tuning("Mi♭", ("Gb", "Db", "Ab", "Eb"), (42, 37, 32, 27)),
}


class Position(NamedTuple):
    string: int
    fret: int


def _movement(a: Position, b: Position) -> float:
    # Una corda a vuoto lascia libera la mano di cambiare posizione.
    distance = abs(a.fret - b.fret) if a.fret and b.fret else 0
    return abs(a.string - b.string) * 0.6 + 0.2 * distance + max(0, distance - 3)


def fingering(notes: list[dict], tuning: Tuning, frets: int = 20) -> list[Position | None]:
    result = [None] * len(notes)
    costs = {}
    back = []

    def finish(end):
        if costs:
            current = min(costs, key=costs.get)
            for i, links in enumerate(reversed(back), 1):
                result[end - i] = current
                current = links[current]
        costs.clear()
        back.clear()

    for i, note in enumerate(notes):
        if i and note["start"] - notes[i - 1]["end"] >= 0.75:
            finish(i)
        candidates = {}
        links = {}
        for string, pitch in enumerate(tuning.pitches, 1):
            fret = note["pitch"] - pitch
            if not 0 <= fret <= frets:
                continue
            pos = Position(string, fret)
            cost, parent = min(
                ((value + _movement(prev, pos), prev) for prev, value in costs.items()),
                default=(0, None),
            )
            candidates[pos] = cost + 0.14 * fret + 0.25 * max(0, fret - 7)
            links[pos] = parent
        if not candidates:
            finish(i)
            continue
        back.append(links)
        costs = candidates
    finish(len(notes))
    return result


def text_tab(score: dict, tuning: Tuning) -> str:
    notes = score["notes"]
    positions = fingering(notes, tuning)
    if rhythm := score.get("rhythm"):
        lines = [f"{score['title']} — Basso · {tuning.name} · {rhythm['meter']}/4 · {rhythm['bpm']} BPM",
                 "P = pausa, ~ = legatura, ? = fuori estensione, . = punto, T = terzina"]
        for number, bar in enumerate(rhythm["bars"], 1):
            lines.append(f"\nBattuta {number} · {bar['start']:.2f} s")
            rows = [[] for _ in tuning.labels]
            durations = []
            for event in bar["events"]:
                idx = event["note"]
                label = event["label"]
                pos = positions[idx] if idx is not None else None
                durations.append(("P" + label if idx is None else label).center(7))
                for string, row in enumerate(rows, 1):
                    cell = ""
                    if pos and pos.string == string:
                        cell = ("~" if event["tied"] else "") + str(pos.fret)
                    elif idx is not None and not pos and string == 1:
                        cell = "?"
                    row.append(cell.center(7, "-"))
            for name, row in zip(tuning.labels, rows):
                lines.append(f"{name:>2}|" + "".join(row) + "|")
            lines.append("   " + "".join(durations))
        return "\n".join(lines) + "\n"
    lines = [
        f"{score['title']} — Basso · {tuning.name} · 20 tasti",
        "Una colonna per nota, senza durate. ? = fuori estensione.",
    ]
    for start in range(0, len(notes), 16):
        seconds = notes[start]["start"]
        lines.extend(["", f"{int(seconds // 60)}:{seconds % 60:06.3f}"])
        for string, label in enumerate(tuning.labels, 1):
            cells = []
            for pos in positions[start:start + 16]:
                value = "?" if pos is None else str(pos.fret) if pos.string == string else ""
                cells.append(value.center(4, "-"))
            lines.append(f"{label:>2}|" + "".join(cells) + "|")
    return "\n".join(lines) + "\n"
