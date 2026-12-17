"""Griglia locale. Un quarto vale 12 unità, divisibili per 3 e per 4."""
from collections import Counter

import numpy as np

from .bass import RawPerformance

PPQ = 12


def _grid(beats, downbeats, duration):
    beats = np.asarray(beats, dtype=float)
    beats = beats[np.isfinite(beats) & (beats >= 0) & (beats <= duration)]
    # Risolvi solo coppie isolate con pulsazioni affidabili ai due lati.
    diffs = np.diff(beats)
    valid = diffs[diffs >= 0.1]
    if len(valid) >= 3 and np.all(diffs >= 0):
        remove = []
        for i in np.flatnonzero(diffs < 0.1):
            if i == 0 or i + 2 >= len(beats) or min(diffs[i-1], diffs[i+1]) < 0.1:
                continue
            nearby = diffs[max(0, i-4):i+5]
            period = np.median(nearby[nearby >= 0.1])
            target = (beats[i-1] + beats[i+2]) / 2
            errors = abs(beats[i:i+2] - target)
            if abs(target - beats[i-1] - period) < 0.16 * period and min(errors) < 0.12 * period:
                remove.append(i + int(np.argmax(errors)))
        beats = np.delete(beats, remove)
    if len(beats) < 3 or np.min(np.diff(beats)) < 0.1:
        return None
    periods = np.diff(beats)
    period = float(np.median(periods))
    # Sul basso solo il tracker può saltare un battito su due per intere frasi.
    # Interpola solo se entrambe le pulsazioni ricorrono nel brano.
    half = np.abs(periods / period - 0.5) < 0.06
    if half.mean() > 0.2:
        period /= 2
    doubles = np.abs(periods / period - 2) < 0.16
    if doubles.mean() < 0.65:
        beats = np.sort(np.r_[beats, beats[:-1][doubles] + periods[doubles] / 2])
    indices = np.rint(np.interp(downbeats, beats, np.arange(len(beats))))
    down = sorted({int(i) for i, d in zip(indices, downbeats)
                   if np.isfinite(d) and abs(beats[int(i)] - d) < 0.1})
    intervals = np.diff(down).tolist()
    meter = 3 if intervals.count(3) > max(1, len(intervals) / 2) else 4
    # Scegli la fase che concorda con più inizi battuta, ignorando falsi accenti.
    phase = Counter(i % meter for i in down).most_common(1)[0][0] if down else 0
    left = float(np.median(np.diff(beats[:5])))
    right = float(np.median(np.diff(beats[-5:])))
    while beats[0] + left * phase > 0.045:
        phase -= meter
    before = beats[0] + np.arange(phase, 0) * left
    grid = np.r_[before, beats]
    if grid[0] > 0:
        grid[0] = 0
    extra = max(0, int(np.ceil((duration - grid[-1]) / right)))
    extra += (1 - len(grid) - extra) % meter
    grid = np.r_[grid, grid[-1] + np.arange(1, extra + 1) * right]
    return grid, meter


def duration_label(ticks):
    names = {48: "1", 36: "1/2.", 24: "1/2", 18: "1/4.", 12: "1/4",
             9: "1/8.", 8: "1/4T", 6: "1/8", 4: "1/8T", 3: "1/16"}
    if ticks in names:
        return names[ticks]
    from fractions import Fraction
    return str(Fraction(ticks, 48))


def quantize(performance: RawPerformance, beats, downbeats, engine):
    result = _grid(beats, downbeats, performance.duration)
    if result is None:
        return None
    grid, meter = result
    bars = []
    for i in range(0, len(grid) - 1, meter):
        bars.append(dict(start=max(0., float(grid[i])), end=float(grid[i + meter]),
                         beats=grid[i:i + meter + 1].tolist(), events=[]))
    notes = performance.notes
    axis = np.arange(len(grid))
    starts = np.interp([n.start for n in notes], grid, axis)
    ends = np.interp([n.end for n in notes], grid, axis)
    # Richiedi due attacchi interni coerenti per preferire la terzina.
    groups = {}
    for value in starts:
        groups.setdefault(int(value), []).append(value % 1)
    triplets = {i for i, offsets in groups.items()
                if all(any(abs(x - k / 3) < 0.066 for x in offsets) for k in (1, 2))}

    def snap(value, step):
        return round(value * PPQ / step) * step

    steps = [4 if int(x) in triplets else 3 for x in starts]
    onsets = [snap(x, step) for x, step in zip(starts, steps)]
    limit = (len(grid) - 1) * PPQ
    # Raffina localmente quando due attacchi cadono nella stessa cella.
    for i in range(len(onsets) - 1, -1, -1):
        onsets[i] = min(onsets[i], limit - 1)
        limit = onsets[i]
    for i, tick in enumerate(onsets):
        onsets[i] = max(tick, onsets[i - 1] + 1 if i else 0)
    width = meter * PPQ
    total = len(bars) * width
    if onsets and onsets[-1] >= total:
        return None
    cursor = 0

    def append(start, end, note):
        while start < end:
            bar, offset = divmod(start, width)
            length = min(width - offset, end - start)
            # Esplicita le figure composte con una legatura anziché 5/16, 7/16…
            if length % 3 == 0:
                length = next(v for v in (48, 36, 24, 18, 12, 9, 6, 3) if v <= length)
            tied = note is not None and start > onsets[note]
            bars[bar]["events"].append(dict(note=note, offset=offset, length=length,
                                             label=duration_label(length), tied=tied))
            start += length

    for i, start in enumerate(onsets):
        following = onsets[i + 1] if i + 1 < len(notes) else total
        stop = min(following, max(start + steps[i], snap(ends[i], steps[i])))
        if following - stop <= 1:
            stop = following
        append(cursor, start, None)
        append(start, stop, i)
        cursor = stop
    append(cursor, total, None)
    return dict(engine=engine, bpm=round(float(60 / np.median(np.diff(grid))), 1),
                meter=meter, ppq=PPQ, bars=bars)
