"""Trascrizione monofonica di uno stem di basso, senza quantizzazione."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import find_peaks, resample_poly

from .pitch import HIGH, HOP, LOW, RATE, Check, Tracker, pyin


@dataclass(frozen=True)
class Note:
    pitch: int
    start: float
    end: float
    velocity: int
    confidence: float


@dataclass(frozen=True)
class RawPerformance:
    duration: float
    notes: list[Note]


def prepare(samples: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if rate <= 0 or x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Campioni o frequenza di campionamento non validi")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        x = resample_poly(x, RATE, rate)
    return x / max(float(np.max(np.abs(x))), 1e-4)


def attacks(x: np.ndarray, check: Check) -> tuple[np.ndarray, np.ndarray]:
    """Flusso spettrale positivo, indipendente dal cambio di altezza."""
    width = 4 * HOP
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[::HOP]
    energy = np.sqrt(np.einsum("ij,ij->i", frames, frames) / width)
    flux = np.empty(len(frames))
    for start in range(0, len(frames), 800):
        check()
        batch = frames[max(0, start - 1) : start + 800]
        spectrum = np.abs(np.fft.rfft(batch * np.hanning(width), axis=1))
        delta = np.diff(np.log1p(spectrum), axis=0).clip(min=0).sum(axis=1)
        flux[max(start, 1) : start + 800] = delta
    flux[0] = 0
    baseline = median_filter(flux, size=17)
    peaks, _ = find_peaks(flux, distance=5, height=baseline * 3 + 5, prominence=5)
    peaks = peaks[(peaks >= 2) & (peaks + 2 < len(energy))]
    return energy, peaks[energy[peaks + 2] > 0.4 * energy[peaks - 2]]


def correct_octave(pitch: int, audio: np.ndarray, tuning: float = 0.0) -> int:
    """Recupera una fondamentale attenuata se sono presenti anche armoniche dispari."""
    if pitch - 12 < LOW or len(audio) < RATE * 0.075:
        return pitch
    x = audio[:4096]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=8192))
    sub = 440 * 2 ** ((pitch + tuning - 81) / 12)

    # Su note brevi i fianchi della seconda armonica entrano nelle finestre
    # adiacenti. Occorrono due massimi locali, non solo energia nelle bande.
    def peak(harmonic: int) -> float:
        center = round(harmonic * sub * 8192 / RATE)
        radius = max(1, round(center * 0.035))
        band = spectrum[center - radius - 1 : center + radius + 2]
        i = int(band.argmax())
        return float(band[i]) if 0 < i < len(band) - 1 else 0.0

    main = peak(2)
    if main and peak(1) > 0.12 * main and peak(3) > 0.13 * main:
        # Conferma la periodicità prima di dimezzare una frequenza stabile.
        if short_pitch(x, tuning)[0] == pitch - 12:
            return pitch - 12
    return pitch


def short_pitch(x: np.ndarray, tuning: float = 0.0) -> tuple[int, float]:
    """Autocorrelazione normalizzata per attacchi più brevi della finestra pYIN."""
    y = resample_poly(x, 1, 4)
    y -= y.mean()
    lag = min(len(y) // 2, 148)
    if lag < 12:
        return 0, 0
    power = np.concatenate(([0.0], np.cumsum(y.astype(float) ** 2)))
    corr = np.correlate(y, y, mode="full")[len(y) - 1 : len(y) + lag]
    norm = np.sqrt((power[-1] - power[: lag + 1]) * power[::-1][: lag + 1])
    corr = corr / norm.clip(min=1e-8)
    peaks, _ = find_peaks(corr, height=0.72)
    peaks = peaks[peaks >= 10]
    if not len(peaks):
        return 0, 0
    k = peaks[np.argmax(corr[peaks] >= corr[peaks].max() - 0.08)]
    a, b, c = corr[k - 1 : k + 2]
    period = k + 0.5 * (a - c) / (a - 2 * b + c)
    key = round(69 + 12 * np.log2(4000 / period / 440) - tuning)
    return (key, float(b)) if LOW <= key <= HIGH else (0, 0)


def _tuning_offset(pitches: np.ndarray, prob: np.ndarray) -> float:
    """Scarto comune in semitoni. La media circolare evita il salto a ±50 cent."""
    reliable = pitches[(prob >= 0.5) & (pitches > 0)]
    if len(reliable) < 300:
        return 0.0
    # Servono più note e stime concordi in due porzioni della registrazione.
    phases = np.exp(2j * np.pi * reliable)
    center = phases.mean()
    offset = float(np.angle(center) / (2 * np.pi))
    if not 0.12 <= abs(offset) <= 0.47:
        return 0.0
    for part in np.array_split(phases, 2):
        estimate = part.mean()
        if abs(estimate) < 0.70 or abs(np.angle(estimate) / (2 * np.pi) - offset) > 0.08:
            return 0.0
    _, counts = np.unique(np.rint(reliable - offset), return_counts=True)
    return offset if np.count_nonzero(counts >= 20) >= 3 else 0.0


def segment(x: np.ndarray, pitches: np.ndarray, prob: np.ndarray, check: Check) -> list[Note]:
    energy, peaks = attacks(x, check)
    n = len(energy)
    pitches = median_filter(pitches[:n].astype(float), size=5)
    prob = prob[:n].copy()
    tuning = _tuning_offset(pitches, prob)
    pitches[pitches > 0] -= tuning
    local = maximum_filter1d(energy, size=201)
    voiced = (energy > np.maximum(0.002, local * 0.035)) & (prob >= 0.10)
    keys = np.where(voiced, np.rint(pitches), 0).astype(int)
    keys[(keys < LOW) | (keys > HIGH)] = 0
    keys = median_filter(keys, size=5)
    # Il pitch è meno stabile vicino ai transienti. Usa il centro di ogni
    # attacco breve, conservando i cambi legati nelle frasi più lunghe.
    for a, b in zip(peaks, [*peaks[1:], n]):
        check()
        if b == n:
            tail_silence = np.flatnonzero(energy[a:b] > 0.002)
            if len(tail_silence):
                b = a + int(tail_silence[-1]) + 1
        if b - a < 5 or energy[a:b].max() < 0.01:
            continue
        if b - a <= 16:
            center = slice(a + 2, b - 1)
            best = a + 2 + np.argmax(prob[center])
            key = keys[best]
            if not key or prob[best] < 0.25:
                fallback, score = short_pitch(x[(a + 1) * HOP : b * HOP], tuning)
                if fallback:
                    key = fallback
                    prob[a:b] = score
            if key:
                keys[a:b] = key
        else:
            active = np.flatnonzero(keys[a : a + 8])
            if len(active):
                keys[a : a + active[0]] = keys[a + active[0]]
            # Una finestra centrata può anticipare di alcuni frame la nota seguente.
            if b < n and keys[b] and keys[b - 1] == keys[b] and keys[b - 6] != keys[b]:
                keys[b - 5 : b] = keys[b - 6]
            tail = np.flatnonzero(keys[b - 8 : b])
            if len(tail) and energy[b - 3] > 0.1 * energy[a:b].max():
                keys[b - 8 + tail[-1] : b] = keys[b - 8 + tail[-1]]
    boundaries = set(np.flatnonzero(np.diff(keys)) + 1) | set(peaks)
    cuts = sorted({0, n, *boundaries})
    notes = []
    for a, b in zip(cuts, cuts[1:]):
        check()
        if b - a < 4 or keys[a] == 0:
            continue
        key = correct_octave(int(keys[a]), x[a * HOP : b * HOP], tuning)
        velocity = int(np.clip(127 * np.sqrt(energy[a:b].max()), 1, 127))
        notes.append(
            Note(
                key,
                float(a / 100),
                min(float(b / 100), len(x) / RATE),
                velocity,
                float(np.clip(np.median(prob[a:b]), 0, 1)),
            )
        )
    notes = clean_tails(notes, peaks, pitches, energy)
    notes = refine_attacks(notes, peaks, energy, pitches, check)
    notes = recover_gaps(notes, energy, pitches, x, check, tuning)
    notes = _articulations(notes, x, energy, peaks, pitches, tuning, check)
    return refine_transients(notes, x, energy, peaks, tuning, check)


def _spectrum(x, a, b):
    window = x[a * HOP:b * HOP]
    return np.abs(np.fft.rfft(window * np.hanning(len(window)), n=RATE))[:1200]


def _slap_pitch(spectrum, tuning):
    """Cerca una serie di almeno tre parziali, anche senza fondamentale."""
    # Un transiente a banda larga può produrre allineamenti casuali.
    if np.median(spectrum) >= .1 * spectrum.max():
        return 0
    peaks, _ = find_peaks(spectrum, distance=20, height=.15 * spectrum.max())
    if len(peaks) < 3:
        return 0
    keys = np.arange(LOW, HIGH + 1)
    frequencies = 440 * 2 ** ((keys + tuning - 69) / 12)
    partials = frequencies[:, None] * np.arange(1, 7)
    error = np.abs(partials[:, :, None] - peaks)
    weight = np.maximum(0, 1 - error / np.maximum(6, partials[:, :, None] * .03))
    scores = (weight * spectrum[peaks]).max(axis=2)
    scores[(scores > 0).sum(axis=1) < 3] = 0
    best = scores.sum(axis=1).argmax()
    if scores[best].sum() < 1.55 * spectrum.max():
        return 0
    return int(keys[best])


def _harmonic_pitch(spectrum, previous, tuning):
    """Isola un armonico suonato sopra la risonanza della corda precedente."""
    fresh = np.maximum(0, spectrum - previous)
    peak = int(fresh.argmax())
    if peak < 140 or fresh[peak] < .5 * spectrum.max():
        return 0
    key = round(69 + 12 * np.log2(peak / 440) - tuning)
    if not LOW <= key <= HIGH:
        return 0
    if (fresh[:peak - 18].max() > .35 * fresh[peak]
            or fresh[2 * peak - 6:2 * peak + 7].max() < .08 * fresh[peak]):
        return 0
    return key


def _residual(left: Note, note: Note, right: Note, energy, x, tuning: float) -> bool:
    """Una risonanza già presente nella coda può sembrare un nuovo attacco."""
    a, b = round(note.start * 100), round(note.end * 100)
    if (a < 8 or not 8 <= b - a <= 24
            or a - round(left.end * 100) > 12 or round(right.start * 100) - b > 10):
        return False
    z = round(right.start * 100)
    # L'RMS è centrato su 40 ms. Escludi la salita del pizzicato successivo.
    level = energy[a:min(b, z - 2)].max()
    left_level = energy[round(left.start * 100):round(left.end * 100)].max()
    right_level = energy[z:round(right.end * 100)].max()
    if level >= .30 * min(left_level, right_level) or level > 1.5 * energy[a - 4:a + 1].min():
        return False
    # Anche un attacco piano può rinnovare una sola parziale.
    before = np.abs(_partials(x, a - 4, note.pitch + tuning))
    after = np.abs(_partials(x, a + 4, note.pitch + tuning))
    return bool((after - before).max() < .30 * before.max())


def _close_voiced_gap(left: Note, right: Note, energy, x, peaks, tuning: float) -> tuple[Note, Note]:
    """Ricostruisci il confine quando il tracker si interrompe ma il suono continua."""
    b, z = round(left.end * 100), round(right.start * 100)
    if not 6 <= z - b <= 14:
        return left, right
    floor = energy[b:z].min()
    left_level = energy[round(left.start * 100):b].max()
    right_level = energy[z:round(right.end * 100)].max()
    if floor < max(.002, .25 * left_level, .25 * right_level):
        return left, right
    key, _ = short_pitch(x[(b + 1) * HOP:(z + 2) * HOP], tuning)
    # Un attacco vicino alla seconda nota ne conferma la posizione.
    i = bisect_left(peaks, z - 3)
    on_time = i < len(peaks) and peaks[i] <= z + 3
    expected = left.pitch if on_time else right.pitch
    if key and key != expected:
        return left, right
    if not key:
        # Se le due corde si sovrappongono, l'autocorrelazione può fallire.
        # Richiedi comunque parziali udibili sopra il rumore di fondo.
        center = (b + z) // 2
        window = x[(center - 4) * HOP:(center + 4) * HOP]
        rms = np.sqrt(np.mean(window ** 2))
        partials = _partials(x, center, expected + tuning)
        if np.linalg.norm(partials) < .25 * (4 * HOP) * rms or (not on_time and floor < .5 * left_level):
            return left, right
    if on_time:
        return replace(left, end=right.start), right
    return left, replace(right, start=left.end)


def _short_rest(note: Note, following: Note, energy: np.ndarray) -> Note:
    """Cerca uno stacco breve tra due suoni, senza toccare le pause già presenti."""
    a, b = round(note.start * 100), round(note.end * 100)
    z = round(following.start * 100)
    if z - b >= 8 or z - a < 20:
        return note

    # L'RMS è centrato su 40 ms. Il nucleo della pausa esclude i due
    # frame per lato che possono contenere ancora parte delle note.
    right = energy[z:min(z + 8, round(following.end * 100))].mean()
    if right <= .006 or energy[z - 6:z - 2].max() >= .30 * right:
        return note
    for end in range(z - 8, max(z - 15, a + 6), -1):
        left = energy[end - 6:end - 1].mean()
        if not energy[end - 1] >= .6 * left > energy[end]:
            continue
        # Entrambe le note devono emergere nettamente sul residuo. Un
        # singolo minimo nel tremolo non costituisce uno smorzamento.
        level = min(left, right)
        core = energy[end + 2:z - 2]
        if (level > .006 and core.mean() < .18 * level and core.max() < .30 * level
                and energy[end:z - 2].max() <= .65 * left):
            return replace(note, end=end / 100)
    return note


def refine_releases(notes, energy, check):
    """Taglia il residuo debole dopo uno smorzamento netto e persistente."""
    result = []
    for i, note in enumerate(notes):
        check()
        a, b = round(note.start * 100), round(note.end * 100)
        z = round(notes[i + 1].start * 100) if i + 1 < len(notes) else len(energy)
        if b - a >= 16 and i + 1 < len(notes):
            # Cerca lo smorzamento anche se il pitch prosegue fino al prossimo
            # attacco. La discesa deve essere rapida e il livello restare basso.
            level = energy[a:b - 2].max()
            active = np.flatnonzero(energy[a:z - 2] >= .35 * level)
            if len(active):
                end = a + int(active[-1]) + 1
                if (end >= a + 8 and 0 < b - end <= 25 and z - end >= 12
                        and energy[end - 5:end].max() >= .4 * level
                        and energy[end + 2:end + 7].mean() <= .21 * level):
                    note = replace(note, end=end / 100)
        elif b - a >= 10 and z - b >= 3:
            level = energy[a:b].max()
            active = np.flatnonzero(energy[a:b] >= .22 * level)
            if len(active):
                end = a + int(active[-1]) + 1
                if (end >= a + 7 and b - end >= 3 and z - end >= 8
                        and energy[end - 5:end].max() >= .5 * level
                        and energy[end:z - 2].max() < .25 * level):
                    note = replace(note, end=end / 100)
        if i + 1 < len(notes):
            note = _short_rest(note, notes[i + 1], energy)
        result.append(note)
    return result


def refine_transients(notes, x, energy, peaks, tuning, check):
    """Controlla i transienti sul segnale originale dopo la segmentazione."""
    starts = [round(n.start * 100) for n in notes]
    result = list(notes)
    recovered = []
    events = [int(p) for p in peaks]
    if (not events or events[0] >= 12) and energy[:3].max() > .025:
        events.insert(0, 0)
    for a, z in zip(events, [*events[1:], len(energy) - 1]):
        check()
        if z - a < 11:
            continue
        i = bisect_left(starts, a - 4)
        b = min(a + 13, z)
        spectrum = _spectrum(x, a + 2, b)
        if i < len(starts) and starts[i] <= a + 5:
            if a >= 14 and z - a >= 20:
                key = _harmonic_pitch(spectrum, _spectrum(x, a - 13, a - 2), tuning)
                base = round(440 * 2 ** ((result[i].pitch + tuning - 69) / 12))
                if (key >= result[i].pitch + 10
                        and spectrum[base - 5:base + 6].max() < .15 * spectrum.max()
                        and (key - result[i].pitch != 12 or
                             spectrum[3 * base - 5:3 * base + 6].max(initial=0) < .25 * spectrum.max())):
                    result[i] = replace(result[i], pitch=key)
            continue
        if i and result[i - 1].end > (a + 3) / 100:
            continue
        level = float(energy[a:b].max())
        if level < .025 or (a and energy[a - 2] > .7 * level):
            continue
        key = _slap_pitch(spectrum, tuning)
        if not key:
            continue
        start = max(a / 100, result[i - 1].end if i else 0)
        if i < len(starts) and starts[i] < b and result[i].pitch == key:
            result[i] = replace(result[i], start=start)
            starts[i] = round(start * 100)
            continue
        stop = min(z, a + 25, starts[i] if i < len(starts) else z)
        quiet = np.flatnonzero(energy[a + 6:stop] < .18 * level)
        if len(quiet):
            stop = a + 6 + int(quiet[0])
        if stop / 100 - start >= .07:
            velocity = int(np.clip(127 * np.sqrt(level), 1, 127))
            recovered.append(Note(key, start, stop / 100, velocity, .5))
    if recovered:
        result.extend(recovered)
        result.sort(key=lambda note: note.start)
    separated = []
    for i, note in enumerate(result):
        check()
        if 0 < i < len(result) - 1 and _residual(
            result[i - 1], note, result[i + 1], energy, x, tuning
        ):
            continue
        if separated:
            separated[-1], note = _close_voiced_gap(separated[-1], note, energy, x, peaks, tuning)
        separated.append(note)
    return refine_releases(separated, energy, check)


def _partials(x: np.ndarray, frame: int, key: float) -> np.ndarray:
    """Ampiezza e fase delle prime quattro armoniche su 80 ms."""
    start = (frame - 4) * HOP
    size = 8 * HOP
    y = x[start:start + size]
    freq = 440 * 2 ** ((key - 69) / 12)
    phase = (2j * np.pi * freq / RATE) * np.arange(size)
    return np.exp(phase * np.arange(1, 5)[:, None]) @ (y * np.hanning(size))


def _new_pluck(x: np.ndarray, frame: int, key: float) -> bool:
    # Il tremolo modula il volume ma conserva le relazioni di fase fra
    # armoniche. Un nuovo pizzicato cambia l'onda e rinnova le armoniche.
    before = _partials(x, frame - 5, key)
    after = _partials(x, frame + 6, key)
    left, right = np.abs(before), np.abs(after)
    if np.count_nonzero((right > right.max() * 0.12) & (right > left * 1.25)) < 2:
        return False
    if left.max() < right.max() * 0.2:
        return True
    # La fase assoluta varia con il tempo. Confronta le fasi relative
    # a una parziale presente in entrambe le finestre, anche se manca la F0.
    weights = np.minimum(left / left.max(), right / right.max())
    anchor = int(np.argmax(weights))
    angles = np.angle(after * before.conj())
    relative = (anchor + 1) * angles - angles[anchor] * np.arange(1, 5)
    return bool(np.any((weights > 0.1) & (np.cos(relative) < 0.65)))


def _continuous_decay(x, energy, frame: int, key: float) -> bool:
    """Verifica che il ciclo della corda continui attraverso un presunto attacco."""
    before = energy[frame - 6:frame]
    after = energy[frame:frame + 6]
    if after.max() >= before.max() or after[-2:].mean() > before[-2:].mean():
        return False
    # Un nuovo pizzicato anche debole tende a interrompere la periodicità.
    period = round(RATE / (440 * 2 ** ((key - 69) / 12)))
    center = frame * HOP
    left = x[center - 3 * HOP:center + 3 * HOP - period]
    right = x[center - 3 * HOP + period:center + 3 * HOP]
    return np.dot(left, right) > .85 * np.linalg.norm(left) * np.linalg.norm(right)


def _articulations(notes: list[Note], x, energy, peaks, pitches, tuning, check: Check) -> list[Note]:
    """Separa i riattacchi morbidi e riunisci le code interrotte dal tracker."""
    envelope = gaussian_filter1d(energy, 1.2)
    result = []
    attacks = {int(p) + delta for p in peaks for delta in range(-3, 4)}
    for note in notes:
        check()
        a, z = round(note.start * 100), round(note.end * 100)
        if (result and note.pitch == result[-1].pitch and result[-1].end == note.start
                and a - round(result[-1].start * 100) >= 8 and 6 <= z - a <= 16
                and note.velocity <= result[-1].velocity
                and not (note.confidence >= .8 and note.confidence > result[-1].confidence)
                and _continuous_decay(x, energy, a, note.pitch + tuning)):
            result[-1] = replace(result[-1], end=note.end)
            continue
        if result and note.pitch == result[-1].pitch and a not in attacks:
            prev = result[-1]
            end = round(prev.end * 100)
            if (a - end <= 8 and z - a <= 20 and end - round(prev.start * 100) >= 20
                    and note.velocity < 0.8 * prev.velocity
                    and np.all(np.abs(pitches[end:a] - note.pitch) < 1)):
                # Una breve perdita di confidenza non implica un nuovo attacco.
                falling = (envelope[a:z].max() <= envelope[end - 5:end].mean()
                           and envelope[end:a + 1].min() >= 0.5 * envelope[a:z].max())
                weak = note.velocity < 0.45 * prev.velocity and z - a > 10
                if falling or (weak and not _new_pluck(x, a, note.pitch + tuning)):
                    result[-1] = replace(prev, end=note.end)
                    continue
        # I minimi interni devono lasciare spazio per entrambe le finestre.
        if z - a >= 24:
            valleys, _ = find_peaks(-envelope[a:z], distance=12)
            for valley in valleys:
                if valley < 12 or z - a - valley < 12:
                    continue
                t = int(a + valley)
                floor = max(0.002, envelope[t])
                if (envelope[t + 4:t + 9].mean() < 1.35 * floor
                        or np.any(np.abs(pitches[t - 8:t + 9] - note.pitch) > 0.6)
                        or not _new_pluck(x, t, note.pitch + tuning)):
                    continue
                start = t / 100
                level = energy[t:t + 12].max()
                result.append(replace(note, end=start))
                note = replace(note, start=start, velocity=int(np.clip(127 * np.sqrt(level), 1, 127)))
        result.append(note)
    return result


def recover_gaps(notes: list[Note], energy, pitches, x, check: Check, tuning: float = 0.0) -> list[Note]:
    """Recupera attacchi interni scartati per bassa probabilità di voicing."""
    result = []
    for i, note in enumerate(notes):
        check()
        if i:
            left = notes[i - 1]
            a, z = round(left.end * 100), round(note.start * 100)
            if 16 <= z - a <= 45:
                gap = energy[a:z]
                level = gap.max()
                # Una coda senza nuova risalita non è una nota.
                if level > max(0.015, 1.5 * gap[0]):
                    key, score = short_pitch(x[a * HOP:z * HOP], tuning)
                    if (key and key not in (left.pitch, note.pitch)
                            and np.mean(np.abs(pitches[a:z] - key) < 0.5) >= 0.65):
                        start = a + int(np.argmax(gap >= 0.4 * level))
                        velocity = int(np.clip(127 * np.sqrt(level), 1, 127))
                        result.append(Note(key, start / 100, note.start, velocity, score))
        result.append(note)
    return result


def _attack_frame(a, floor, key, energy, pitches):
    """Cerca una risalita nei 160 ms precedenti senza attraversare una pausa."""
    left = max(floor, a - 16, 2)
    if left >= a:
        return a
    level = energy[left:a + 1].max()
    # Scorri a ritroso per fermarti sull'ultimo attacco, non su un rumore
    # percussivo che lo precede. Usa il primo superamento del 45% del picco.
    for t in range(a, left - 1, -1):
        if pitches[t] and abs(pitches[t] - key) > 2.5:
            break
        if energy[t] < 0.25 * level:
            break
        if (energy[t - 2:t].min() < 0.45 * level <= energy[t]
                and energy[min(t + 3, a)] >= 0.65 * level):
            return t - 1 if t > left and energy[t - 1] >= 0.45 * level else t
    return a


def refine_attacks(notes: list[Note], peaks, energy, pitches, check: Check) -> list[Note]:
    """Riallinea l'attacco acustico quando la fondamentale si stabilizza in ritardo."""
    result = []
    attacks = {int(p) + delta for p in peaks for delta in range(-2, 4)}
    for i, note in enumerate(notes):
        check()
        a, end = round(note.start * 100), round(note.end * 100)
        floor = round(result[-1].end * 100) if result else 0
        if result and floor == a:
            prev = result[-1]
            # In uno slide ogni semitono attraversato può sembrare un nuovo
            # tasto. Conserva gli estremi stabili e i pizzicati intermedi.
            direction = note.pitch - notes[i - 1].pitch
            if (abs(direction) == 1 and a not in attacks and end - a <= 18
                    and a >= 2 and end < len(pitches)):
                contour = direction * (pitches[a - 2:end + 1] - note.pitch)
                steps = np.diff(contour)
                if (contour[0] < -0.5 and contour[-1] >= 0.4
                        and steps.min() > -0.25 and steps.max() < 0.55
                        and np.count_nonzero(np.abs(contour) < 0.25) < 7):
                    result[-1] = replace(prev, end=note.end)
                    continue
            if (note.pitch == prev.pitch and end - a <= 8 and a >= 4
                    and energy[a:end].max() < energy[a - 4:a].mean()
                    and energy[end - 1] < 0.6 * energy[a]):
                result[-1] = replace(prev, end=note.end)
                continue
            # Oscillazione attorno al confine di arrotondamento fra due tasti.
            if (abs(note.pitch - prev.pitch) == 1 and end - a <= 20
                    and prev.confidence < 0.3 and note.confidence < 0.4 and a not in attacks
                    and np.median(np.abs(pitches[a:end] - prev.pitch)) < 0.72):
                result[-1] = replace(prev, end=note.end)
                continue
        # Un breve scivolamento può avere un pitch iniziale provvisorio.
        # Non assorbire legati stabili o un secondo pizzicato.
        if (result and a - floor <= 5 and a not in attacks
                and note.confidence >= 0.45 and end - a >= 18):
            head = result[-1]
            transition = slice(max(0, floor - 3), a + 3)
            distance = abs(head.pitch - note.pitch)
            slide = (distance == 2 and head.confidence < 0.5
                     and np.any(np.abs(pitches[transition] - (head.pitch + note.pitch) / 2) < 0.4)
                     and np.min(energy[transition]) > 0.45 * energy[a])
            if ((slide or head.confidence < 0.22) and floor - round(head.start * 100) <= 20
                    and distance <= 2 and energy[floor:a + 1].min() > 0.2 * energy[a]):
                result.pop()
                note = replace(note, start=head.start, velocity=max(note.velocity, head.velocity))
                a = round(note.start * 100)
                floor = round(result[-1].end * 100) if result else 0
        onset = _attack_frame(a, floor, note.pitch, energy, pitches)
        result.append(replace(note, start=onset / 100) if onset < a else note)
    return result


def clean_tails(notes: list[Note], peaks: np.ndarray, pitches=None, energy=None) -> list[Note]:
    """Scarta brevi derive di pitch in decadimento, preservando i riattacchi."""
    attacks = {int(p) + delta for p in peaks for delta in range(-2, 3)}
    # Un attacco molto incerto può assestarsi dopo pochi frame su un
    # semitono vicino. Mantieni il suo istante se non c'è un secondo attacco.
    stable = []
    for note in notes:
        if stable and round(note.start * 100) not in attacks:
            head = stable[-1]
            if (head.confidence < 0.2 and head.end - head.start <= 0.075
                    and note.start - head.end <= 0.015 and note.confidence >= 0.5
                    and note.end - note.start >= 0.13 and abs(head.pitch - note.pitch) == 1):
                stable.pop()
                note = replace(note, start=head.start, velocity=max(head.velocity, note.velocity))
        stable.append(note)
    kept = []
    for i, note in enumerate(stable):
        length = note.end - note.start
        weak_tail = (i > 0 and energy is not None and length <= 0.14
                     and note.start - stable[i - 1].end <= 0.035
                     and note.velocity < 0.58 * stable[i - 1].velocity
                     and stable[i - 1].end - stable[i - 1].start >= 0.4)
        if (length <= 0.115 or weak_tail) and round(note.start * 100) not in attacks:
            prev = stable[i - 1] if i else None
            if prev and note.start - prev.end <= 0.035:
                near = abs(note.pitch - prev.pitch) <= 2
                fades = note.velocity <= prev.velocity * 0.91
                sustained = prev.end - prev.start >= 0.15
                # Un legato può cambiare altezza senza un nuovo picco.
                # Richiedi una seconda altezza stabile e un inviluppo non in caduta.
                if (near and note.pitch != prev.pitch and length >= 0.069
                        and note.confidence >= 0.72 and note.velocity >= prev.velocity * 0.68):
                    a, b = round(note.start * 100), round(note.end * 100)
                    stable_pitch = pitches is None or np.mean(
                        np.abs(pitches[a+1:b-1] - note.pitch) < 0.32
                    ) >= 0.8
                    level = energy is None or np.mean(energy[b-3:b]) >= 0.78 * np.mean(energy[a:a+3])
                    if stable_pitch and level:
                        kept.append(note)
                        continue
                if (near and sustained and (fades or length <= 0.075)) or (
                    fades and (note.confidence < 0.45 or length < 0.065 or abs(note.pitch - prev.pitch) >= 11)
                ):
                    # Prolunga la nota solo se la coda è adiacente e vicina in altezza.
                    if near and kept and kept[-1] is prev:
                        kept[-1] = replace(prev, end=note.end)
                    continue
            if note.velocity < 28 or (length < 0.075 and note.confidence < 0.28):
                continue
        kept.append(note)
    return kept


def transcribe(
    samples: np.ndarray,
    rate: int,
    engine: Tracker = pyin,
    check: Check = lambda: None,
    progress: Callable[[float], None] = lambda _: None,
) -> RawPerformance:
    """check può sollevare l'eccezione di cancellazione del job chiamante."""
    check()
    x = prepare(samples, rate)
    duration = len(samples) / rate
    if len(x) < HOP * 4 or np.max(np.abs(x)) < 0.002:
        return RawPerformance(duration, [])
    # Finestre sovrapposte, un solo proprietario per ciascun frame globale.
    frames = len(x) // HOP + 1
    pitches, prob = np.zeros(frames), np.zeros(frames)
    for start in range(0, frames, 800):
        check()
        stop = min(start + 800, frames)
        left = max(0, start - 50)
        window = x[left * HOP : (stop + 50) * HOP]
        f0, confidence = engine(window, check)
        keep = slice(start - left, stop - left)
        pitches[start:stop] = f0[keep]
        prob[start:stop] = confidence[keep]
        progress(stop / frames)
    check()
    notes = segment(x, pitches, prob, check)
    if notes and notes[-1].end > duration:
        notes[-1] = replace(notes[-1], end=duration)
    return RawPerformance(duration, notes)
