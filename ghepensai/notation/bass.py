"""Trascrizione monofonica di uno stem di basso, senza quantizzazione."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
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


def correct_octave(pitch: int, audio: np.ndarray) -> int:
    """Recupera una fondamentale attenuata se sono presenti anche armoniche dispari."""
    if pitch - 12 < LOW or len(audio) < RATE * 0.075:
        return pitch
    x = audio[:4096]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=8192))
    sub = 440 * 2 ** ((pitch - 81) / 12)

    def power(harmonic: int) -> float:
        center = round(harmonic * sub * 8192 / RATE)
        return float(spectrum[center - 3 : center + 4].max())

    if power(1) > 0.12 * power(2) and power(3) > 0.13 * power(2):
        return pitch - 12
    return pitch


def short_pitch(x: np.ndarray) -> tuple[int, float]:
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
    key = round(69 + 12 * np.log2(4000 / period / 440))
    return (key, float(b)) if LOW <= key <= HIGH else (0, 0)


def segment(x: np.ndarray, pitches: np.ndarray, prob: np.ndarray, check: Check) -> list[Note]:
    energy, peaks = attacks(x, check)
    n = len(energy)
    pitches = median_filter(pitches[:n].astype(float), size=5)
    prob = prob[:n]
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
                fallback, score = short_pitch(x[(a + 1) * HOP : b * HOP])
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
        key = correct_octave(int(keys[a]), x[a * HOP : b * HOP])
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
    return clean_tails(notes, peaks, pitches, energy)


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
        if length <= 0.115 and round(note.start * 100) not in attacks:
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
