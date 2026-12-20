"""Benchmark riproducibile. I file reali senza riferimento non hanno un punteggio F1."""

import argparse
import csv
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from itertools import chain
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from .bass import Note, transcribe
from .pitch import RATE, tracker


def corpus(seed: int = 64):
    rng = np.random.default_rng(seed)
    for name, keys, spacing in [
        ("chromatic", range(23, 68), 0.32),
        ("repeated", [28] * 16, 0.25),
        ("fast120", [28, 31, 33, 35] * 4, 0.125),
        ("fast180", [28, 31, 33, 35] * 4, 1 / 12),
        ("octaves", [23, 35, 40, 28, 31, 43] * 2, 0.4),
        ("weak", [25, 28, 30, 33, 35, 37, 38, 40], 0.45),
        ("vibrato", [33, 36, 40, 45], 1.2),
        ("noise", [28, 30, 32, 34, 36, 38], 0.5),
        ("rests", [23, 28, 35, 40], 1.0),
    ]:
        audio = np.zeros(round((len(keys) * spacing + 0.6) * RATE))
        truth = []
        for i, key in enumerate(keys):
            start = round((0.3 + i * spacing) * RATE)
            length = round(spacing * (0.45 if name == "rests" else 0.93) * RATE)
            t = np.arange(length) / RATE
            freq = 440 * 2 ** ((key - 69) / 12)
            phase = 2 * np.pi * freq * t
            if name == "vibrato":
                phase += 0.3 * np.sin(2 * np.pi * 5 * t)
            harmonics = [0.07, 0.8, 0.35, 0.2] if name == "weak" else [1, 0.52, 0.31, 0.12, 0.08]
            signal = sum(
                amp * np.sin(h * phase + rng.uniform(-np.pi, np.pi))
                for h, amp in enumerate(harmonics, 1)
            )
            signal += rng.normal(0, 0.15, length) * np.exp(-250 * t)
            envelope = np.minimum(1, t * 500) * np.minimum(1, (length / RATE - t) * 170)
            audio[start : start + length] = signal * envelope * np.exp(-2 * t) * rng.uniform(0.5, 1)
            truth.append(Note(key, start / RATE, (start + length) / RATE, 100, 1))
        if name == "noise":
            audio += rng.normal(0, 0.04, len(audio))
        yield name, audio, RATE, truth


def articulation_corpus(seed: int):
    """Quattro frasi per seme, con e senza sovrapposizione e scarto dal La 440."""
    rng = np.random.default_rng(seed)
    for name in ("regular", "detuned", "soft", "soft_detuned"):
        soft = name.startswith("soft")
        keys = np.repeat(rng.integers(28, 48, 5), 4) if soft else rng.integers(28, 48, 20)
        offset = rng.choice([-.44, -.37, .36, .43]) if name.endswith("detuned") else 0
        spacing = rng.uniform(.31, .59)
        phases = np.random.default_rng(seed)
        audio = np.zeros(round((len(keys) * spacing + 1) * RATE))
        length = round((1.06 if soft else .95) * spacing * RATE)
        t = np.arange(length) / RATE
        attack = np.minimum(1, t / (.036 if soft else .008))
        envelope = attack * np.minimum(1, (t[-1] - t) / .028) * np.exp(-1.6 * t)
        truth = []
        for i, key in enumerate(keys):
            start = round((.24 + i * spacing) * RATE)
            phase = 2 * np.pi * 440 * 2 ** ((key + offset - 69) / 12) * t
            tone = sum(amp * np.sin(h * phase + phases.uniform(-np.pi, np.pi))
                       for h, amp in enumerate((1, .65, .3, .2), 1))
            audio[start:start + length] += tone * envelope * phases.uniform(.6, 1)
            truth.append(Note(int(key), start / RATE, (start + length) / RATE, 80, 1))
        yield f"{name}_{seed}", audio, RATE, truth


def idmt_corpus(root: Path):
    """IDMT-SMT-Bass-Single-Track completo, senza ritagli né riallineamento."""
    for number in range(1, 18):
        name = f"{number:03}"
        xml = ET.parse(root / "annotation" / f"{name}.xml")
        truth = [
            Note(int(event.findtext("pitch")), float(event.findtext("onsetSec")),
                 float(event.findtext("offsetSec")), 100, 1)
            for event in xml.findall("./transcription/event")
        ]
        if not truth or xml.findtext("./globalParameter/audioFileName") != f"{name}.wav":
            raise ValueError(f"Annotazione IDMT mancante o incoerente per {name}")
        audio, sr = sf.read(root / "audio" / f"{name}.wav", dtype="float32")
        yield name, audio, sr, truth


def metrics(truth, predicted):
    # Appaiamento biunivoco di cardinalità massima entro 50 ms.
    dt = np.abs(np.subtract.outer([n.start for n in truth], [n.start for n in predicted]))
    dp = np.abs(np.subtract.outer([n.pitch for n in truth], [n.pitch for n in predicted]))
    end = np.abs(np.subtract.outer([n.end for n in truth], [n.end for n in predicted]))
    tol = np.array([max(0.05, 0.2 * (n.end - n.start)) for n in truth])
    onset = dt <= 0.050001
    valid = onset & (dp == 0)

    def matches(mask):
        indices = linear_sum_assignment(mask.astype(int), maximize=True)
        return int(mask[indices].sum())

    i, j = linear_sum_assignment(np.where(onset, dt, 1000))
    # Una seconda emissione interna alla stessa nota, lontana dai confini.
    paired = set(j[onset[i, j]])
    false_reattacks = sum(
        k not in paired and prev.pitch == note.pitch and any(
            ref.pitch == note.pitch and ref.start - .050001 <= prev.start
            and ref.start + .050001 < note.start < ref.end - .050001
            for ref in truth
        )
        for k, (prev, note) in enumerate(zip(predicted, predicted[1:]), 1)
    )
    return dict(
        false_reattacks=false_reattacks,
        reference=len(truth),
        predicted=len(predicted),
        onset=matches(onset),
        correct=matches(valid),
        offset=matches(valid & (end <= tol[:, None])),
        octave=int(np.sum(onset[i, j] & (dp[i, j] == 12))),
    )


def _performance_midi(messages):
    """Messaggi già in secondi, inclusi i cambi di tempo tra gli eventi."""
    active = defaultdict(deque)
    leading_off = set()
    notes = []
    time_s = 0.0
    for msg in messages:
        time_s += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        queue = active[msg.channel, msg.note]
        if msg.type == "note_on" and msg.velocity:
            if (msg.channel, msg.note) in leading_off:
                # Escludi la coppia iniziale invertita senza inventare una durata.
                leading_off.remove((msg.channel, msg.note))
                continue
            queue.append((time_s, msg.velocity))
        else:
            if not queue and not notes and not any(active.values()):
                leading_off.add((msg.channel, msg.note))
                continue
            if not queue:
                raise ValueError("Fine MIDI senza attacco")
            start, velocity = queue.popleft()
            if time_s <= start:
                raise ValueError("Durata MIDI non positiva")
            notes.append(Note(msg.note, start, time_s, velocity, 1))
    if not notes or leading_off or any(active.values()):
        raise ValueError("Annotazione MIDI vuota o incompleta")
    return sorted(notes, key=lambda n: n.start)


def filobass_corpus(root: Path):
    """FiloBass 1.0.0 integrale, con i MIDI allineati all'esecuzione."""
    import mido

    stems = sorted((root / "audio_bass_stems").glob("*.mp3"))
    midi = root / "midi_fully_aligned"
    if len(stems) != 48 or {p.stem for p in stems} != {p.stem for p in midi.glob("*.mid")}:
        raise ValueError("FiloBass richiede 48 coppie MP3/MIDI con lo stesso nome")
    for path in stems:
        truth = _performance_midi(mido.MidiFile(midi / f"{path.stem}.mid"))
        audio, sr = sf.read(path, dtype="float32")
        yield path.stem, audio, sr, truth


def _rests(notes):
    """Tra attacchi ordinati, una pausa comincia quando finisce l'ultima voce."""
    end = None
    for note in notes:
        if end is not None and note.start - end >= .079999:
            yield Note(0, end, note.start, 0, 1)
        end = note.end if end is None else max(end, note.end)


def _rest_counts(truth, predicted, prefix):
    score = metrics(truth, predicted)
    return {f"{prefix}_reference": len(truth), f"{prefix}_predicted": len(predicted),
            f"{prefix}_correct": score["offset"]}


def filobass_metrics(truth, predicted, audio, sr):
    refs, found = list(_rests(truth)), list(_rests(predicted))
    counts = _rest_counts(refs, found, "rest")
    counts.update(_rest_counts([n for n in refs if n.end - n.start >= .149999],
                               [n for n in found if n.end - n.start >= .149999], "long_rest"))

    def rms(start, end):
        samples = audio[round(start * sr):round(end * sr)]
        return np.sqrt(np.mean(samples ** 2)) if len(samples) else 0

    # Solo diagnostica sul riferimento. Finestre di 80 ms ai lati della pausa.
    quiet = []
    for rest in refs:
        a, b = rest.start, rest.end
        margin = (b - a) / 4
        if rms(a + margin, b - margin) < .2 * min(rms(max(0, a - .08), a), rms(b, b + .08)):
            quiet.append(rest)
    counts.update(quiet_reference=len(quiet), quiet_correct=metrics(quiet, found)["offset"])
    return counts


def audio_reference(path: Path):
    """Finestre selezionate sul segnale. Fuori dalle finestre non c'è un'etichetta."""
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            a, b = int(row["start_cs"]), int(row["end_cs"])
            label = row["label"]
            if a < 0 or b - a < 8 or label not in {"rest", "continuous", "uncertain"}:
                raise ValueError(f"Intervallo audio non valido: {row}")
            groups[row["stem"]].append((a, b, label))
    for intervals in groups.values():
        intervals.sort()
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("Finestre audio sovrapposte")
    if not groups:
        raise ValueError("Riferimento audio vuoto")
    return dict(groups)


def audio_rest_metrics(intervals, predicted):
    """Richiamo su pause confermate ed errori su finestre continue, senza F1 globale."""
    found = list(_rests(predicted))
    counts = dict(uncertain=0, controls=0, controls_with_rest=0)
    for group in ("short", "long"):
        for field in ("reference", "matched", "covered"):
            counts[f"{group}_{field}"] = 0
    for a, b, label in intervals:
        if label == "uncertain":
            counts["uncertain"] += 1
            continue
        overlap = max((min(b, n.end * 100) - max(a, n.start * 100) for n in found), default=0)
        if label == "continuous":
            counts["controls"] += 1
            counts["controls_with_rest"] += int(overlap >= 7.9999)
            continue
        group = "short" if b - a < 15 else "long"
        counts[f"{group}_reference"] += 1
        counts[f"{group}_covered"] += int(overlap >= (b - a) / 2 - .0001)
        tol = max(5, .2 * (b - a))
        counts[f"{group}_matched"] += int(any(
            abs(n.start * 100 - a) <= 5.0001 and abs(n.end * 100 - b) <= tol + .0001
            for n in found
        ))
    return counts


def idmt_metrics(truth, predicted, events):
    """Pause interne di almeno 80 ms e sottoinsiemi annotati per tecnica."""
    counts = _rest_counts(list(_rests(truth)), list(_rests(predicted)), "rest")
    for tag in ("HA", "ST", "SP"):
        field = "expressionStyle" if tag == "HA" else "excitationStyle"
        subset = [n for n, event in zip(truth, events, strict=True) if event.findtext(field) == tag]
        score = metrics(subset, predicted)
        for key in ("reference", "onset", "correct"):
            counts[f"{tag}_{key}"] = score[key]
    return counts


def summarize(rows):
    total = {k: sum(row[k] for row in rows) for k in rows[0]}
    n, m = total["reference"], total["predicted"]
    total.update(
        precision=total["correct"] / max(1, m),
        recall=total["correct"] / n,
        f1=2 * total["correct"] / (n + m),
        offset_f1=2 * total["offset"] / (n + m),
        onset_f1=2 * total["onset"] / (n + m),
        octave_rate=total["octave"] / n,
    )
    if "rest_correct" in total:
        count = total["rest_reference"] + total["rest_predicted"]
        total["rest_f1"] = 2 * total["rest_correct"] / max(1, count)
    if "long_rest_correct" in total:
        count = total["long_rest_reference"] + total["long_rest_predicted"]
        total["long_rest_f1"] = 2 * total["long_rest_correct"] / max(1, count)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["pyin", "tiny", "full", "full-native", "basic"])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--seed", type=int, default=64)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--filobass", type=Path, help="Cartella FiloBass ISMIR Publication (richiede mido)")
    group.add_argument("--idmt", type=Path, help="Cartella estratta IDMT-SMT-Bass-Single-Track")
    group.add_argument("--articulations", action="store_true",
                        help="Valuta 32 frasi con dinamiche e intonazioni diverse")
    parser.add_argument("--audio-rests", type=Path, help="CSV delle pause verificate su FiloBass")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--stems", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.audio_rests and not args.filobass:
        parser.error("--audio-rests richiede --filobass")
    reference = audio_reference(args.audio_rests) if args.audio_rests else None
    start = time.perf_counter()
    if args.device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    engine = tracker(args.engine, args.device, args.onnx)
    if args.filobass:
        cases = []
    elif args.idmt:
        cases = list(idmt_corpus(args.idmt))
    elif args.articulations:
        cases = [case for seed in range(args.seed, args.seed + 8) for case in articulation_corpus(seed)]
    else:
        cases = list(corpus(args.seed))
    warmup = next(corpus()) if args.filobass else cases[1]
    transcribe(warmup[1], warmup[2], engine)
    result = dict(
        engine=args.engine,
        device=args.device,
        seed=None if args.idmt or args.filobass else args.seed,
        load_warmup_s=time.perf_counter() - start,
    )
    for i, path in enumerate(args.stems):
        with sf.SoundFile(path) as f:
            length = min(len(f), round(args.seconds * f.samplerate))
            f.seek((len(f) - length) // 2)
            cases.append((f"stem{i + 1}", f.read(length, dtype="float32"), f.samplerate, None))
    rows = {}
    scores = []
    if reference:
        stems = sorted((args.filobass / "audio_bass_stems").glob("*.mp3"))
        if {path.stem for path in stems} != reference.keys():
            parser.error("Stem e riferimento audio non corrispondono")
        recordings = ((path.stem, *sf.read(path, dtype="float32"), None) for path in stems)
    else:
        recordings = filobass_corpus(args.filobass) if args.filobass else ()
    for name, audio, sr, truth in chain(recordings, cases):
        start = time.perf_counter()
        performance = transcribe(audio, sr, engine)
        elapsed = time.perf_counter() - start
        row = dict(
            seconds=elapsed,
            duration=performance.duration,
            rtf=elapsed / performance.duration,
            notes=len(performance.notes),
        )
        if reference and name in reference:
            if reference[name][-1][1] > performance.duration * 100:
                parser.error(f"Intervallo oltre la durata di {name}")
            row["score"] = audio_rest_metrics(reference[name], performance.notes)
            scores.append(row["score"])
        elif truth is not None:
            row["score"] = metrics(truth, performance.notes)
            if args.idmt:
                xml = ET.parse(args.idmt / "annotation" / f"{name}.xml")
                events = xml.findall("./transcription/event")
                row["score"].update(idmt_metrics(truth, performance.notes, events))
            if args.filobass:
                row["score"].update(filobass_metrics(truth, performance.notes, audio, sr))
            scores.append(row["score"])
        rows[name] = row
    if args.device == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    if reference:
        summary = {k: sum(score[k] for score in scores) for k in scores[0]}
    else:
        summary = summarize(scores)
    result.update(summary=summary, cases=rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
