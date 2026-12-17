"""Benchmark riproducibile. I file reali senza riferimento non hanno un punteggio F1."""

import argparse
import json
import time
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
    return dict(
        reference=len(truth),
        predicted=len(predicted),
        onset=matches(onset),
        correct=matches(valid),
        offset=matches(valid & (end <= tol[:, None])),
        octave=int(np.sum(onset[i, j] & (dp[i, j] == 12))),
    )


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
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["pyin", "tiny", "full", "full-native", "basic"])
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--articulations", action="store_true",
                        help="Valuta 32 frasi con dinamiche e intonazioni diverse")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--stems", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    start = time.perf_counter()
    if args.device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    engine = tracker(args.engine, args.device, args.onnx)
    if args.articulations:
        cases = [case for seed in range(args.seed, args.seed + 8) for case in articulation_corpus(seed)]
    else:
        cases = list(corpus(args.seed))
    transcribe(cases[1][1], RATE, engine)
    result = dict(
        engine=args.engine,
        device=args.device,
        seed=args.seed,
        load_warmup_s=time.perf_counter() - start,
    )
    for i, path in enumerate(args.stems):
        with sf.SoundFile(path) as f:
            length = min(len(f), round(args.seconds * f.samplerate))
            f.seek((len(f) - length) // 2)
            cases.append((f"stem{i + 1}", f.read(length, dtype="float32"), f.samplerate, None))
    rows = {}
    scores = []
    for name, audio, sr, truth in cases:
        start = time.perf_counter()
        performance = transcribe(audio, sr, engine)
        elapsed = time.perf_counter() - start
        row = dict(
            seconds=elapsed,
            duration=performance.duration,
            rtf=elapsed / performance.duration,
            notes=len(performance.notes),
        )
        if truth is not None:
            row["score"] = metrics(truth, performance.notes)
            scores.append(row["score"])
        rows[name] = row
    if args.device == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result.update(summary=summarize(scores), cases=rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
