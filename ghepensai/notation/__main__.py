"""CLI diagnostica locale per uno stem, senza accessi alla rete."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from .bass import transcribe
from .midi import write_midi
from .pitch import tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    parser.add_argument(
        "--engine", choices=["pyin", "tiny", "full", "full-native", "basic"], default="pyin"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--midi", type=Path)
    args = parser.parse_args()
    if args.midi and args.midi.exists() and args.midi.samefile(args.stem):
        parser.error("Il file MIDI deve essere diverso dallo stem sorgente.")
    samples, sr = sf.read(args.stem, dtype="float32")
    performance = transcribe(samples, sr, tracker(args.engine, args.device, args.onnx))
    if args.midi:
        write_midi(performance, args.midi)
    print(json.dumps(asdict(performance), indent=2))


if __name__ == "__main__":
    main()
