"""Adattatori F0 offline. Tutti restituiscono frame centrati ogni 10 ms."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.signal import resample_poly

Check = Callable[[], None]
RATE = 16000
HOP = 160
LOW, HIGH = 21, 67  # A0-G4
BP_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


CREPE_SHA256 = {
    "full": "133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986",
    "tiny": "d4993eea36ed1a0ad9ac549c740dae5265b049ce72004f00c2f59e01c0be8432",
}


class Tracker(Protocol):
    def __call__(self, audio: np.ndarray, check: Check) -> tuple[np.ndarray, np.ndarray]:
        """Restituisce pitch MIDI frazionario (0 se assente) e confidenza."""


def midi(hz: np.ndarray) -> np.ndarray:
    return 69 + 12 * np.log2(hz / 440)


def pyin(audio: np.ndarray, check: Check) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    check()
    hz, _, prob = librosa.pyin(
        resample_poly(audio, 1, 4),
        sr=4000,
        frame_length=512,
        hop_length=40,
        fmin=26,
        fmax=420,
        resolution=0.2,
    )
    return midi(np.nan_to_num(hz, nan=440.0)) * np.isfinite(hz), prob


class Crepe:
    """Modello privato per job, senza la cache GPU globale di torchcrepe."""

    def __init__(self, capacity: str, device: str, octave_up: bool = True):
        import torch
        import torchcrepe

        if capacity not in ("tiny", "full"):
            raise ValueError(capacity)
        weights = Path(torchcrepe.__file__).parent / "assets" / f"{capacity}.pth"
        digest = hashlib.sha256()
        with weights.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != CREPE_SHA256[capacity]:
            raise ValueError(f"Pesi CREPE {capacity} non validi per torchcrepe 0.0.24")
        self.model = torchcrepe.Crepe(capacity)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().to(device)
        self.device = device
        self.octave_up = octave_up

    def __call__(self, audio: np.ndarray, check: Check) -> tuple[np.ndarray, np.ndarray]:
        import torch

        # A 8 kHz interpretati come 16 kHz, il Si0 entra nel registro di CREPE.
        factor = 2 if self.octave_up else 1
        x = resample_poly(audio, 1, factor) if self.octave_up else audio
        frames = torch.from_numpy(np.pad(x, 512)).unfold(0, 1024, HOP // factor)
        bins = midi(10 * 2 ** ((1997.3794084376191 + 20 * np.arange(360)) / 1200) / factor)
        scores = []
        with torch.inference_mode():
            for batch in frames.split(128):
                check()
                batch = batch.to(self.device)
                batch = (batch - batch.mean(1, keepdim=True)) / batch.std(
                    1, keepdim=True
                ).clamp_min(1e-8)
                count = len(batch)
                # Stabilizza le forme delle convoluzioni, evitando autotuning ripetuto su ROCm.
                if self.device == "cuda" and count < 128:
                    batch = torch.nn.functional.pad(batch, (0, 0, 0, 128 - count))
                scores.append(self.model(batch)[:count].cpu().numpy())
        salience = np.vstack(scores)
        peak = salience.argmax(axis=1)
        local = np.abs(np.arange(360) - peak[:, None]) <= 4
        weights = salience * local
        return (weights @ bins) / weights.sum(axis=1).clip(1e-8), salience.max(axis=1)


class BasicPitch:
    """Riduzione monofonica delle attivazioni note del modello Spotify 0.4.0."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != BP_SHA256:
            raise ValueError("Modello nmp.onnx non valido per Basic Pitch 0.4.0")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    def __call__(self, audio: np.ndarray, check: Check) -> tuple[np.ndarray, np.ndarray]:
        x = resample_poly(audio, 441, 320)
        # 172 frame per finestra. Scarta i bordi e avanza di 140 hop esatti.
        pad = 16 * 256
        padded = np.pad(x, (pad, 43844))
        blocks = []
        for start in range(0, len(x), 140 * 256):
            check()
            window = padded[start : start + 43844]
            (notes,) = self.session.run(
                ["StatefulPartitionedCall:1"], {"serving_default_input_2:0": window[None, :, None]}
            )
            blocks.append(notes[0, 16:-16, : HIGH - LOW + 1])
        activations = np.vstack(blocks)
        indices = np.rint(np.arange(len(audio) // HOP + 1) * 220.5 / 256).astype(int)
        scores = activations[indices.clip(max=len(activations) - 1)]
        return LOW + scores.argmax(axis=1), scores.max(axis=1)


def tracker(name: str, device: str = "cpu", onnx: Path | None = None) -> Tracker:
    if name in ("pyin", "basic") and device != "cpu":
        raise ValueError(f"{name} richiede --device cpu")
    if name == "pyin":
        return pyin
    if name == "basic" and onnx is not None:
        return BasicPitch(onnx)
    if name in ("tiny", "full", "full-native"):
        return Crepe(name.split("-")[0], device, octave_up=name != "full-native")
    raise ValueError("Motore sconosciuto o percorso ONNX mancante")
