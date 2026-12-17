"""Verifiche offline del prototipo AMT, senza pesi o GPU obbligatori."""

import socket
from pathlib import Path

import numpy as np
import pytest

from ghepensai.notation.bass import (
    Note,
    RawPerformance,
    correct_octave,
    prepare,
    short_pitch,
    transcribe,
)
from ghepensai.notation.benchmark import corpus, metrics, summarize
from ghepensai.notation.pitch import HOP, RATE, midi, tracker


def tone(key, duration=0.45, rate=RATE):
    t = np.arange(round(duration * rate)) / rate
    return np.sin(2 * np.pi * 440 * 2 ** ((key - 69) / 12) * t)


@pytest.mark.parametrize("key", range(21, 68))
def test_frequency_to_midi(key):
    assert midi(440 * 2 ** ((key - 69) / 12)) == pytest.approx(key)


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
@pytest.mark.parametrize("stereo", [False, True])
def test_prepare(rate, stereo):
    data = tone(28, rate=rate)
    if stereo:
        data = np.column_stack((data, data * 0.8))
    x = prepare(data, rate)
    assert x.shape == (7200,)
    assert x.dtype == np.float32
    assert np.abs(x).max() == pytest.approx(1)


@pytest.mark.parametrize(
    "data,rate",
    [([], RATE), ([1], 0), ([np.nan], RATE), ([np.inf], RATE), (np.ones((2, 2, 2)), RATE)],
)
def test_bad_input(data, rate):
    with pytest.raises(ValueError):
        prepare(data, rate)


@pytest.mark.parametrize("key", [23, 24, 26, 28, 33, 38, 43, 52, 60, 67])
def test_isolated_pitch(key):
    x = np.pad(tone(key), 2400)
    notes = transcribe(x, RATE).notes
    assert [n.pitch for n in notes] == [key]
    assert 0.08 <= notes[0].start <= 0.22
    assert 0.52 <= notes[0].end <= 0.66


@pytest.mark.parametrize("key", [23, 28, 31, 33, 38, 40, 45, 50])
def test_short_pitch(key):
    pitch, confidence = short_pitch(tone(key, 0.078))
    assert pitch == key
    assert 0.9 <= confidence <= 1.001


def test_octave_requires_evidence():
    x = tone(40)
    assert correct_octave(40, x) == 40
    assert correct_octave(40, x + 0.4 * tone(28) + 0.4 * np.sin(3 * np.arcsin(tone(28)))) == 28
    assert correct_octave(23, x) == 23


@pytest.mark.parametrize("samples", [np.zeros(16000), np.ones(300)])
def test_no_engine_for_silence_or_short_audio(samples):
    assert not transcribe(samples, RATE, lambda *_: pytest.fail("inferenza inattesa")).notes


def test_cancel_before_inference():
    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        transcribe(tone(28), RATE, check=cancel)


def test_cancel_between_windows():
    calls = []

    def track(x, check):
        calls.append(len(x))
        return np.full((2, len(x) // HOP + 1), 1.0)

    def cancel():
        if calls:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        transcribe(tone(28, 20), RATE, track, cancel)
    assert calls == [int(8.5 * RATE)]


@pytest.mark.parametrize("duration", [7.999, 8, 8.001, 16, 16.4])
def test_no_window_duplicates(duration):
    def track(x, check):
        n = len(x) // HOP + 1
        return np.full(n, 28), np.ones(n)

    perf = transcribe(tone(28, duration), RATE, track)
    assert len(perf.notes) == 1
    assert perf.notes[0].end == pytest.approx(duration)


def test_offline_corpus(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("rete"))
    scores = []
    for name, audio, rate, truth in corpus():
        performance = transcribe(audio, rate)
        previous = 0
        for n in performance.notes:
            assert previous <= n.start < n.end <= performance.duration
            assert 0 < n.velocity <= 127 and 0 <= n.confidence <= 1
            previous = n.end
        score = metrics(truth, performance.notes)
        if name in ("repeated", "fast120", "fast180"):
            assert score["correct"] >= 15
        scores.append(score)
    assert summarize(scores)["f1"] >= 0.98


def test_scoring_one_to_one():
    note = Note(28, 0.01, 0.5, 95, 1)
    assert metrics([note], [])["correct"] == 0
    assert metrics([note], [note, note])["correct"] == 1
    wrong = Note(40, 0.05, 0.5, 95, 1)
    result = metrics([note], [wrong])
    assert result["octave"] == result["onset"] == 1
    assert result["correct"] == 0
    assert metrics([note], [Note(28, 0.01, 0.2, 95, 1)])["offset"] == 0


def test_no_implicit_download():
    with pytest.raises(ValueError):
        tracker("basic")
    with pytest.raises(ValueError):
        tracker("other")


def test_corrupt_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    path = tmp_path / "fake.onnx"
    path.write_bytes(b"partial")
    with pytest.raises(ValueError, match="nmp.onnx"):
        tracker("basic", onnx=path)


def test_midi(tmp_path: Path):
    mido = pytest.importorskip("mido")
    from ghepensai.notation.__main__ import write_midi

    path = tmp_path / "bass.mid"
    write_midi(RawPerformance(1, [Note(28, 0.1, 0.52, 80, 1), Note(31, 0.55, 0.9, 64, 1)]), path)
    midi_file = mido.MidiFile(path)
    assert midi_file.length == pytest.approx(1.0)
    assert [m.note for m in midi_file if m.type == "note_on"] == [28, 31]


@pytest.mark.parametrize("name", ["basic", "pyin"])
def test_device_not_misreported(name):
    with pytest.raises(ValueError, match="cpu"):
        tracker(name, device="cuda")


def test_noise_only():
    noise = np.random.default_rng(42).standard_normal(RATE * 2)
    assert not transcribe(noise, RATE).notes


@pytest.mark.parametrize("capacity", ["tiny", "full"])
def test_optional_crepe_offline(capacity, monkeypatch):
    pytest.importorskip("torchcrepe")
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("rete"))
    engine = tracker(capacity)
    notes = transcribe(np.pad(tone(33), 1600), RATE, engine).notes
    assert any(n.pitch == 33 for n in notes)


def test_optional_basic_offline(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "cache/amt064/nmp.onnx"
    if not path.exists():
        pytest.skip("Basic Pitch ONNX non scaricato")
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("rete"))
    engine = tracker("basic", onnx=path)
    samples = np.pad(tone(40, 2.4), 1600)
    keys, confidence = engine(samples.astype(np.float32), lambda: None)
    assert len(keys) == len(confidence) == len(samples) // HOP + 1
    assert np.median(keys[50:200]) == 40


def test_cli_preserves_input(tmp_path, monkeypatch):
    from ghepensai.notation.__main__ import main

    stem = tmp_path / "source.wav"
    stem.write_bytes(b"original")
    monkeypatch.setattr("sys.argv", ["notation", str(stem), "--midi", str(stem)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert stem.read_bytes() == b"original"
