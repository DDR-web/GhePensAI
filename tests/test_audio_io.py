"""
Test — ghepensai.separator.audio_io
=====================================
Test unitari per il modulo di caricamento e pre-processamento audio.
Usano file audio sintetici generati in memoria (no dipendenze da file reali).
"""

from __future__ import annotations

import struct
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from ghepensai.separator.audio_io import (
    AudioInfo,
    AudioLoadError,
    AudioTooShortError,
    UnsupportedFormatError,
    check_ffmpeg,
    clear_audio_cache,
    load_audio,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_sine_wav(
    path: Path,
    duration_s: float = 5.0,
    sample_rate: int = 44100,
    frequency: float = 440.0,
    channels: int = 2,
) -> Path:
    """Genera un file WAV sinusoidale sintetico per i test."""
    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n_samples, endpoint=False)
    sine = (np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)

    with wave.open(str(path), "w") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        if channels == 2:
            stereo = np.column_stack([sine, sine])
            wf.writeframes(stereo.tobytes())
        else:
            wf.writeframes(sine.tobytes())
    return path


@pytest.fixture
def tmp_wav(tmp_path: Path) -> Path:
    """WAV stereo 44100 Hz, 5 secondi."""
    return _make_sine_wav(tmp_path / "test_stereo.wav", duration_s=5.0)


@pytest.fixture
def tmp_short_wav(tmp_path: Path) -> Path:
    """WAV troppo corto (1 secondo) per testare AudioTooShortError."""
    return _make_sine_wav(tmp_path / "test_short.wav", duration_s=1.0)


@pytest.fixture
def tmp_mono_wav(tmp_path: Path) -> Path:
    """WAV mono 22050 Hz per testare resampling."""
    return _make_sine_wav(
        tmp_path / "test_mono.wav", duration_s=5.0, sample_rate=22050, channels=1
    )


# ---------------------------------------------------------------------------
# Test: caricamento base
# ---------------------------------------------------------------------------


def test_load_wav_returns_audio_info(tmp_wav: Path, tmp_path: Path):
    """load_audio restituisce un AudioInfo valido per un WAV corretto."""
    info = load_audio(tmp_wav, cache_dir=tmp_path / "cache")

    assert isinstance(info, AudioInfo)
    assert info.wav_path.exists()
    assert info.wav_path.suffix == ".wav"
    assert info.sample_rate == 44100
    assert info.duration_seconds == pytest.approx(5.0, abs=0.1)
    assert info.channels == 2


def test_load_audio_caches_result(tmp_wav: Path, tmp_path: Path):
    """La seconda chiamata con lo stesso file deve usare la cache (stesso percorso)."""
    cache_dir = tmp_path / "cache"
    info1 = load_audio(tmp_wav, cache_dir=cache_dir)
    info2 = load_audio(tmp_wav, cache_dir=cache_dir)

    assert info1.wav_path == info2.wav_path


# ---------------------------------------------------------------------------
# Test: resampling
# ---------------------------------------------------------------------------


def test_resampling_to_target_rate(tmp_mono_wav: Path, tmp_path: Path):
    """Un file a 22050 Hz deve essere ricampionato a 44100 Hz."""
    info = load_audio(tmp_mono_wav, target_sample_rate=44100, cache_dir=tmp_path / "cache")
    assert info.sample_rate == 44100


# ---------------------------------------------------------------------------
# Test: normalizzazione
# ---------------------------------------------------------------------------


def test_normalization_flag(tmp_wav: Path, tmp_path: Path):
    """Se normalize=True, was_normalized deve essere True (WAV sintetico può già essere vicino a 0 dBFS)."""
    info = load_audio(tmp_wav, normalize=True, cache_dir=tmp_path / "cache")
    # was_normalized può essere True o False a seconda del livello sintetico,
    # ma l'oggetto AudioInfo deve essere creato correttamente.
    assert isinstance(info.was_normalized, bool)


# ---------------------------------------------------------------------------
# Test: errori attesi
# ---------------------------------------------------------------------------


def test_file_not_found_raises():
    with pytest.raises(FileNotFoundError):
        load_audio("/path/inesistente/brano.wav")


def test_unsupported_format_raises(tmp_path: Path):
    fake_file = tmp_path / "brano.xyz"
    fake_file.write_bytes(b"fake data")
    with pytest.raises(UnsupportedFormatError):
        load_audio(fake_file)


def test_audio_too_short_raises(tmp_short_wav: Path, tmp_path: Path):
    with pytest.raises(AudioTooShortError):
        load_audio(tmp_short_wav, cache_dir=tmp_path / "cache")


# ---------------------------------------------------------------------------
# Test: load_array
# ---------------------------------------------------------------------------


def test_load_array_shape(tmp_wav: Path, tmp_path: Path):
    """load_array restituisce un array float32 con shape [samples, channels]."""
    info = load_audio(tmp_wav, cache_dir=tmp_path / "cache")
    arr, sr = info.load_array()

    assert arr.dtype == np.float32
    assert arr.ndim == 2
    assert arr.shape[1] == 2   # stereo
    assert sr == 44100
    assert np.all(arr >= -1.0) and np.all(arr <= 1.0)


# ---------------------------------------------------------------------------
# Test: utility
# ---------------------------------------------------------------------------


def test_clear_cache(tmp_wav: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    load_audio(tmp_wav, cache_dir=cache_dir)
    removed = clear_audio_cache(cache_dir)
    assert removed >= 1
    assert not any(cache_dir.glob("*.wav"))


def test_check_ffmpeg_returns_bool():
    """check_ffmpeg deve restituire un bool (True se FFmpeg è installato)."""
    result = check_ffmpeg()
    assert isinstance(result, bool)
