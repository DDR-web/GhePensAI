"""
Test — ghepensai.separator.demucs_adapter
==========================================
Test unitari e di integrazione per DemucsAdapter e DeviceManager.

Strategia:
  - Tutti i test sono isolati da Demucs reale tramite mock di:
      - demucs.pretrained.get_model
      - demucs.apply.apply_model
      - torch_directml (opzionale — mockato per simulare assenza/fallback)
  - Il codice di business logic (cache, fallback, tensor prep, stem saving)
    viene testato con un modello finto e tensori sintetici.
  - I test di fallback simulano RuntimeError durante init e durante inferenza.
"""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest
import torch
import soundfile as sf

from ghepensai.models import SeparatedTracks
from ghepensai.separator.audio_io import AudioInfo
from ghepensai.separator.demucs_adapter import (
    HTDEMUCS_STEM_ORDER,
    DemucsAdapter,
    DemucsError,
    DeviceManager,
    DeviceStatus,
    ModelLoadError,
    SeparationError,
    separate_audio,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_sine_wav(path: Path, duration_s: float = 3.0, sr: int = 44100) -> Path:
    """Genera un WAV sintetico stereo per i fixture."""
    n = int(duration_s * sr)
    t = np.linspace(0, duration_s, n, endpoint=False)
    sine = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        stereo = np.column_stack([sine, sine])
        wf.writeframes(stereo.tobytes())
    return path


@pytest.fixture
def tmp_audio_info(tmp_path: Path) -> AudioInfo:
    """AudioInfo puntante a un WAV sintetico di 3 secondi."""
    wav = _make_sine_wav(tmp_path / "test.wav")
    return AudioInfo(
        wav_path=wav,
        original_path=wav,
        sample_rate=44100,
        channels=2,
        duration_seconds=3.0,
    )


def _fake_sources_tensor(n_stems: int = 4, channels: int = 2, samples: int = 44100 * 3):
    """Tensore sintetico [1, n_stems, channels, samples] che simula l'output di apply_model."""
    return torch.zeros(1, n_stems, channels, samples)


def _mock_demucs_model() -> MagicMock:
    """Modello Demucs finto con metodi .to() e .eval() funzionanti."""
    model = MagicMock()
    model.to.return_value = model
    model.eval.return_value = model
    return model


# ---------------------------------------------------------------------------
# Test: DeviceManager
# ---------------------------------------------------------------------------


class TestDeviceManager:

    def test_cpu_only_when_explicitly_set(self):
        """Se preferred_device='cpu', DeviceManager usa subito CPU senza tentare DirectML."""
        dm = DeviceManager(preferred_device="cpu")
        assert dm.status == DeviceStatus.CPU_ONLY
        assert dm.device == torch.device("cpu")

    def test_directml_unavailable_falls_back_to_cpu(self):
        """Se torch_directml non è installato, DeviceManager deve passare a CPU."""
        with patch.dict("sys.modules", {"torch_directml": None}):
            dm = DeviceManager(preferred_device="privateuseone")
        assert dm.device == torch.device("cpu")
        assert dm.status == DeviceStatus.CPU_ONLY

    def test_directml_smoke_test_failure_falls_back_to_cpu(self):
        """Se il smoke test (.to(dml_device)) solleva RuntimeError, passa a CPU."""
        mock_dml = MagicMock()
        mock_dml.device.return_value = MagicMock()
        # Simula che torch.zeros().to(dml_device) fallisca
        with patch.dict("sys.modules", {"torch_directml": mock_dml}):
            with patch("torch.zeros") as mock_zeros:
                mock_zeros.return_value.to.side_effect = RuntimeError("DML kernel missing")
                dm = DeviceManager(preferred_device="privateuseone")
        assert dm.device == torch.device("cpu")

    def test_fallback_to_cpu_updates_status(self):
        """fallback_to_cpu() deve aggiornare device e status correttamente."""
        dm = DeviceManager(preferred_device="cpu")
        dm.status = DeviceStatus.DIRECTML  # simula device inizialmente su DirectML
        dm.device = MagicMock()           # device finto

        result = dm.fallback_to_cpu(reason="Test fallback")

        assert result == torch.device("cpu")
        assert dm.status == DeviceStatus.CPU
        assert dm.reason == "Test fallback"

    def test_device_label_cpu(self):
        """device_label deve essere leggibile per CPU."""
        dm = DeviceManager(preferred_device="cpu")
        assert "CPU" in dm.device_label or "thread" in dm.device_label


# ---------------------------------------------------------------------------
# Test: DemucsAdapter — Cache
# ---------------------------------------------------------------------------


class TestDemucsAdapterCache:

    def test_cache_hit_skips_model_load(self, tmp_audio_info: AudioInfo, tmp_path: Path):
        """Se le 4 stem WAV esistono in cache, il modello NON deve essere caricato."""
        adapter = DemucsAdapter(cache_dir=tmp_path)
        stem_dir = adapter._stem_cache_dir(tmp_audio_info)
        stem_dir.mkdir(parents=True)

        # Crea WAV finti per simulare la cache
        for name in HTDEMUCS_STEM_ORDER:
            dummy = np.zeros((44100 * 3, 2), dtype=np.float32)
            sf.write(str(stem_dir / f"{name}.wav"), dummy, 44100)

        with patch.object(adapter, "_load_model") as mock_load:
            result = adapter.separate(tmp_audio_info)

        mock_load.assert_not_called()
        assert isinstance(result, SeparatedTracks)
        assert Path(result.vocals_path).exists()

    def test_partial_cache_triggers_reprocessing(self, tmp_audio_info: AudioInfo, tmp_path: Path):
        """Una cache parziale (stem mancanti) deve attivare la rielaborazione."""
        adapter = DemucsAdapter(cache_dir=tmp_path)
        stem_dir = adapter._stem_cache_dir(tmp_audio_info)
        stem_dir.mkdir(parents=True)

        # Solo 2 stem su 4 — cache incompleta
        for name in ("vocals", "drums"):
            dummy = np.zeros((44100, 2), dtype=np.float32)
            sf.write(str(stem_dir / f"{name}.wav"), dummy, 44100)

        result = adapter._check_stem_cache(stem_dir, tmp_audio_info)
        assert result is None  # deve tornare None → rielaborazione

    def test_stem_cache_dir_is_deterministic(self, tmp_audio_info: AudioInfo, tmp_path: Path):
        """Due chiamate con lo stesso AudioInfo producono lo stesso percorso cache."""
        adapter = DemucsAdapter(cache_dir=tmp_path)
        dir1 = adapter._stem_cache_dir(tmp_audio_info)
        dir2 = adapter._stem_cache_dir(tmp_audio_info)
        assert dir1 == dir2

    def test_different_files_get_different_cache_dirs(self, tmp_path: Path):
        """File diversi devono avere directory cache distinte."""
        wav_a = _make_sine_wav(tmp_path / "a.wav")
        wav_b = _make_sine_wav(tmp_path / "b.wav")

        info_a = AudioInfo(wav_path=wav_a, original_path=wav_a,
                           sample_rate=44100, channels=2, duration_seconds=3.0)
        info_b = AudioInfo(wav_path=wav_b, original_path=wav_b,
                           sample_rate=44100, channels=2, duration_seconds=3.0)

        adapter = DemucsAdapter(cache_dir=tmp_path)
        assert adapter._stem_cache_dir(info_a) != adapter._stem_cache_dir(info_b)


# ---------------------------------------------------------------------------
# Test: DemucsAdapter — Tensor preparation
# ---------------------------------------------------------------------------


class TestTensorPreparation:

    def test_audio_info_to_tensor_shape(self, tmp_audio_info: AudioInfo):
        """Il tensore audio deve avere shape [1, channels, samples]."""
        adapter = DemucsAdapter()
        tensor = adapter._audio_info_to_tensor(tmp_audio_info)

        assert tensor.ndim == 3                  # [batch, channels, samples]
        assert tensor.shape[0] == 1              # batch=1
        assert tensor.shape[1] == 2              # stereo
        assert tensor.dtype == torch.float32

    def test_audio_info_to_tensor_range(self, tmp_audio_info: AudioInfo):
        """I valori del tensore devono essere in [-1.0, +1.0]."""
        adapter = DemucsAdapter()
        tensor = adapter._audio_info_to_tensor(tmp_audio_info)
        assert tensor.min() >= -1.0
        assert tensor.max() <= 1.0


# ---------------------------------------------------------------------------
# Test: DemucsAdapter — Stem saving
# ---------------------------------------------------------------------------


class TestStemSaving:

    def test_save_stems_creates_four_wav_files(self, tmp_path: Path):
        """_save_stems deve creare 4 file WAV, uno per ogni stem."""
        adapter = DemucsAdapter(cache_dir=tmp_path)
        stem_dir = tmp_path / "stems"
        fake_sources = _fake_sources_tensor()

        paths = adapter._save_stems(fake_sources, stem_dir, sample_rate=44100)

        assert set(paths.keys()) == set(HTDEMUCS_STEM_ORDER)
        for name, path in paths.items():
            assert path.exists(), f"File mancante per stem '{name}': {path}"
            assert path.stat().st_size > 0

    def test_save_stems_audio_is_readable(self, tmp_path: Path):
        """I WAV salvati devono essere leggibili con soundfile."""
        adapter = DemucsAdapter(cache_dir=tmp_path)
        stem_dir = tmp_path / "stems"
        fake_sources = _fake_sources_tensor(samples=44100 * 2)

        paths = adapter._save_stems(fake_sources, stem_dir, sample_rate=44100)
        data, sr = sf.read(str(paths["vocals"]))

        assert sr == 44100
        assert data.ndim == 2  # stereo
        assert data.shape[0] == 44100 * 2  # 2 secondi


# ---------------------------------------------------------------------------
# Test: DemucsAdapter — Fallback Level 1 (Model Init)
# ---------------------------------------------------------------------------


class TestFallbackLevel1ModelInit:

    def test_model_loads_on_cpu_when_directml_fails(
        self, tmp_audio_info: AudioInfo, tmp_path: Path
    ):
        """
        Se il caricamento su DirectML solleva RuntimeError, il modello deve
        essere ricaricato su CPU senza propagare l'eccezione all'utente.
        """
        fake_model = _mock_demucs_model()
        fake_sources = _fake_sources_tensor()

        call_count = {"n": 0}

        def mock_get_model(name):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("DirectML: operatore Conv2D non mappato")
            return fake_model

        adapter = DemucsAdapter(cache_dir=tmp_path)
        # Forza lo status a DIRECTML per testare il fallback
        adapter.device_manager.status = DeviceStatus.DIRECTML
        adapter.device_manager.device = torch.device("cpu")  # semplificazione: usa CPU come DML

        with patch("ghepensai.separator.demucs_adapter.get_model", mock_get_model, create=True):
            with patch(
                "ghepensai.separator.demucs_adapter.apply_model",
                return_value=fake_sources,
                create=True,
            ):
                with patch(
                    "demucs.pretrained.get_model", mock_get_model
                ):
                    with patch("demucs.apply.apply_model", return_value=fake_sources):
                        # Esegue _load_model direttamente per testare il fallback
                        adapter._load_model_on_device = MagicMock(
                            side_effect=[
                                RuntimeError("DML init error"),
                                fake_model,
                            ]
                        )
                        result = adapter._load_model()

        assert result is fake_model
        assert adapter.device_manager.status == DeviceStatus.CPU

    def test_model_load_error_raised_when_cpu_also_fails(self, tmp_path: Path):
        """
        Se il caricamento fallisce sia su DirectML che su CPU, deve essere
        sollevata ModelLoadError.
        """
        adapter = DemucsAdapter(cache_dir=tmp_path)
        adapter.device_manager.status = DeviceStatus.DIRECTML

        adapter._load_model_on_device = MagicMock(
            side_effect=RuntimeError("Failed everywhere")
        )

        with pytest.raises(ModelLoadError):
            adapter._load_model()


# ---------------------------------------------------------------------------
# Test: DemucsAdapter — Fallback Level 2 (Inference)
# ---------------------------------------------------------------------------


class TestFallbackLevel2Inference:

    def test_inference_falls_back_to_cpu_on_runtime_error(self, tmp_path: Path):
        """
        Se apply_model() su DirectML solleva RuntimeError, l'inferenza deve
        essere ripetuta su CPU restituendo un tensore valido.
        """
        fake_model = _mock_demucs_model()
        fake_sources = _fake_sources_tensor()
        fake_waveform = torch.zeros(1, 2, 44100 * 3)

        adapter = DemucsAdapter(cache_dir=tmp_path)
        adapter.device_manager.status = DeviceStatus.DIRECTML

        call_count = {"n": 0}

        def mock_apply(model, waveform, device, progress, num_workers, *args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("DML: operatore Attention non supportato")
            return fake_sources

        with patch("demucs.apply.apply_model", mock_apply):
            result = adapter._run_inference(fake_model, fake_waveform)

        assert result.shape == fake_sources.shape
        assert adapter.device_manager.status == DeviceStatus.CPU

    def test_separation_error_when_cpu_also_fails(self, tmp_path: Path):
        """
        Se apply_model() fallisce su entrambi i device, deve essere sollevata
        SeparationError.
        """
        fake_model = _mock_demucs_model()
        fake_waveform = torch.zeros(1, 2, 44100)

        adapter = DemucsAdapter(cache_dir=tmp_path)
        adapter.device_manager.status = DeviceStatus.DIRECTML

        with patch(
            "demucs.apply.apply_model",
            side_effect=RuntimeError("Failure on all devices"),
        ):
            with pytest.raises(SeparationError):
                adapter._run_inference(fake_model, fake_waveform)


# ---------------------------------------------------------------------------
# Test: separate_audio (convenience function)
# ---------------------------------------------------------------------------


class TestSeparateAudioFunction:

    def test_separate_audio_returns_separated_tracks(
        self, tmp_audio_info: AudioInfo, tmp_path: Path
    ):
        """separate_audio() deve restituire SeparatedTracks valido con stem in cache."""
        fake_model = _mock_demucs_model()
        fake_sources = _fake_sources_tensor()

        with patch("demucs.pretrained.get_model", return_value=fake_model):
            with patch("demucs.apply.apply_model", return_value=fake_sources):
                result = separate_audio(tmp_audio_info, cache_dir=tmp_path)

        assert isinstance(result, SeparatedTracks)
        assert Path(result.vocals_path).exists()
        assert Path(result.accompaniment_path).exists()
        assert Path(result.bass_path).exists()
        assert Path(result.drums_path).exists()
        assert result.sample_rate == 44100
        assert result.duration_seconds == pytest.approx(3.0, abs=0.1)

    def test_separate_audio_clears_model_after_call(
        self, tmp_audio_info: AudioInfo, tmp_path: Path
    ):
        """Il modello deve essere rimosso dalla memoria dopo separate_audio()."""
        fake_model = _mock_demucs_model()
        fake_sources = _fake_sources_tensor()

        with patch("demucs.pretrained.get_model", return_value=fake_model):
            with patch("demucs.apply.apply_model", return_value=fake_sources):
                adapter_instance = None

                # Patch la creazione dell'adapter per catturarne l'istanza
                original_init = DemucsAdapter.__init__

                def capturing_init(self, *args, **kwargs):
                    nonlocal adapter_instance
                    original_init(self, *args, **kwargs)
                    adapter_instance = self

                with patch.object(DemucsAdapter, "__init__", capturing_init):
                    separate_audio(tmp_audio_info, cache_dir=tmp_path)

                # Dopo la chiamata, _model deve essere None
                if adapter_instance:
                    assert adapter_instance._model is None


# ---------------------------------------------------------------------------
# Test: DeviceManager — Hybrid DirectML Routing (Task 2B)
# ---------------------------------------------------------------------------


class TestHybridDirectMLRouting:
    """
    Verifica che il guard HT-model sia applicato solo ai modelli Hybrid Transformer
    e che i modelli time-domain possano passare al path DirectML.
    """

    def test_htdemucs_forces_cpu_only_on_directml(self):
        """
        Quando preferred_device='privateuseone' e model_name='htdemucs',
        DeviceManager deve forzare CPU_ONLY senza tentare il smoke test DirectML.
        Questo previene il crash C++ causato dai tensori ComplexFloat.
        """
        dm = DeviceManager(preferred_device="privateuseone", model_name="htdemucs")
        assert dm.status == DeviceStatus.CPU_ONLY, (
            f"htdemucs deve forzare CPU_ONLY, ottenuto: {dm.status}"
        )
        assert dm.device == torch.device("cpu"), (
            f"Device atteso: cpu, ottenuto: {dm.device}"
        )
        assert "htdemucs" in dm.reason.lower() or "hybrid" in dm.reason.lower(), (
            f"Il motivo del fallback deve menzionare il modello HT, ottenuto: {dm.reason!r}"
        )

    def test_htdemucs_ft_variant_also_forces_cpu(self):
        """
        La variante 'htdemucs_ft' deve essere ugualmente intercettata dal guard HT-model.
        """
        dm = DeviceManager(preferred_device="privateuseone", model_name="htdemucs_ft")
        assert dm.status == DeviceStatus.CPU_ONLY
        assert dm.device == torch.device("cpu")

    def test_time_domain_model_passes_ht_guard(self):
        """
        Il modello 'demucs' (time-domain, senza FFT/STFT con ComplexFloat)
        NON deve essere bloccato dal guard HT-model.
        Deve passare al path del smoke test DirectML (che si risolverà in CPU o DirectML
        in base alla disponibilità reale, ma non viene bloccato proattivamente).
        """
        with patch.dict("sys.modules", {"torch_directml": None}):
            dm = DeviceManager(preferred_device="privateuseone", model_name="demucs")

        # Deve essere CPU (per mancanza di DirectML), ma non perché è un HT model.
        assert dm.device == torch.device("cpu")
        # Il motivo NON deve menzionare 'htdemucs' o 'Hybrid Transformer'
        if dm.reason:
            assert "htdemucs" not in dm.reason.lower(), (
                f"Il motivo non deve citare htdemucs per un modello time-domain, "
                f"ottenuto: {dm.reason!r}"
            )

    def test_mdx_extra_not_blocked_by_ht_guard(self):
        """
        Il modello 'mdx_extra' (time-domain) non deve essere bloccato dal guard HT-model.
        """
        with patch.dict("sys.modules", {"torch_directml": None}):
            dm = DeviceManager(preferred_device="privateuseone", model_name="mdx_extra")

        assert dm.device == torch.device("cpu")
        if dm.reason:
            assert "htdemucs" not in dm.reason.lower()

