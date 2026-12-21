import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from ghepensai import download_progress as progress
from ghepensai.hardware import AcceleratorType, HardwareBackendManager as Hardware
from ghepensai.model_manager import MODEL_REGISTRY, ModelManager
from ghepensai.transcriber.mlx_adapter import MetalWhisper


@pytest.mark.parametrize("count, types, device", [
    (1, {"float16"}, "cuda"), (0, set(), "cpu"), (1, {"float32"}, "cpu")
])
def test_rocm_without_nvidia(monkeypatch, count, types, device):
    profile = SimpleNamespace(accelerator=AcceleratorType.ROCM)
    monkeypatch.setattr(Hardware, "detect_profile", lambda: profile)
    with (
        patch("ctranslate2.get_cuda_device_count", return_value=count),
        patch("ctranslate2.get_supported_compute_types", return_value=types),
        patch("ghepensai.hardware._can_load_cublas12") as probe,
    ):
        assert Hardware.get_device_for_task("whisper") == device
        assert Hardware.get_whisper_compute_type() == ("float16" if count and "float16" in types else "int8")
        probe.assert_not_called()


def test_apple_metal(monkeypatch):
    profile = SimpleNamespace(accelerator=AcceleratorType.MPS)
    monkeypatch.setattr(Hardware, "detect_profile", lambda: profile)
    core = Mock()
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    with patch("importlib.util.find_spec", return_value=True):
        core.metal.is_available.return_value = True
        assert Hardware.get_device_for_task("whisper") == "mlx"
        core.metal.is_available.return_value = False
        assert Hardware.get_device_for_task("whisper") == "cpu"


def test_mlx_cache_and_word_timing(tmp_path, monkeypatch):
    spec = replace(MODEL_REGISTRY["whisper_turbo"], source=progress.MLX_TURBO)
    monkeypatch.setitem(MODEL_REGISTRY, spec.id, spec)
    manager = ModelManager(tmp_path / "models")
    folder = manager._snapshots(spec)[0] / "snapshots" / "test"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert not manager.is_model_downloaded(spec.id)
    (folder / "weights.safetensors").write_bytes(b"weights")
    assert manager.is_model_downloaded(spec.id)
    word = dict(word="Ciao", start=0.1, end=0.5, probability=0.9)
    segment = dict(text="Ciao", start=0, end=1, words=[word])
    decode = Mock(return_value=dict(segments=[segment], language="it"))
    module = SimpleNamespace(ModelHolder=Mock(), transcribe=decode)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", module)
    with patch.object(progress, "snapshot_download", return_value=str(folder)) as download:
        model = MetalWhisper(str(tmp_path / "whisper"))
        assert download.call_args.args[0] == spec.source
        assert download.call_args.kwargs["local_files_only"]
    segments, info = model.transcribe(range(16000), language="it", word_timestamps=True,
                                      beam_size=5, log_prob_threshold=-1, vad_filter=True)
    assert vars(segments[0].words[0]) == word
    assert info.duration == 1
    assert decode.call_args.kwargs == dict(path_or_hf_repo=str(folder), language="it",
                                           word_timestamps=True, logprob_threshold=-1)


@pytest.mark.parametrize("tier", ["studio", "portable"])
def test_whisper_is_default_for_both_profiles(tier, tmp_path):
    manager = ModelManager(tmp_path)
    plan = manager.plan("songbook", tier, False)
    ids = {item["id"] for item in plan["models"]}
    assert "whisper_turbo" in ids
    assert not any(key.startswith("qwen3_") for key in ids)


def test_runtime_offline_and_cached(tmp_path, monkeypatch):
    from ghepensai import whisper_rocm as rocm

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with patch.object(rocm, "_download") as download, patch.object(rocm, "_probe") as probe:
        assert rocm._prepare(tmp_path, "Linux") is None
        target = tmp_path / f"ct2-rocm-{rocm.VERSION}-{sys.implementation.cache_tag}"
        target.mkdir()
        assert rocm._prepare(tmp_path, "Linux") == target
        probe.assert_called_once_with(target)
        download.assert_not_called()


def test_runtime_integrity_and_retry(tmp_path, monkeypatch):
    import io
    from ghepensai import whisper_rocm as rocm

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with (
        patch("urllib.request.urlopen", return_value=io.BytesIO(b"corrupt")) as request,
        patch.object(rocm, "_extract") as extract,
    ):
        with pytest.raises(ValueError, match="checksum"):
            rocm._prepare(tmp_path, "Linux")
        assert rocm._prepare(tmp_path, "Linux") is None
        assert request.call_count == 1
        extract.assert_not_called()
        assert not any(p.is_dir() for p in tmp_path.iterdir())


def test_runtime_publication_only_after_probe(tmp_path, monkeypatch):
    from ghepensai import whisper_rocm as rocm

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with (
        patch.object(rocm, "_download") as download,
        patch.object(rocm, "_extract", side_effect=lambda archive, folder: folder.mkdir()),
        patch.object(rocm, "_probe", side_effect=RuntimeError("no GPU")),
    ):
        with pytest.raises(RuntimeError, match="no GPU"):
            rocm._prepare(tmp_path, "Windows")
        assert not any(p.is_dir() for p in tmp_path.iterdir())
        download.assert_called_once()


def test_explicit_cpu_skips_setup(monkeypatch):
    from ghepensai import whisper_rocm as rocm

    monkeypatch.setenv("WHISPER_DEVICE", "cpu")
    with patch.object(rocm, "_prepare") as prepare:
        rocm.enable_whisper_rocm()
        prepare.assert_not_called()


@pytest.mark.parametrize("ends", [(1, 1.54), (1, 1, 1.06)])
def test_whisper_shared_onset_preserves_end(ends):
    from ghepensai.transcriber.whisper_adapter import WhisperTranscriber

    tokens = [SimpleNamespace(word=" voce", start=1, end=end, probability=.9) for end in ends]
    segment = SimpleNamespace(text=" voce" * len(tokens), words=tokens, start=1, end=ends[-1])
    words, _ = WhisperTranscriber()._consume_segments([segment])
    assert len(words) == len(tokens)
    assert words[0].start_time == 1
    assert words[-1].end_time == ends[-1]
    assert all(w.start_time < w.end_time for w in words)
    assert all(a.end_time == b.start_time for a, b in zip(words, words[1:]))


def test_cuda13_whisper_recovery(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.syspath_prepend(str(tmp_path))
    lib = tmp_path / "nvidia/cu13/lib/libcublas.so.13"
    lib.parent.mkdir(parents=True)
    lib.touch()
    profile = SimpleNamespace(accelerator=AcceleratorType.CUDA)
    with (
        patch.object(Hardware, "detect_profile", return_value=profile),
        patch("ctranslate2.get_cuda_device_count", return_value=1),
        patch("ghepensai.hardware._can_load_cublas12", side_effect=[False, True]),
    ):
        assert Hardware.get_device_for_task("whisper") == "cpu"
        assert "nvidia-cublas-cu12" in caplog.text
        assert Hardware.get_device_for_task("whisper") == "cuda"


@pytest.mark.parametrize("backend,vram,small", [
    (AcceleratorType.CUDA, 3.7, True),
    (AcceleratorType.CUDA, 6.0, False),
    (AcceleratorType.ROCM, 4.0, False),
])
def test_qwen_plan_matches_runtime(tmp_path, backend, vram, small):
    from ghepensai import config
    from ghepensai.transcriber.qwen_asr_adapter import Qwen3ASRAdapter

    profile = SimpleNamespace(accelerator=backend, vram_gb=vram)
    with patch.object(Hardware, "detect_profile", return_value=profile):
        adapter = Qwen3ASRAdapter(device="cuda", tier="studio")
        expected = config.QWEN_ASR_PORTABLE_MODEL if small else config.QWEN_ASR_STUDIO_MODEL
        assert adapter.asr_model_name == expected
        for asr in ("qwen3", "qwen3-1.7b"):
            plan = ModelManager(tmp_path).plan("songbook", "studio", False, asr)
            key = "qwen3_asr_0_6b" if small else "qwen3_asr_1_7b"
            assert key in [m["id"] for m in plan["models"]]
