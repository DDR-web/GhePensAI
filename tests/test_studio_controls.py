"""Verifiche locali della coda, delle parti HF e del guadagno di ascolto."""
import json
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from ghepensai.model_manager import ModelManager
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.scores import _focus_preview


def test_qwen_parts(tmp_path, monkeypatch):
    manager = ModelManager(tmp_path)
    monkeypatch.setattr(manager, "_snapshots", lambda spec: [tmp_path])
    folder = tmp_path / "snapshots" / "main"
    folder.mkdir(parents=True)
    model = "qwen3_asr_1_7b"
    for name in ("config.json", "tokenizer_config.json"):
        (folder / name).write_text("{}")
    index = folder / "model.safetensors.index.json"
    index.write_text("broken")
    assert not manager.is_model_downloaded(model)
    index.write_text(json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
    (folder / "a.safetensors").write_bytes(b"a")
    (folder / "b.safetensors").touch()
    assert not manager.is_model_downloaded(model)
    (folder / "b.safetensors").write_bytes(b"b")
    assert manager.is_model_downloaded(model)
    index.unlink()
    assert not manager.is_model_downloaded(model)
    (folder / "model.safetensors").write_bytes(b"weights")
    assert manager.is_model_downloaded(model)


def test_model_queue(tmp_path, monkeypatch):
    manager = ModelManager(tmp_path)
    jobs = PipelineJobManager(store=None, model_manager=manager)
    gate = threading.Event()
    calls = []

    def download(key):
        calls.append(key)
        assert gate.wait(5)
        return tmp_path

    monkeypatch.setattr(manager, "download_model", download)
    monkeypatch.setattr(manager, "is_model_downloaded", lambda key: key == "whisper_turbo")
    try:
        first = jobs.submit_model_download("qwen3_asr_1_7b")
        assert jobs.submit_model_download("qwen3_asr_1_7b") == first
        removed = jobs.submit_model_download("beat_this")
        last = jobs.submit_model_download("whisper_turbo")
        assert [j["job_id"] for j in jobs.model_downloads()] == [first, removed, last]
        jobs.cancel_job(removed)
        gate.set()
        deadline = time.monotonic() + 5
        while jobs.model_downloads() and time.monotonic() < deadline:
            time.sleep(.01)
        assert jobs.get_job(first)["status"] == "failed"
        assert jobs.get_job(removed)["status"] == "cancelled"
        assert jobs.get_job(last)["status"] == "completed"
        assert calls == ["qwen3_asr_1_7b", "whisper_turbo"]
    finally:
        gate.set()
        jobs.shutdown()


@pytest.mark.parametrize("tier,asr,key", [
    ("portable", "qwen3-1.7b", "qwen3_asr_1_7b"),
    ("studio", "qwen3-0.6b", "qwen3_asr_0_6b"),
])
def test_separate_qwen_selection(tmp_path, tier, asr, key):
    plan = ModelManager(tmp_path).plan("songbook", tier, False, asr)
    assert plan["tier"] == tier
    assert key in [m["id"] for m in plan["models"]]


@pytest.mark.parametrize("db", [3, 6, 9, 12])
def test_focus_levels(tmp_path, db):
    source, output = tmp_path / "bass.wav", tmp_path / "preview.wav"
    sf.write(source, np.full(8000, .1), 8000)
    _focus_preview(source, source, output, db)
    data, _ = sf.read(output)
    assert np.allclose(data, .1 * 10 ** (db / 20), atol=.001)


def test_songbook_without_neural_beats(tmp_path):
    plan = ModelManager(tmp_path).plan("songbook", "studio", False, "whisper", False)
    assert [m["id"] for m in plan["models"]] == [
        "mel_band_roformer_2stem", "btc_neural_170", "whisper_turbo"
    ]
