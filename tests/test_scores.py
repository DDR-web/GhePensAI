"""Contratto web dello Step 3 e piano dei modelli, senza rete o GPU."""

import threading
import time
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ghepensai.hardware import AcceleratorType
from ghepensai.model_manager import ModelManager
from ghepensai.models import MixerSession
from ghepensai.separator.roformer_adapter import SmartAudioSeparator
from ghepensai.server.app import create_app
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.store import MixerStore, ProjectStore


@pytest.fixture
def studio(tmp_path):
    store = ProjectStore(tmp_path / "projects")
    mixer = MixerStore(tmp_path / "mixer")
    manager = ModelManager(tmp_path / "models")
    jobs = PipelineJobManager(store, manager, mixer)
    with TestClient(create_app(store, manager, jobs, mixer, auto_shutdown=False)) as client:
        yield client, jobs
    jobs.shutdown()


@pytest.fixture
def wav():
    buf = BytesIO()
    sf.write(buf, 0.5 * np.sin(2 * np.pi * 55 * np.arange(48000) / 16000), 16000, format="WAV")
    return buf.getvalue()


def wait(client, job, expected="completed"):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = client.get("/api/jobs/" + job).json()
        if state["status"] in ("failed", "cancelled", "completed"):
            assert state["status"] == expected, state
            return state
        time.sleep(0.025)
    pytest.fail("timeout job")


def upload(client, wav, source="bass", **kwargs):
    response = client.post(
        "/api/scores/transcribe",
        data={"source": source, **kwargs},
        files={"file": ("Test.wav", wav)},
    )
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


def test_bass_workflow(studio, wav, monkeypatch):
    client, jobs = studio

    def forbidden(*args, **kwargs):
        pytest.fail("Separazione o download inattesi")

    monkeypatch.setattr(SmartAudioSeparator, "separate_6stems", forbidden)
    monkeypatch.setattr(ModelManager, "download_model", forbidden)
    job = upload(client, wav)
    assert wait(client, job)["progress"] == 1
    url = "/api/scores/" + job
    result = client.get(url).json()
    assert result["notes"][0]["pitch"] == 33
    assert result["tabs"]["standard"]["positions"] == [[3, 0]]
    assert result["tabs"]["eb"]["positions"] == [[3, 1]]
    assert "Drop D" in client.get(url + "/tab?tuning=drop_d").text
    assert client.get(url + "/tab?tuning=unknown").status_code == 422
    assert not result["has_mix"]
    assert client.get(url + "/mix").status_code == 404
    assert result["title"] == "Test"
    assert result["note_count"] == 1
    assert client.get("/api/scores").json()["scores"][0]["score_id"] == job
    response = client.get(url + "/audio", headers={"Range": "bytes=0-31"})
    assert response.status_code == 206 and response.content.startswith(b"RIFF")
    midi = client.get(url + "/midi")
    assert midi.content.startswith(b"MThd") and midi.content.endswith(b"\xff\x2f\x00")
    assert b"\x90\x21" in midi.content
    assert jobs.store.list_summaries() == []
    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == 404
    assert client.get(url + "/audio").status_code == 404


@pytest.mark.parametrize("with_mix", [False, True])
def test_session_original_stem(studio, wav, tmp_path, with_mix):
    client, jobs = studio
    path = tmp_path / "bass.wav"
    path.write_bytes(wav)
    original = tmp_path / "song.wav"
    drums = tmp_path / "drums.wav"
    drums.write_bytes(wav)
    if with_mix:
        original.write_bytes(wav)
    jobs.mixer_store.save(
        MixerSession(
            session_id="test",
            title="Prova",
            source_audio=str(original),
            created_at="2026-12-16",
            duration_seconds=3,
            stems={"bass": str(path), "drums": str(drums)},
            dereverbed_stems={"bass": "nonexistent.wav"},
        )
    )
    assert client.get("/api/mixer/sessions").json()["sessions"][0]["has_bass"]
    job = client.post(
        "/api/scores/transcribe", data={"source": "mixer", "session_id": "test"}
    ).json()["job_id"]
    wait(client, job)
    url = "/api/scores/" + job
    result = client.get(url).json()
    assert result["title"] == "Prova"
    assert result["has_mix"] is with_mix
    if with_mix:
        original.unlink()
        assert client.get(url + "/mix").content == wav
    else:
        assert client.get(url + "/mix").status_code == 404
    client.delete("/api/scores/" + job)
    assert path.read_bytes() == wav


@pytest.mark.parametrize("tier", ["studio", "portable"])
def test_separate(studio, wav, monkeypatch, tier):
    client, _ = studio
    downloads = []
    monkeypatch.setattr(ModelManager, "is_model_downloaded", lambda *_: False)
    monkeypatch.setattr(ModelManager, "download_model", lambda self, key: downloads.append(key))
    calls = []

    def separate(self, info, tier):
        calls.append(tier)
        assert not self.allow_fallback
        return {"bass": str(info.wav_path)}, "test"

    monkeypatch.setattr(SmartAudioSeparator, "separate_6stems", separate)
    job = upload(client, wav, source="mix", tier=tier)
    wait(client, job)
    assert calls == [tier]
    assert downloads == ["bs_roformer_6stem" if tier == "studio" else "htdemucs_6s"]
    url = "/api/scores/" + job
    assert client.get(url).json()["tier_used"] == tier
    assert client.get(url).json()["has_mix"]
    response = client.get(url + "/mix", headers={"Range": "bytes=0-31"})
    assert response.status_code == 206 and response.content.startswith(b"RIFF")
    from pathlib import Path
    from ghepensai.chord_detector.bpm import BPMAnalyzer

    sources = []
    analyze = BPMAnalyzer.analyze_file

    def track_source(self, path):
        sources.append(Path(path).name)
        return analyze(self, path)

    monkeypatch.setattr(BPMAnalyzer, "analyze_file", track_source)
    copy = client.post("/api/scores/transcribe", data={
        "source": "saved", "session_id": job
    }).json()["job_id"]
    wait(client, copy)
    assert sources == ["mix.wav"]
    client.delete(url)
    assert client.get("/api/scores/" + copy + "/mix").content[:32] == response.content


@pytest.mark.parametrize(
    "data,status",
    [
        ({"source": "bass"}, 400),
        ({"source": "mixer", "session_id": "missing"}, 404),
        ({"source": "mix", "instrument": "piano"}, 422),
        ({"source": "unknown"}, 422),
        ({"source": "mix", "tier": "wrong"}, 422),
        ({"source": "mixer", "session_id": "../bad"}, 400),
    ],
)
def test_bad_request(studio, data, status):
    client, _ = studio
    assert client.post("/api/scores/transcribe", data=data).status_code == status


def test_invalid_audio_not_published(studio):
    client, _ = studio
    job = upload(client, b"broken")
    wait(client, job, "failed")
    assert not client.get("/api/scores").json()["scores"]


def test_cancel_both_jobs(studio, wav, monkeypatch):
    client, jobs = studio
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        release.wait(5)
        kwargs["check"]()

    monkeypatch.setattr("ghepensai.notation.bass.transcribe", blocked)
    first = upload(client, wav)
    try:
        assert entered.wait(5)
        second = upload(client, wav)
        assert client.get("/api/jobs/" + second).json()["status"] == "queued"
        for job in (second, first):
            assert client.post("/api/jobs/" + job + "/cancel").json()["cancel_requested"]
    finally:
        release.set()
    for job in (first, second):
        wait(client, job, "cancelled")
        assert client.get("/api/scores/" + job).status_code == 404
    assert not jobs.has_active_jobs()


@pytest.mark.parametrize(
    "operation,tier,expected",
    [
        ("mix", "studio", ["bs_roformer_6stem"]),
        ("mix", "portable", ["htdemucs_6s"]),
        ("mixer", "studio", ["bs_roformer_6stem", "dereverb_roformer"]),
        ("mixer", "portable", ["htdemucs_6s"]),
        ("bass", "portable", []),
        ("session", "studio", []),
        (
            "songbook",
            "studio",
            ["mel_band_roformer_2stem", "beat_this", "btc_neural_170", "whisper_turbo"],
        ),
    ],
)
def test_model_plans(studio, operation, tier, expected, monkeypatch):
    client, _ = studio
    monkeypatch.setattr(ModelManager, "download_model", lambda *_: pytest.fail("download"))
    plan = client.get(
        "/api/models/plan", params={"operation": operation, "tier": tier, "dereverb": "true"}
    ).json()
    assert plan["tier"] == tier
    assert [m["id"] for m in plan["models"]] == expected


def test_manual_studio_low_vram():
    # GPU CUDA 4 GB (>= 3.5 GiB): usa CUDA con autocast + guardia OOM
    sep_4g = SimpleNamespace(torch_device_cpu="cpu", torch_device="cuda", use_autocast=False)
    assert SmartAudioSeparator._studio_device(
        sep_4g, SimpleNamespace(accelerator=AcceleratorType.CUDA, vram_gb=4, supports_fp16=True)
    )
    assert sep_4g.torch_device == "cuda" and sep_4g.use_autocast

    # GPU CUDA < 3.5 GiB o ROCm < 7.5 GiB: fallback su CPU
    sep_2g = SimpleNamespace(torch_device_cpu="cpu", torch_device="cuda", use_autocast=True)
    assert not SmartAudioSeparator._studio_device(
        sep_2g, SimpleNamespace(accelerator=AcceleratorType.CUDA, vram_gb=2)
    )
    assert sep_2g.torch_device == "cpu" and not sep_2g.use_autocast

    sep_rocm = SimpleNamespace(torch_device_cpu="cpu", torch_device="cuda", use_autocast=True)
    assert not SmartAudioSeparator._studio_device(
        sep_rocm, SimpleNamespace(accelerator=AcceleratorType.ROCM, vram_gb=4)
    )
    assert sep_rocm.torch_device == "cpu" and not sep_rocm.use_autocast


def test_partial_whisper(tmp_path):
    manager = ModelManager(tmp_path / "models")
    root = manager._snapshots(manager.get_spec("whisper_turbo"))[0] / "snapshots" / "test"
    root.mkdir(parents=True)
    for name in ("config.json", "model.bin", "tokenizer.json"):
        (root / name).write_bytes(b"test")
    assert not manager.is_model_downloaded("whisper_turbo")
    (root / "vocabulary.json").write_bytes(b"test")
    assert manager.is_model_downloaded("whisper_turbo")


def test_saved_reanalysis_preserves_original(studio, wav, monkeypatch):
    from ghepensai.chord_detector.bpm import BPMAnalyzer, BPMResult
    client, jobs = studio
    original = upload(client, wav)
    wait(client, original)
    old = jobs.store.projects_dir / "_scores" / original
    snapshot = {p.name: p.read_bytes() for p in old.iterdir()}

    def analyze(self, path):
        assert not self.use_beat_this
        assert path == str(old / "bass.wav")
        return BPMResult(120, 120, .9, np.arange(0, 3, .5), "score")

    monkeypatch.setattr(BPMAnalyzer, "analyze_file", analyze)
    job = client.post("/api/scores/transcribe", data={
        "source": "saved", "session_id": original, "neural_beats": "false"
    }).json()["job_id"]
    wait(client, job)
    assert job != original
    assert {p.name: p.read_bytes() for p in old.iterdir()} == snapshot
    result = client.get("/api/scores/" + job).json()
    assert result["rhythm"]["engine"] == "librosa"
    assert result["rhythm"]["bpm"] == 120
    assert len(result["rhythm"]["bars"]) == 2
    assert "Battuta 2" in client.get("/api/scores/" + job + "/tab").text
    response = client.get("/api/scores/" + job + "/musicxml?tuning=eb")
    assert response.status_code == 200 and b"<score-partwise" in response.content
    assert response.headers["content-disposition"].endswith('-eb.musicxml"')
    assert client.get("/api/scores/" + job + "/musicxml?tuning=unknown").status_code == 422


def test_unusable_neural_beats_retry_locally(studio, wav, monkeypatch):
    from ghepensai.chord_detector.bpm import BPMAnalyzer, BPMResult
    client, _ = studio
    calls = []

    def analyze(self, path):
        calls.append(path)
        if len(calls) == 1:
            return BPMResult(120, 120, .9, np.array([0,.01,.02,.03]), "score", engine="Beat This!")
        assert not self.use_beat_this
        return BPMResult(120, 120, .8, np.arange(0,3,.5), "score")

    monkeypatch.setattr(BPMAnalyzer, "analyze_file", analyze)
    job = upload(client, wav)
    wait(client, job)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert client.get("/api/scores/" + job).json()["rhythm"]["engine"] == "librosa"


def test_gp5_download(studio):
    import json
    import guitarpro

    client, jobs = studio
    key = "a" * 32
    directory = jobs.store.projects_dir / "_scores" / key
    directory.mkdir(parents=True)
    url = f"/api/scores/{key}/gp5"
    assert client.get(url).status_code == 404
    path = directory / "score.json"
    path.write_text("{}")
    assert client.get(url).status_code == 409
    assert client.get(url + "?tuning=invalid").status_code == 422
    bar = dict(events=[dict(note=None, length=48, tied=False)])
    path.write_text(json.dumps(dict(title="Test", notes=[], rhythm=dict(
        meter=4, ppq=12, bpm=100, bars=[bar]
    ))))
    response = client.get(url + "?tuning=drop_d")
    assert response.status_code == 200
    assert response.headers["content-disposition"].endswith('-drop_d.gp5"')
    assert guitarpro.parse(BytesIO(response.content)).tracks[0].strings[-1].value == 26


def test_legacy_drop_d_tab(studio):
    import json

    client, jobs = studio
    key = "a" * 32
    folder = jobs.store.projects_dir / "_scores" / key
    folder.mkdir(parents=True)
    notes = [dict(pitch=26, start=0, end=.5), dict(pitch=67, start=.5, end=1)]
    (folder / "score.json").write_text(json.dumps(dict(title="Test", notes=notes)))
    url = "/api/scores/" + key
    score = client.get(url).json()
    assert score["tuning"] == "drop_d"
    assert score["tabs"]["drop_d"]["positions"] == [[4, 0], [1, 24]]
    assert "Drop D" in client.get(url + "/tab").text
    assert "Standard" in client.get(url + "/tab?tuning=standard").text
