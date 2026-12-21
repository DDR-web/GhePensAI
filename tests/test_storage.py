import json

import pytest
from fastapi.testclient import TestClient

from ghepensai.server.app import create_app
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.store import MixerStore, ProjectStore


@pytest.fixture
def studio(tmp_path):
    store = ProjectStore(tmp_path / "projects")
    mixer = MixerStore(tmp_path / "mixer")
    jobs = PipelineJobManager(store, mixer_store=mixer)
    with TestClient(
        create_app(store, job_manager=jobs, mixer_store=mixer, auto_shutdown=False)
    ) as client:
        yield client, jobs
    jobs.shutdown()


def rows(client):
    return client.get("/api/storage").json()["items"]


def remove(client, *ids, confirm=True):
    return client.post("/api/storage/delete", json={"ids": ids, "confirm": confirm})


def test_confirm_and_revalidate(studio, tmp_path, monkeypatch):
    client, jobs = studio
    audio = tmp_path / "Test_01234567_sr44100_n1_m0.wav"
    audio.write_bytes(b"temporary")
    untouched = tmp_path / "original.wav"
    untouched.touch()
    model = tmp_path / "models" / audio.name
    model.parent.mkdir()
    model.touch()
    (item,) = rows(client)
    key = item["id"]
    assert item["size"] == 9
    assert remove(client, key, confirm=False).status_code == 400
    assert remove(client, key, "../original.wav").status_code == 409
    with monkeypatch.context() as m:
        m.setattr(jobs, "has_active_jobs", lambda: True)
        assert remove(client, key).status_code == 409
    assert audio.exists()
    audio.write_bytes(b"new")
    assert remove(client, key).status_code == 409
    assert remove(client, rows(client)[0]["id"]).status_code == 200
    assert not audio.exists() and untouched.exists() and model.exists()


def test_bass_and_referenced_audio(studio, tmp_path):
    client, jobs = studio
    audio = tmp_path / "Song_01234567_sr44100_n1_m0.wav"
    audio.touch()
    bass = tmp_path / "stems_v3" / "Song_0123456789" / "bass.wav"
    bass.parent.mkdir(parents=True)
    bass.touch()
    session = jobs.mixer_store.mixer_dir / "abcdef012345.json"
    session.write_text(
        json.dumps(dict(title="Song", source_audio=str(audio), stems={"bass": str(bass)}))
    )
    items = {i["kind"]: i for i in rows(client)}
    assert set(items) == {"Mixer", "Tracce"}
    track = items["Tracce"]
    assert "Basso" in track["title"] and track["used_by"] == ["Mixer · Song"]
    assert remove(client, track["id"]).is_success
    assert session.exists() and not bass.exists() and audio.exists()
    assert remove(client, items["Mixer"]["id"]).is_success
    assert rows(client)[0]["kind"] == "Temporanei"


@pytest.mark.parametrize(("folder", "meta"), [("_scores", "score.json"), ("_edits", "state.json")])
def test_delete_project_copies(studio, folder, meta):
    client, jobs = studio
    project = jobs.store.projects_dir / folder / ("b" * 32)
    project.mkdir(parents=True)
    (project / meta).write_text('{"title":"Test"}')
    (project / "mix.wav").touch()
    assert remove(client, rows(client)[0]["id"]).is_success
    assert not project.exists()


def test_ignore_symlink(studio, tmp_path):
    client, _ = studio
    external = tmp_path / "original.wav"
    external.touch()
    try:
        (tmp_path / "Song_01234567_sr44100_n1_m0.wav").symlink_to(external)
    except OSError:
        pytest.skip("Symlink non disponibili")
    assert not rows(client)
