import io
import shutil
import threading
import zipfile

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.montage import RATE, Clip, Edit, register_montage, render
from ghepensai.server.store import ProjectStore


def tone():
    stream = io.BytesIO()
    t = np.arange(RATE * 2) / RATE
    samples = np.sin(2 * np.pi * 440 * t) * 0.4
    samples[: RATE // 2] = 0
    sf.write(stream, samples, RATE, format="WAV")
    return stream.getvalue()


@pytest.fixture
def api(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("Serve FFmpeg")
    jobs = PipelineJobManager(store=ProjectStore(tmp_path))
    app = FastAPI()
    register_montage(app, jobs, tmp_path / "edits")
    with TestClient(app) as client:
        yield client
    jobs.shutdown()


def create(api):
    res = api.post("/api/edits", files={"file": ("Prova.wav", tone())})
    assert res.status_code == 200, res.text
    data = res.json()
    return "/api/edits/" + data["id"], data


@pytest.mark.parametrize("steps", [2, -3])
def test_pitch_audio_selection_and_zip(api, steps):
    url, data = create(api)
    assert min(data["levels"]) <= -80 and max(data["levels"]) > -30
    edit = data["edit"]
    edit["pitch"] = steps
    edit["cuts"] = [RATE]
    res = api.put(url, params={"rev": data["rev"]}, json=edit)
    assert res.status_code == 200, res.text
    params = {"rev": res.json()["rev"]}
    assert api.get(url).json()["edit"] == edit
    audio = api.get(url + "/audio", params=params)
    samples, sr = sf.read(io.BytesIO(audio.content))
    assert samples.shape == (2 * RATE, 2) and sr == RATE
    fundamental = np.argmax(abs(np.fft.rfft(samples[RATE:, 0])))
    assert fundamental == pytest.approx(440 * 2 ** (steps / 12), abs=2)
    sub = api.get(url + "/selection", params={**params, "start": 500, "end": 30000})
    np.testing.assert_array_equal(sf.read(io.BytesIO(sub.content))[0], samples[500:30000])
    with zipfile.ZipFile(io.BytesIO(api.get(url + "/zip", params=params).content)) as archive:
        parts = [sf.read(io.BytesIO(archive.read(k)))[0] for k in archive.namelist()]
    assert len(parts) == 2
    np.testing.assert_array_equal(np.concatenate(parts), samples)
    assert api.get(url + "/audio", params={"rev": data["rev"]}).status_code == 409
    assert api.delete(url).status_code == 200
    assert api.get("/api/edits").json() == []


def test_reverse_trim_gain_mute_and_undo(api):
    url, state = create(api)
    original = state["edit"]
    clip = original["clips"][0]
    params = {"rev": state["rev"]}
    raw = sf.read(io.BytesIO(api.get(url + "/audio", params=params).content))[0]
    changed = {
        "clips": [
            dict(clip, start=RATE, length=RATE, reverse=True, gain=0.5, endGain=0.5),
            dict(clip, start=RATE, length=RATE, gain=0, endGain=0),
        ]
    }
    result = api.put(url, params=params, json=changed).json()
    params = {"rev": result["rev"]}
    audio = sf.read(io.BytesIO(api.get(url + "/audio", params=params).content))[0]
    np.testing.assert_allclose(audio[: RATE - 150], raw[::-1][: RATE - 150] * 0.5, atol=0.00004)
    assert not audio[RATE:].any()
    restored = api.put(url, params=params, json=original).json()
    np.testing.assert_array_equal(
        sf.read(io.BytesIO(api.get(url + "/audio", params={"rev": restored["rev"]}).content))[0],
        raw,
    )


def test_append_and_invalid_edits(api):
    url, state = create(api)
    params = {"rev": state["rev"]}
    for bad in [{"pitch": 13}, {"cuts": [-3]}, {"clips": []}, {"cuts": [300, 200]}]:
        assert api.put(url, params=params, json={**state["edit"], **bad}).status_code >= 400
    assert api.get(url).json() == state
    res = api.post(url + "/append", params=params, files={"file": ("extra.wav", tone())})
    assert len(res.json()["edit"]["clips"]) == 2
    assert api.get(url).json()["original"] == state["edit"]
    assert api.get("/api/edits").json()[0]["frames"] == 4 * RATE


def test_cancel_before_publish(tmp_path):
    token = "a" * 32
    (tmp_path / (token + ".wav")).write_bytes(tone())
    stop = threading.Event()
    stop.set()
    with pytest.raises(HTTPException):
        render(tmp_path, Edit(clips=[Clip(source=token, start=0, length=RATE)]), "Prova", stop)
    assert not (tmp_path / "state.json").exists()


def test_zoom_detail_matches_samples(api):
    url, record = create(api)
    params = {"rev": record["rev"]}
    signal, _ = sf.read(io.BytesIO(api.get(url + "/audio", params=params).content))
    start = RATE // 2 - 7
    query = dict(params, start=start, end=start + 100)
    response = api.get(url + "/peaks", params=query)
    np.testing.assert_allclose(response.json(), np.abs(signal[start:start + 100]).max(axis=1))
    # Overlapping playback windows use fixed-size groups and include the final partial group.
    block = api.get(url + "/peaks", params={**query, "hop": 7})
    assert block.headers["content-type"] == "application/octet-stream"
    expected = np.maximum.reduceat(np.abs(signal[start:start + 100]).max(axis=1), np.arange(0, 100, 7))
    np.testing.assert_allclose(np.frombuffer(block.content, dtype="<f4"), expected)
    assert api.get(url + "/peaks", params={**query, "hop": 0}).status_code == 400
    for key, value, code in [("start", -1, 400), ("end", start, 400), ("rev", "old", 409)]:
        assert api.get(url + "/peaks", params={**query, key: value}).status_code == code


def test_detect_beats(api):
    samples = np.zeros(10 * RATE)
    for start in range(RATE // 2, len(samples), RATE // 2):
        samples[start:start + 800] = np.hanning(800) * np.sin(np.arange(800) * 0.3)
    stream = io.BytesIO()
    sf.write(stream, samples, RATE, format="WAV")
    rec = api.post("/api/edits", files={"file": ("click.wav", stream.getvalue())}).json()
    url = f"/api/edits/{rec['id']}/beats?rev="
    assert api.get(url + "old").status_code == 409
    result = api.get(url + rec["rev"]).json()
    assert "bpm" in result, result
    assert abs(result["bpm"] - 120) < 2
    assert len(result["frames"]) >= 16
    assert all(abs(t / RATE - round(t / RATE * 2) / 2) < 0.04 for t in result["frames"])


def test_montage_export_formats(api):
    url, rec = create(api)
    params = dict(rev=rec["rev"], start=RATE // 2, end=RATE)
    result = api.get(url + "/selection", params={**params, "fmt": "flac"})
    assert result.content.startswith(b"fLaC")
    assert sf.info(io.BytesIO(result.content)).frames == RATE // 2
    params.update(fmt="mp3")
    small, large = [api.get(url + "/selection", params={**params, "bitrate": kbps})
                    for kbps in (128, 320)]
    assert small.headers["content-type"] == "audio/mpeg"
    assert 0 < len(small.content) * 2 < len(large.content)
    assert api.get(url + "/selection", params={**params, "bitrate": 77}).status_code == 400
    assert api.get(url + "/selection", params={**params, "fmt": "bad"}).status_code == 422
    archive = api.get(url + "/zip", params=dict(rev=rec["rev"], fmt="flac"))
    with zipfile.ZipFile(io.BytesIO(archive.content)) as bundle:
        assert bundle.read("Brano 01.flac").startswith(b"fLaC")
