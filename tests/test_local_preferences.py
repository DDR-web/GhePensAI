import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ghepensai.server.preferences import register_preferences


def client(path):
    app = FastAPI()
    register_preferences(app, path)
    return TestClient(app)


def test_migration_new_browser_and_partial_writes(tmp_path):
    path = tmp_path / "settings/preferences.json"
    first = client(path)
    url = "/api/preferences"
    assert first.get(url).json() is None
    original = dict(start="scores", accent="#aabbcc", advanced=True, beatSnap=False, language="it")
    assert first.patch(url + "?initialize=true", json=original).status_code == 200
    second = client(path)
    # A browser with stale settings cannot overwrite a file created by another browser.
    assert (
        second.patch(url + "?initialize=true", json={"start": "mixer"}).json()["start"] == "scores"
    )
    assert second.patch(url, json={"snapMs": 180}).status_code == 200
    assert first.patch(url, json={"large": True}).status_code == 200
    saved = json.loads(path.read_text())
    assert first.get(url).json() == second.get(url).json() == saved
    assert saved.items() >= dict(original, snapMs=180, large=True).items()
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    "patch",
    [
        {"accent": "xxx"},
        {"language": "../"},
        {"snapMs": 1},
        {"beatSnap": "false"},
        {"start": "unknown"},
        {"unknown": 1},
        {"notation": None},
    ],
)
def test_bad_preference_preserves_file(tmp_path, patch):
    path = tmp_path / "preferences.json"
    path.write_text('{"start":"montage"}')
    assert client(path).patch("/api/preferences", json=patch).status_code == 422
    assert path.read_text() == '{"start":"montage"}'


def test_unreadable_file_is_not_overwritten(tmp_path):
    path = tmp_path / "preferences.json"
    path.write_text("invalid")
    api = client(path)
    assert api.get("/api/preferences").status_code == 500
    assert api.patch("/api/preferences", json={"start": "mixer"}).status_code == 500
    assert path.read_text() == "invalid"
