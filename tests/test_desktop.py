import io
import json
import signal
import zipfile

import pytest

from desktop import launcher


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    bundle = tmp_path / "pacchetto"
    root = tmp_path / "utente con spazi"
    monkeypatch.setattr(launcher, "BUNDLE", bundle)
    monkeypatch.setattr(launcher, "MAC", False)
    monkeypatch.setattr(launcher, "WINDOWS", False)
    monkeypatch.setattr(launcher, "PYTHON", launcher.Path("bin/python3"))
    monkeypatch.setenv("PATH", "")
    (bundle / "runtime/bin").mkdir(parents=True)
    (bundle / "runtime/bin/python3").touch()
    (root / "media").mkdir(parents=True)
    (root / "media/ffmpeg").touch()
    (root / "window-6.9.3/PySide6").mkdir(parents=True)
    (root / "window-6.9.3/PySide6/QtWebEngineWidgets.pyi").touch()
    monkeypatch.setenv("GHEPENSAI_WINDOW_ENGINE", "")
    monkeypatch.setenv("GHEPENSAI_WINDOW_PYTHON", "")
    with zipfile.ZipFile(bundle / "studio.zip", "w") as archive:
        archive.writestr("ghepensai/__main__.py", "")
        archive.writestr("frontend/dist/index.html", "Studio")
    return root


def test_setup_once_and_repair(desktop, monkeypatch):
    calls = []
    interpreter = desktop / ".linux/test/bin/python"

    class Setup:
        stdout = []

        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
            interpreter.parent.mkdir(parents=True, exist_ok=True)
            interpreter.touch()
            (desktop / ".linux/active.json").write_text(json.dumps({"folder": "test"}))

        def wait(self):
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Setup)
    for count in (1, 1, 2):
        if count == 2:
            interpreter.unlink()
        cmd = launcher.prepare(desktop, io.StringIO(), lambda _: None)
        assert cmd[-1] == "--start"
        assert len(calls) == count
        assert calls[-1][-1] == "ghepensai.linux_setup"


def test_failed_setup_can_retry(desktop, monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(launcher.subprocess, "Popen", offline)
    with pytest.raises(OSError, match="offline"):
        launcher.prepare(desktop, io.StringIO(), lambda _: None)
    assert not (desktop / ".desktop-ready").exists()


def test_close_window_is_normal_exit(monkeypatch):
    monkeypatch.setattr(launcher, "WINDOWS", False)
    assert launcher.normal_exit(-signal.SIGTERM)
    assert launcher.normal_exit(0)
    assert not launcher.normal_exit(1)
