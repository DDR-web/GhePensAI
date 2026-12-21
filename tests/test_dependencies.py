from pathlib import Path
from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement

from ghepensai import dependencies, download_progress
from ghepensai.model_manager import ModelManager


@pytest.mark.parametrize(
    "system,arch,python,backend,expected",
    [
        ("linux", "x86_64", "3.10", False, {"tomli"}),
        ("linux", "x86_64", "3.12", False, set()),
        ("win32", "AMD64", "3.12", True, {"torch-directml"}),
        ("win32", "AMD64", "3.12", False, set()),
        ("win32", "ARM64", "3.12", True, set()),
        ("win32", "x86", "3.12", True, set()),
        ("darwin", "arm64", "3.13", False, {"mlx-whisper", "audioop-lts"}),
        ("darwin", "x86_64", "3.12", False, set()),
    ],
)
def test_platform_dependencies(system, arch, python, backend, expected):
    env = {"sys_platform": system, "platform_machine": arch, "python_version": python}
    specs = dependencies.required(Path("pyproject.toml"), backend, env)
    names = {Requirement(s).name for s in specs}
    assert (
        names & {"torch-directml", "mlx-whisper", "audioop-lts", "tomli", "pytest", "ruff"}
        == expected
    )
    assert "ffmpeg-python" not in names


def test_updater_handles_combined_markers_and_installed_versions(monkeypatch):
    from ghepensai.updater import _extract_safe_new_deps

    good = "package>=1; python_version >= '3.10' and sys_platform != 'never'"
    wrong = "other; python_version < '3.10' or platform_machine == 'unknown-target'"
    assert _extract_safe_new_deps([], [good, wrong, good, "torch==9"]) == [good]
    monkeypatch.setattr(dependencies, "version", lambda name: "2.5.0")
    assert dependencies.satisfied("package>=2,<3")
    assert not dependencies.satisfied("package>=3")


def test_only_needed_weights_and_reuse(tmp_path, monkeypatch):
    manager = ModelManager(tmp_path)
    monkeypatch.setattr(manager, "_snapshots", lambda spec: [tmp_path / spec.id])
    fetch = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(download_progress, "snapshot_download", fetch)
    manager.download_model("btc_neural_170")
    patterns = fetch.call_args.kwargs["allow_patterns"]
    assert "btc_model_large_voca.pt" in patterns
    assert "btc_src/transformer_modules.py" in patterns
    assert "btc_model.pt" not in patterns
    folder = tmp_path / "btc_neural_170/snapshots/main"
    for name in patterns:
        item = folder / name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(b"test")
    marker = folder / "btc_src/__init__.py"
    marker.write_bytes(b"")
    assert manager.is_model_downloaded("btc_neural_170")
    assert manager.download_model("btc_neural_170") == folder
    marker.unlink()
    assert not manager.is_model_downloaded("btc_neural_170")
    marker.touch()
    (folder / "btc_model_large_voca.pt").write_bytes(b"")
    assert not manager.is_model_downloaded("btc_neural_170")
    fetch.assert_called_once()
    manager.download_model("qwen3_asr_0_6b")
    assert "*.safetensors" in fetch.call_args.kwargs["allow_patterns"]
    assert "*.bin" not in fetch.call_args.kwargs["allow_patterns"]


def test_slim_download_omits_foreign_blobs(tmp_path):
    import shutil
    import subprocess

    import SCARICA

    if not shutil.which("git"):
        pytest.skip("Serve Git")
    repo = tmp_path / "source"
    repo.mkdir()

    def git(directory, *args):
        return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()

    git(repo, "init", "-b", "main")
    git(repo, "config", "uploadpack.allowFilter", "true")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    shared = {"ghepensai/cli.py", "frontend/dist/index.html", "pyproject.toml", "LICENSE"}
    linux = {"ghepensai/linux_gpu.py", "ghepensai/linux_setup.py"}
    windows = {"ghepensai/windows_setup.py", "AVVIA.bat", "INSTALLA.bat", "run_studio.ps1"}
    unix = {"INSTALLA.sh", "AVVIA.sh", "run_studio.sh"}
    rocm = {"ghepensai/whisper_rocm.py"}
    mlx = {"ghepensai/transcriber/mlx_adapter.py"}
    files = shared | linux | windows | unix | rocm | mlx | {"tests/test_x.py", "assets/demo.mp4"}
    for name in files:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "test",
    )
    blobs = {name: git(repo, "rev-parse", "HEAD:" + name) for name in files}
    for system, arch, wanted in [
        ("Linux", "x86_64", linux | unix | rocm),
        ("Windows", "AMD64", windows | rocm),
        ("Darwin", "arm64", unix | mlx),
        ("Darwin", "x86_64", unix),
    ]:
        dest = tmp_path / (system + arch)
        SCARICA.download(dest, system, arch, repo.as_uri())
        missing = git(dest, "rev-list", "--objects", "--missing=print", "HEAD").splitlines()
        for name in files:
            assert (dest / name).is_file() == (name in shared | wanted)
            if name not in shared | wanted:
                assert "?" + blobs[name] in missing
        assert git(dest, "status", "--porcelain") == ""
