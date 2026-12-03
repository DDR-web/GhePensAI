"""
Test per il modulo ghepensai.utils (cross-platform file opening).
"""

from pathlib import Path
from unittest.mock import patch
import pytest

from ghepensai.utils import open_file_in_default_app


def test_open_file_non_existent(tmp_path: Path):
    non_existent = tmp_path / "does_not_exist.pdf"
    assert open_file_in_default_app(non_existent) is False


def test_open_file_windows(tmp_path: Path):
    test_file = tmp_path / "test.pdf"
    test_file.touch()

    with patch("sys.platform", "win32"), patch("os.startfile", create=True) as mock_startfile:
        assert open_file_in_default_app(test_file) is True
        mock_startfile.assert_called_once_with(str(test_file.resolve()))


def test_open_file_mac(tmp_path: Path):
    test_file = tmp_path / "test.pdf"
    test_file.touch()

    with patch("sys.platform", "darwin"), patch("subprocess.Popen") as mock_popen:
        assert open_file_in_default_app(test_file) is True
        mock_popen.assert_called_once_with(["open", str(test_file.resolve())])


def test_open_file_linux(tmp_path: Path):
    test_file = tmp_path / "test.pdf"
    test_file.touch()

    with patch("sys.platform", "linux"), patch("subprocess.Popen") as mock_popen:
        assert open_file_in_default_app(test_file) is True
        mock_popen.assert_called_once_with(["xdg-open", str(test_file.resolve())])


def test_open_file_fallback_webbrowser(tmp_path: Path):
    test_file = tmp_path / "test.pdf"
    test_file.touch()

    with patch("sys.platform", "linux"), \
         patch("subprocess.Popen", side_effect=OSError("xdg-open fail")), \
         patch("webbrowser.open", return_value=True) as mock_webbrowser:
        assert open_file_in_default_app(test_file) is True
        mock_webbrowser.assert_called_once_with(test_file.resolve().as_uri())
