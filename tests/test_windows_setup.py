import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ghepensai import windows_gpu as gpu
from ghepensai import windows_setup as setup
from ghepensai import windows_start as start

RX = gpu.GPU("AMD Radeon RX 7800 XT", 0x1002, 0x747E, 16 << 30, setup.DRIVER)
IGPU = gpu.GPU("AMD Radeon(TM) Graphics", 0x1002, 1, 512 << 20)
NVIDIA = gpu.GPU("NVIDIA GeForce RTX 4060", 0x10DE, 2, 8 << 30)


def test_rx_plan():
    plans = list(setup.candidates([IGPU, RX], 26200))
    assert plans == [("rocm", RX.name, "gfx1101"), ("directml", "", ""), ("cpu", "", "")]
    packages = setup.packages("rocm", plans[0][2])
    assert "torch[device-gfx1101]==2.14.0+rocm10.2.0" in packages
    assert not any("directml" in package for package in packages)


@pytest.mark.parametrize(
    ("devices", "build", "first"),
    [
        ([], 26200, "cpu"),
        ([RX], 26100, "directml"),
        ([IGPU], 26200, "directml"),
        ([gpu.GPU(RX.name, RX.vendor, RX.device, RX.memory)], 26200, "directml"),
        ([NVIDIA], 26200, "cuda"),
    ],
)
def test_candidates(devices, build, first):
    assert next(setup.candidates(devices, build))[0] == first
    assert setup.packages(first, "")


def test_directml_index(monkeypatch):
    monkeypatch.setattr(gpu, "inventory", lambda: [RX, IGPU])
    dml = SimpleNamespace(
        device_count=lambda: 2,
        device=lambda i: i,
        device_name=lambda i: [IGPU, RX][i].name + "\x00",
    )
    assert gpu.directml_device(dml) == (1, RX.name, 16)


def test_install_and_launch(tmp_path, monkeypatch):
    for module in (setup, start):
        monkeypatch.setattr(module, "BASE", tmp_path)
        monkeypatch.setattr(module, "ACTIVE", tmp_path / "active.json")

    def run(cmd, **kwargs):
        if "venv" in cmd:
            scripts = cmd[-1] / "Scripts"
            scripts.mkdir()
            (scripts / "python.exe").touch()
        elif "--probe" in cmd:
            if cmd[-1] == RX.name:
                assert kwargs["env"]["HIP_VISIBLE_DEVICES"] == "1"
            else:
                cmd[-1].write_text("1")
        elif "-c" in cmd:
            assert "torch==2.14.0+rocm10.2.0" in cmd[cmd.index("-c") + 1].read_text()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "torch==2.14.0+rocm10.2.0\n")
    setup.install("rocm", RX.name, "gfx1101")
    previous = setup.ACTIVE.read_bytes()
    setup.install("rocm", RX.name, "gfx1101")
    assert setup.ACTIVE.read_bytes() == previous
    call = Mock(return_value=0)
    monkeypatch.setattr(subprocess, "call", call)
    assert start.main() == 0
    assert call.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"] == "1"
    assert call.call_args.args[0][0].is_file()


def test_failed_install_keeps_active(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "BASE", tmp_path)
    monkeypatch.setattr(setup, "ACTIVE", tmp_path / "active.json")
    setup.ACTIVE.write_text("old")
    monkeypatch.setattr(
        subprocess, "run", Mock(side_effect=subprocess.CalledProcessError(1, "pip"))
    )
    with pytest.raises(subprocess.CalledProcessError):
        setup.install("rocm", RX.name, "gfx1101")
    assert setup.ACTIVE.read_text() == "old"
    assert list(tmp_path.iterdir()) == [setup.ACTIVE]


def test_cpu_does_not_change_parent_environment():
    assert setup.environment("cpu", None) == os.environ


def test_dxgi_enumeration(monkeypatch):
    monkeypatch.setattr(gpu, "_drivers", lambda: {gpu.key(RX.name): RX.driver})
    monkeypatch.setattr(gpu.c, "OleDLL", lambda dll: Mock(), raising=False)
    cards = [IGPU, RX, IGPU]
    released = []

    def call(obj, slot, *args):
        if slot == 12:
            index, adapter = args
            if index.value == len(cards):
                return 0x887A0002
            adapter.contents.value = index.value + 1
        elif slot == 10:
            card = cards[obj.value - 1]
            desc = args[0].contents
            desc.name, desc.memory = card.name, card.memory
            desc.vendor, desc.device = card.vendor, card.device
            desc.flags = 2 if obj.value == 3 else 0
        elif slot == 2:
            released.append(obj.value)
        return 0

    monkeypatch.setattr(gpu, "_call", call)
    assert gpu.inventory() == [RX, IGPU]
    assert released == [1, 2, 3, None]


def test_wrong_card_rejected(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", "10.2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: [IGPU, RX][i].name)
    with pytest.raises(RuntimeError, match="logico 0"):
        setup.probe("rocm", RX.name)


def test_select_best_cuda_device_prefers_dedicated_gpu(monkeypatch):
    import torch

    from ghepensai.hardware import _select_best_cuda_device

    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(gpu, "inventory", lambda: [RX, IGPU])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: [IGPU, RX][i].name)
    assert _select_best_cuda_device() == 1
