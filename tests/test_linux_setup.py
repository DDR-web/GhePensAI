import json
import os
import subprocess
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from ghepensai import linux_setup as setup


@pytest.mark.parametrize(
    ("driver", "tag"),
    [
        ("570.26", "cu128"),
        ("580.60.01", "cu128"),
        ("560.28.03", "cu126"),
        ("550.120", "cu126"),
        ("525.60.13", "cu126"),
        ("525.60.12", None),
    ],
)
def test_rtx3050(monkeypatch, driver, tag):
    output = f"NVIDIA GeForce RTX 3050 Laptop GPU, GPU-abcd, 4096, {driver}\n"
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: output)
    plans = list(setup.nvidia())
    if not tag:
        assert plans == []
        return
    (plan,) = plans
    assert (plan.tag, plan.memory) == (tag, 4096)
    assert plan.environment()["CUDA_VISIBLE_DEVICES"] == "GPU-abcd"
    assert all(package.endswith("+" + tag) for package in plan.packages())


def test_amdgpu(tmp_path):
    for i, gfx in enumerate((100306, 110001)):
        node = tmp_path / str(i)
        node.mkdir()
        (node / "properties").write_text(
            f"gfx_target_version {gfx}\ndrm_render_minor {i}\nunique_id 42\n"
        )
        card = tmp_path / f"renderD{i}" / "device"
        card.mkdir(parents=True)
        (card / "mem_info_vram_total").write_text(str(16 << 30))
    assert not list(setup.amd(tmp_path, tmp_path, tmp_path))
    (tmp_path / "kfd").touch()
    (tmp_path / "dri").mkdir()
    (tmp_path / "dri/renderD1").touch()
    (plan,) = setup.amd(tmp_path, tmp_path, tmp_path)
    assert plan.environment()["ROCR_VISIBLE_DEVICES"] == "GPU-000000000000002a"
    assert plan.memory == 16384
    assert plan.tag == "rocm7.2"
    (card / "device").write_text("0x747e")
    (card / "revision").write_text("0xc8")
    ids = tmp_path / "ids"
    ids.write_text("747E, FF, RX 7700 XT\n747E, C8, RX 7800 XT\n")
    assert setup.amd_label(card, ids) == "RX 7800 XT"


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "BASE", tmp_path)
    monkeypatch.setattr(setup, "ACTIVE", tmp_path / "active.json")
    monkeypatch.setattr(setup, "nvidia", lambda: [setup.Plan("cu128", "RTX", 4096, "GPU-a")])
    monkeypatch.setattr(setup, "amd", lambda: [])
    monkeypatch.setattr(setup, "verify", Mock())
    monkeypatch.setattr(subprocess, "run", Mock())
    return tmp_path


def test_fallback_and_reuse(isolated):
    setup.verify.side_effect = [subprocess.CalledProcessError(1, "probe"), None, None]
    setup.main([])
    assert json.loads(setup.ACTIVE.read_text())["plan"] == asdict(setup.CPU)
    assert not list(isolated.glob("cu128-*"))
    subprocess.run.reset_mock()
    setup.main(["--cpu"])
    subprocess.run.assert_not_called()


def test_preserve_previous(isolated):
    setup.ACTIVE.write_text('{"signature":"old"}')
    subprocess.run.side_effect = OSError("pip")
    with pytest.raises(SystemExit):
        setup.main([])
    assert json.loads(setup.ACTIVE.read_text()) == {"signature": "old"}


def test_diagnostics_no_install(isolated):
    setup.main(["--diagnosi"])
    subprocess.run.assert_not_called()
    assert not setup.ACTIVE.exists()


def test_start(isolated, monkeypatch):
    setup.main([])
    folder = isolated / json.loads(setup.ACTIVE.read_text())["folder"]
    (folder / "bin").mkdir()
    (folder / "bin/python").touch()
    execute = Mock()
    monkeypatch.setattr(os, "execve", execute)
    setup.start(["--help"])
    python, args, env = execute.call_args.args
    assert python == folder / "bin/python"
    assert args[1:] == ["-m", "ghepensai", "studio", "--help"]
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-a"


def test_rocm_model_from_pci_slot(monkeypatch):
    from types import SimpleNamespace

    from ghepensai import linux_gpu

    lookup = Mock(return_value="AMD Radeon RX 7800 XT")
    monkeypatch.setattr(linux_gpu, "amd_label", lookup)
    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=3, pci_device_id=0)
    assert linux_gpu.rocm_name(props, "AMD") == "AMD Radeon RX 7800 XT"
    assert lookup.call_args.args[0].name == "0000:03:00.0"
    assert linux_gpu.rocm_name(object(), "AMD") == "AMD"


def test_rocm_runtime_uses_hip7_for_whisper():
    plan = setup.Plan("rocm7.2", "AMD gfx1101")
    assert plan.packages() == [
        "torch==2.11.0+rocm7.2",
        "torchvision==0.26.0+rocm7.2",
        "torchaudio==2.11.0+rocm7.2",
    ]


def test_laptop_uses_nvidia_when_integrated_is_unsupported(monkeypatch, tmp_path):
    isolated = tmp_path
    node = isolated / "0"
    node.mkdir()
    (node / "properties").write_text("gfx_target_version 90012\ndrm_render_minor 128\n")
    card = isolated / "renderD128" / "device"
    card.mkdir(parents=True)
    (card / "mem_info_vram_total").write_text(str(512 << 20))
    monkeypatch.setattr(setup, "BASE", isolated)
    detect = setup.amd
    monkeypatch.setattr(setup, "amd", lambda: detect(isolated, isolated, isolated))
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **k: "NVIDIA GeForce RTX 3050 Laptop GPU, GPU-1234, 4096, 580.95.05",
    )
    install = Mock()
    monkeypatch.setattr(setup, "install", install)
    setup.main([])
    assert install.call_args.args[0].tag == "cu128"


def test_existing_dependencies_checked_before_rebuilding(isolated):
    setup.main(["--cpu"])
    state = json.loads(setup.ACTIVE.read_text())
    state["signature"] = "previous-release"
    setup.ACTIVE.write_text(json.dumps(state))
    subprocess.run.reset_mock()
    setup.main(["--cpu"])
    subprocess.run.assert_called_once()
    assert "ghepensai.dependencies" in subprocess.run.call_args.args[0]
    assert json.loads(setup.ACTIVE.read_text())["folder"] == state["folder"]
