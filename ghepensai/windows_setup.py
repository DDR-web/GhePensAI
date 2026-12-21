"""Installazione Windows x64. Eseguire con py -3.12 -m ghepensai.windows_setup."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ghepensai.utils import find_ffmpeg
from ghepensai.windows_gpu import GPU, inventory, key

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".windows"
ACTIVE = BASE / "active.json"
# AMD ROCm 10.2.0, Adrenalin 26.11.2. Solo modelli con target esplicito.
TARGETS = {
    "9070": "gfx1201",
    "9070 XT": "gfx1201",
    "9060 XT": "gfx1200",
    "7900 XT": "gfx1100",
    "7900 XTX": "gfx1100",
    "7900 GRE": "gfx1100",
    "7800 XT": "gfx1101",
    "7700 XT": "gfx1101",
    "7700": "gfx1101",
    "7600 XT": "gfx1102",
    "7600": "gfx1102",
}
DRIVER = (32, 0, 32029, 2010)


def candidates(gpus: list[GPU], build: int):
    for gpu in gpus:
        if gpu.vendor == 0x10DE:
            yield "cuda", gpu.name, ""
        if gpu.vendor != 0x1002:
            continue
        model = re.fullmatch(r"AMD Radeon(?:\(TM\))? RX (.+)", gpu.name.strip(), re.I)
        target = TARGETS.get(model[1].upper()) if model else None
        if target:
            if build >= 26200 and gpu.driver >= DRIVER:
                yield "rocm", gpu.name, target
            else:
                print(
                    "ROCm escluso. Verificare Windows 11 25H2 e driver Adrenalin "
                    "26.11.2 o successivo su https://www.amd.com/en/support"
                )
    if gpus:
        yield "directml", "", ""
    yield "cpu", "", ""


def packages(backend, target):
    if backend == "rocm":
        return [
            "--index-url",
            "https://stable.repo.amd.com/rocm/whl-next/",
            f"torch[device-{target}]==2.14.0+rocm10.2.0",
            f"torchvision[device-{target}]==0.29.0+rocm10.2.0",
            "torchaudio==2.11.0.3+rocm10.2.0",
        ]
    if backend == "directml":
        return ["torch-directml==0.2.5.dev240914", "torchaudio==2.4.1"]
    tag = {"cuda": "cu128", "cpu": "cpu"}[backend]
    return [
        "--index-url",
        f"https://download.pytorch.org/whl/{tag}",
        f"torch==2.9.1+{tag}",
        f"torchvision==0.24.1+{tag}",
        f"torchaudio==2.9.1+{tag}",
    ]


def environment(backend, index):
    env = os.environ.copy()
    if index is not None:
        # Rendere la dedicata il dispositivo logico 0 anche per BTC e CTranslate2.
        env["CUDA_VISIBLE_DEVICES"] = str(index)
        if backend == "rocm":
            env["HIP_VISIBLE_DEVICES"] = str(index)
    return env


def probe(backend, name, output=None):
    import torch

    if backend in ("rocm", "cuda"):
        if bool(torch.version.hip) != (backend == "rocm"):
            raise RuntimeError("Backend PyTorch errato")
        for i in range(torch.cuda.device_count()):
            if key(torch.cuda.get_device_name(i)) == key(name):
                break
        else:
            raise RuntimeError(f"GPU non visibile a PyTorch: {name}")
        if output:
            Path(output).write_text(str(i))
            return
        if i != 0:
            raise RuntimeError("La GPU scelta non è il dispositivo logico 0")
        x = torch.ones((32, 32), device="cuda", dtype=torch.float16)
        if not (x @ x == 32).all().item():
            raise RuntimeError("Test FP16 fallito")
        y = x.to(torch.complex64)
        torch.testing.assert_close(torch.fft.ifft(torch.fft.fft(y)), y)
        torch.cuda.synchronize()

    import torchaudio  # noqa: F401
    import torchvision  # noqa: F401

    from ghepensai.hardware import HardwareBackendManager

    hw = HardwareBackendManager.detect_profile()
    if hw.accelerator.value != backend:
        raise RuntimeError(f"Atteso {backend}, rilevato {hw.accelerator.value}")
    if backend == "directml":
        z = torch.ones(4).to(hw.torch_device)
        torch.testing.assert_close((z + z).cpu(), torch.full((4,), 2.0))
    print(f"{hw.short_badge} - {hw.tier.value.upper()}")


def install(backend, name, target):
    spec = packages(backend, target)
    signature = hashlib.sha256(
        (ROOT / "pyproject.toml").read_bytes() + repr(spec).encode()
    ).hexdigest()
    if ACTIVE.exists():
        try:
            active = json.loads(ACTIVE.read_text())
            if active.get("backend") == backend and active.get("name") == name:
                existing = BASE / active["folder"] / "Scripts" / "python.exe"
                if active.get("signature") != signature:
                    subprocess.run([existing, "-m", "ghepensai.dependencies", *spec], check=True)
                subprocess.run([existing, "-m", "pip", "check"], check=True)
                subprocess.run(
                    [existing, "-m", "ghepensai.windows_setup", "--probe", backend, name],
                    env=environment(backend, active["index"]),
                    check=True,
                    timeout=180,
                )
                print("Ambiente già installato e verificato.")
                return
        except (OSError, KeyError, ValueError, subprocess.SubprocessError):
            print("Ambiente precedente non verificato, provo una nuova installazione.")
    folder = Path(tempfile.mkdtemp(prefix=backend + "-", dir=BASE))
    python = folder / "Scripts" / "python.exe"
    pip = [python, "-m", "pip"]
    test = [python, "-m", "ghepensai.windows_setup", "--probe", backend, name]
    index = None
    try:
        subprocess.run([sys.executable, "-m", "venv", folder], check=True)
        # Barra nativa anche durante Installing collected packages.
        subprocess.run([*pip, "install", "pip>=26.1"], check=True)
        print("Download e installazione librerie GPU/CPU. Possono servire diversi GB.", flush=True)
        subprocess.run([*pip, "install", "--progress-bar", "on", *spec], check=True)
        if backend in ("cuda", "rocm"):
            result = folder / "index"
            subprocess.run([*test, result], check=True, timeout=120)
            index = int(result.read_text())
        print("Installazione di GhePensAI e delle librerie audio...", flush=True)
        # Impedisce al resolver di sostituire le wheel GPU con quelle PyPI.
        pins = folder / "torch.txt"
        frozen = subprocess.check_output([*pip, "freeze"], text=True)
        pins.write_text(
            "".join(
                line + "\n"
                for line in frozen.splitlines()
                if line.startswith(("torch==", "torchvision==", "torchaudio=="))
            )
        )
        subprocess.run(
            [*pip, "install", "--progress-bar", "on", "-c", pins, "-e", ".[directml]" if backend == "directml" else "."],
            check=True,
        )
        print("Verifica dipendenze e calcolo sul dispositivo...", flush=True)
        subprocess.run([*pip, "check"], check=True)
        subprocess.run(test, env=environment(backend, index), check=True, timeout=180)
        state = dict(
            folder=folder.name, backend=backend, index=index, signature=signature, name=name
        )
        pending = folder / "active.json"
        pending.write_text(json.dumps(state))
        pending.replace(ACTIVE)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", nargs="+")
    parser.add_argument("--diagnosi", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (
        sys.platform != "win32"
        or sys.version_info[:2] != (3, 12)
        or platform.machine().lower() not in ("amd64", "x86_64")
        or sys.maxsize < 2**32
    ):
        raise SystemExit("Serve Python 3.12 x64 su Windows.")
    if args.probe:
        probe(*args.probe)
        return
    os.chdir(ROOT)
    build = sys.getwindowsversion().build
    print(f"Windows build {build} - Python {platform.python_version()}")
    if not find_ffmpeg():
        print("Attenzione: installare FFmpeg nel PATH prima di elaborare audio.")
    try:
        gpus = inventory()
    except OSError as exc:
        print(f"Rilevamento DXGI fallito: {exc}")
        gpus = []
    for gpu in gpus:
        driver = ".".join(map(str, gpu.driver)) or "sconosciuto"
        print(
            f"{gpu.name} - {gpu.memory / 2**30:.1f} GiB - PCI {gpu.vendor:04X}:{gpu.device:04X} - driver {driver}"
        )
    plans = list(candidates([] if args.cpu else gpus, build))
    print("Ordine di prova:", " > ".join(b for b, _, _ in plans))
    if args.diagnosi:
        return
    BASE.mkdir(exist_ok=True)
    for backend, name, target in plans:
        print(f"Installazione {backend} {name} {target}. Attendere la verifica finale.", flush=True)
        try:
            install(backend, name, target)
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"Installazione {backend} fallita: {exc}", flush=True)
            continue
        print(
            "Installazione completata. Apri AVVIA.bat. I modelli AI si scaricano al primo utilizzo."
        )
        return
    raise SystemExit("Installazione fallita. Controllare gli errori sopra.")


if __name__ == "__main__":
    main()
