"""Installazione Linux x86-64, utilizzabile prima di installare le dipendenze."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ghepensai.linux_gpu import amd_label

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".linux"
ACTIVE = BASE / "active.json"
# Wheel PyTorch 2.11.0 per ROCm 7.2. Non dedurre il target dal solo vendor AMD.
GFX = {90010, 90402, 100300, 110000, 110001, 110002, 120000, 120001}


@dataclass(frozen=True)
class Plan:
    tag: str
    name: str
    memory: int = 0  # MiB
    uuid: str = ""

    def environment(self):
        env = os.environ.copy()
        if self.tag.startswith("cu"):
            env["CUDA_VISIBLE_DEVICES"] = self.uuid
        elif self.tag.startswith("rocm"):
            if self.uuid:
                env["ROCR_VISIBLE_DEVICES"] = self.uuid
            env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        return env

    def packages(self):
        # CTranslate2 HIP richiede libhipblas.so.3 e libamdhip64.so.7.
        torch, vision = ("2.11.0", "0.26.0") if self.tag == "rocm7.2" else ("2.9.1", "0.24.1")
        return [
            f"torch=={torch}+{self.tag}",
            f"torchvision=={vision}+{self.tag}",
            f"torchaudio=={torch}+{self.tag}",
        ]


CPU = Plan("cpu", "CPU")


def nvidia():
    try:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.SubprocessError):
        for path in Path("/sys/bus/pci/devices").glob("*/vendor"):
            try:
                if path.read_text().strip() == "0x10de":
                    print(
                        "NVIDIA rilevata ma nvidia-smi non risponde. Controlla i driver proprietari."
                    )
                    break
            except OSError:
                continue
        return
    for row in csv.reader(rows.splitlines(), skipinitialspace=True):
        try:
            name, uuid, memory, driver = row
            version = tuple(map(int, driver.split(".")))
            size = int(memory)
        except ValueError:
            print("Dati NVIDIA incompleti:", row)
            continue
        print(f"{name} · {size} MiB · driver NVIDIA {driver}")
        if version >= (570, 26):
            tag = "cu128"
        elif version >= (525, 60, 13):
            if version < (560, 28, 3):
                print("CUDA 12.6 in modalità compatibilità. Verifico le operazioni sulla GPU.")
            tag = "cu126"
        else:
            print("Driver precedente a 525.60.13. Aggiornalo per usare i profili CUDA del setup.")
            continue
        yield Plan(tag, name, size, uuid)


def amd(
    nodes=Path("/sys/class/kfd/kfd/topology/nodes"), drm=Path("/sys/class/drm"), dev=Path("/dev")
):
    paths = list(nodes.glob("*/properties"))
    if not paths and any(drm.glob("renderD*/device/mem_info_vram_total")):
        print("Topologia ROCm non disponibile. Controlla il driver amdgpu e /dev/kfd.")
    for path in paths:
        try:
            props = dict(line.split(maxsplit=1) for line in path.read_text().splitlines())
            gfx = int(props["gfx_target_version"])
            if not gfx:
                continue
            render = "renderD" + props["drm_render_minor"]
            card = drm / render / "device"
            size = int((card / "mem_info_vram_total").read_text()) // 2**20
            uid = int(props.get("unique_id", "0"))
            major, minor = divmod(gfx, 10000)
            name = f"AMD gfx{major}{minor // 100:x}{minor % 100:x} · {render}"
            label = amd_label(card)
            print(f"{label} · {name} · {size} MiB" if label else f"{name} · {size} MiB")
            if gfx not in GFX:
                print("Architettura fuori dai profili ROCm del setup.")
                continue
            if not all(
                os.access(node, os.R_OK | os.W_OK) for node in (dev / "kfd", dev / "dri" / render)
            ):
                print(
                    f"Accesso negato a /dev/kfd o /dev/dri/{render}. Controlla i gruppi render e video."
                )
                continue
            yield Plan("rocm7.2", name, size, f"GPU-{uid:016x}" if uid else "")
        except (OSError, KeyError, ValueError) as exc:
            print(f"Lettura GPU AMD incompleta ({path}): {exc}")


def probe(plan):
    import torch
    import torchaudio  # noqa: F401
    import torchvision  # noqa: F401

    if plan.tag.startswith("rocm"):
        # Come nella CLI, inizializzare il runtime HIP prima che hardware importi CTranslate2.
        from ghepensai.whisper_rocm import enable_whisper_rocm

        enable_whisper_rocm()

    from ghepensai.hardware import HardwareBackendManager

    hw = HardwareBackendManager.detect_profile()
    backend = "cpu" if plan == CPU else ("cuda" if plan.tag.startswith("cu") else "rocm")
    if hw.accelerator.value != backend:
        raise RuntimeError(f"Atteso {backend}, rilevato {hw.accelerator.value}")
    print(hw.short_badge, hw.tier.value.upper(), flush=True)
    if backend != "cpu":
        if backend == "rocm":
            props = torch.cuda.get_device_properties(0)
            if (
                props.gcnArchName.split(":")[0] != plan.name.split()[1]
                or abs(props.total_memory / 2**20 - plan.memory) > 512
            ):
                raise RuntimeError("La scheda ROCm attiva non corrisponde a quella selezionata")
        elif hw.device_name != plan.name:
            raise RuntimeError("La scheda CUDA non corrisponde a quella selezionata")
        x = torch.ones((32, 32), device="cuda", dtype=torch.float16)
        torch.testing.assert_close(x @ x, x * 32)
        y = x.to(torch.complex64)
        torch.testing.assert_close(torch.fft.ifft(torch.fft.fft(y)), y)
        torch.cuda.synchronize()
    if backend == "cuda":
        import ctypes

        from ghepensai.hardware import _can_load_cublas12

        if not _can_load_cublas12():
            raise RuntimeError("cuBLAS 12 non disponibile")
        ctypes.CDLL("libcudnn.so.9")
    if backend != "cpu":
        whisper = HardwareBackendManager.get_device_for_task("whisper")
        print(
            "Whisper:",
            "GPU" if whisper == "cuda" else "CPU (accelerazione CTranslate2 non disponibile)",
        )


def verify(folder, plan):
    python = folder / "bin/python"
    subprocess.run([python, "-m", "pip", "check"], check=True)
    subprocess.run(
        [python, "-m", "ghepensai.linux_setup", "--probe", json.dumps(asdict(plan))],
        env=plan.environment(),
        check=True,
        timeout=300,
    )


def install(plan):
    fingerprint = hashlib.sha256(
        (ROOT / "pyproject.toml").read_bytes() + repr(plan.packages()).encode()
    ).hexdigest()
    if ACTIVE.exists():
        try:
            state = json.loads(ACTIVE.read_text())
            if state["plan"] == asdict(plan):
                if state["signature"] != fingerprint:
                    python = BASE / state["folder"] / "bin/python"
                    subprocess.run([python, "-m", "ghepensai.dependencies", *plan.packages()], check=True)
                verify(BASE / state["folder"], plan)
                print("Ambiente già installato e verificato.")
                return
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"Ripeto l'installazione in un nuovo ambiente ({exc}).")
    folder = Path(tempfile.mkdtemp(prefix=plan.tag + "-", dir=BASE))
    pip = [folder / "bin/python", "-m", "pip", "install", "--progress-bar", "on"]
    try:
        subprocess.run([sys.executable, "-m", "venv", folder], check=True)
        # Barra nativa anche durante Installing collected packages.
        subprocess.run([*pip, "pip>=26.1"], check=True)
        print(f"Installazione PyTorch {plan.tag}. Il download può richiedere diversi GB.")
        subprocess.run(
            [*pip, "--index-url", f"https://download.pytorch.org/whl/{plan.tag}", *plan.packages()],
            check=True,
        )
        print("Installazione GhePensAI e dipendenze audio…")
        subprocess.run([*pip, *plan.packages(), "-e", "."], check=True)
        print("Controllo dipendenze, GPU e runtime Whisper…")
        verify(folder, plan)
        pending = folder / "active.json"
        pending.write_text(
            json.dumps(dict(folder=folder.name, plan=asdict(plan), signature=fingerprint))
        )
        pending.replace(ACTIVE)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def start(args):
    state = json.loads(ACTIVE.read_text())
    plan = Plan(**state["plan"])
    python = BASE / state["folder"] / "bin/python"
    if not python.is_file():
        raise SystemExit("Ambiente mancante. Ripeti ./INSTALLA.sh")
    os.execve(python, [str(python), "-m", "ghepensai", "studio", *args], plan.environment())


def main(args):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("Setup per Linux x86-64.")
    os.chdir(ROOT)
    if args[:1] == ["--start"]:
        return start(args[1:])
    if args[:1] == ["--probe"]:
        return probe(Plan(**json.loads(args[1])))
    if args not in ([], ["--cpu"], ["--diagnosi"]):
        raise SystemExit("Uso: ./INSTALLA.sh [--diagnosi | --cpu]")
    print(f"Linux · Python {platform.python_version()}")
    if not shutil.which("ffmpeg"):
        print("FFmpeg mancante. Su Zorin installa il pacchetto ffmpeg prima di elaborare audio.")
    if not shutil.which("g++") or not (Path(sysconfig.get_path("include")) / "Python.h").exists():
        print("Per compilare i pacchetti audio possono servire build-essential e python3-dev.")
    plans = (
        []
        if args == ["--cpu"]
        else sorted([*nvidia(), *amd()], key=lambda p: p.memory, reverse=True)
    )
    plans.append(CPU)
    print("Ordine di prova:", " → ".join(p.tag for p in plans))
    if args == ["--diagnosi"]:
        return
    BASE.mkdir(exist_ok=True)
    for plan in plans:
        try:
            install(plan)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Tentativo {plan.tag} fallito: {exc}")
            continue
        print(
            f"Installazione completata ({plan.tag}). Avvia ./AVVIA.sh. I modelli AI si scaricano al primo utilizzo."
        )
        return
    raise SystemExit("Installazione fallita. L'ambiente precedente resta invariato.")


if __name__ == "__main__":
    main(sys.argv[1:])
