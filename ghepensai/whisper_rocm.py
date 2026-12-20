"""Installazione isolata delle wheel ufficiali HIP al primo avvio di Studio."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile

VERSION = "4.9.4"
DIGESTS = {
    "Linux": "09589137bfdd0fffdb51f24b5ecc8c40702a325b487be016dc78a4ba76a1f377",
    "Windows": "44e3a0f17f7b3423cb2b09ea6964c415999bd355d1b5d341d1b66387535c66f6",
}
logger = logging.getLogger(__name__)


def _download(system: str, archive: Path) -> None:
    url = (f"https://github.com/OpenNMT/CTranslate2/releases/download/v{VERSION}/"
           f"rocm-python-wheels-{system}.zip")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=30) as response, archive.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != DIGESTS[system]:
        raise ValueError("checksum dell'archivio ROCm non valido")


def _extract(archive: Path, folder: Path) -> None:
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    supported = set(sys_tags())
    with ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if not member.endswith(".whl"):
                continue
            name, version, _, tags = parse_wheel_filename(Path(member).name)
            if name == "ctranslate2" and str(version) == VERSION and supported.intersection(tags):
                # Archivio a hash fissato. Le wheel incluse sono autonome.
                wheel = folder.parent / "runtime.whl"
                with bundle.open(member) as src, wheel.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                with ZipFile(wheel) as package:
                    package.extractall(folder)
                return
    raise RuntimeError("nessuna wheel per questa versione di Python e del sistema")


def _probe(folder: Path) -> None:
    # Un errore nativo del runtime non deve interrompere il processo di Studio.
    code = """
import sys, torch
sys.path.insert(0, sys.argv[1])
import ctranslate2 as ct
if not ct.get_cuda_device_count() or 'float16' not in ct.get_supported_compute_types('cuda'):
    raise RuntimeError('GPU ROCm non compatibile con Whisper FP16')
"""
    subprocess.run([sys.executable, "-c", code, str(folder)], check=True, timeout=60)


def _prepare(base: Path, system: str) -> Path | None:
    target = base / f"ct2-rocm-{VERSION}-{sys.implementation.cache_tag}"
    if target.is_dir():
        _probe(target)
        return target
    if os.getenv("HF_HUB_OFFLINE") == "1":
        return None
    base.mkdir(parents=True, exist_ok=True)
    failed = target.with_name(target.name + ".retry")
    if failed.exists() and time.time() - failed.stat().st_mtime < 3600:
        return None
    print("Configurazione iniziale di Whisper per AMD ROCm in corso…", file=sys.stderr)
    try:
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            archive = Path(tmp) / "rocm.zip"
            runtime = Path(tmp) / "runtime"
            _download(system, archive)
            _extract(archive, runtime)
            _probe(runtime)
            if not target.exists():
                runtime.rename(target)
    except Exception:
        failed.touch()
        raise
    failed.unlink(missing_ok=True)
    return target


def enable_whisper_rocm() -> None:
    system = platform.system()
    if (system not in DIGESTS or platform.machine().lower() not in ("x86_64", "amd64")
            or os.getenv("WHISPER_DEVICE", "").lower() == "cpu"
            or "ctranslate2" in sys.modules):
        return
    if system == "Linux" and not Path("/dev/kfd").exists():
        return
    try:
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            return
        root = os.getenv("LOCALAPPDATA" if system == "Windows" else "XDG_DATA_HOME")
        base = Path(root) if root else Path.home() / ".local" / "share"
        runtime = _prepare(base / "ghepensai", system)
        if runtime:
            sys.path.insert(0, str(runtime))
            try:
                import ctranslate2  # noqa: F401
            finally:
                sys.path.remove(str(runtime))
    except Exception as exc:
        logger.warning("Whisper ROCm non disponibile (%s). Uso il runtime standard.", exc)
