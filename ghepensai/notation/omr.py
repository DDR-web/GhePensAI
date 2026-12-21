"""Motore ottico esterno, eseguito localmente in una cartella temporanea."""

import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.request
from io import BytesIO
from pathlib import Path

VERSION = "5.11.0"
URL = f"https://github.com/Audiveris/audiveris/releases/download/{VERSION}/Audiveris-{VERSION}-ubuntu22.04-x86_64.deb"
SHA256 = "ae714594f40e54b1a4951fc3f914f08ae38fe5d07b7f2283b1a904fdb6e0a318"


def executable(stop):
    for candidate in (
        os.getenv("GHEPENSAI_AUDIVERIS"),
        shutil.which("Audiveris"),
        shutil.which("audiveris"),
        Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Audiveris/Audiveris.exe",
        "/Applications/Audiveris.app/Contents/MacOS/Audiveris",
    ):
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or not shutil.which("dpkg-deb")
    ):
        raise ValueError(
            "Installa Audiveris e riavvia GhePensAI oppure imposta GHEPENSAI_AUDIVERIS con il percorso dell’eseguibile."
        )
    cache = Path.home() / ".cache" / "ghepensai"
    target = cache / f"audiveris-{VERSION}"
    relative = "opt/audiveris/bin/Audiveris"
    if not (target / relative).is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            package = Path(tmp) / "audiveris.deb"
            digest = hashlib.sha256()
            with urllib.request.urlopen(URL, timeout=45) as source, package.open("wb") as file:
                while data := source.read(1024 * 1024):
                    if stop.is_set() or file.tell() > 85_000_000:
                        raise ValueError("Download interrotto.")
                    digest.update(data)
                    file.write(data)
            if digest.hexdigest() != SHA256:
                raise ValueError("Download Audiveris non integro.")
            folder = Path(tmp) / "pkg"
            subprocess.run(["dpkg-deb", "-x", package, folder], check=True, timeout=120)
            if not (folder / relative).is_file():
                raise ValueError("Pacchetto Audiveris incompleto.")
            folder.rename(target)
    return target / relative


def pdf_preview(data, stop):
    """Render bounded grayscale pages even without a browser PDF viewer."""
    import base64

    try:
        import pymupdf as fitz
    except ImportError:  # PyMuPDF 1.23
        import fitz

    pages = []
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or not len(doc):
                raise ValueError("Scegli un PDF leggibile senza password.")
            if len(doc) > 20:
                raise ValueError("Dividi lo spartito in documenti di massimo 20 pagine.")
            for page in doc:
                if stop.is_set():
                    raise ValueError("Importazione annullata.")
                side = max(page.rect.width, page.rect.height)
                if side < 1 or side > 2400:
                    raise ValueError("Dimensioni pagina non supportate. Usa un PDF in formato A4.")
                scale = 2000 / side
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
                pages.append(base64.b64encode(pix.tobytes("jpg", jpg_quality=87)).decode("ascii"))
    except RuntimeError as exc:
        raise ValueError("PDF non leggibile. Verifica il file o prova con una foto.") from exc
    return pages


def recognize(data, suffix, stop):
    from PIL import Image, ImageOps

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        source = folder / ("score.pdf" if suffix == ".pdf" else "score.png")
        if suffix == ".pdf":
            if not data.startswith(b"%PDF-"):
                raise ValueError("PDF non valido.")
            source.write_bytes(data)
        else:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
                if image.width * image.height > 40_000_000:
                    raise ValueError("Foto troppo grande. Ritaglia il pentagramma.")
                rgba = ImageOps.exif_transpose(image).convert("RGBA")
                page = Image.new("RGB", rgba.size, "white")
                page.paste(rgba, mask=rgba.getchannel("A"))
                page.save(source)
        dest = folder / "result"
        command = [
            str(executable(stop)),
            "-batch",
            "-export",
            "-output",
            str(dest),
            "--",
            str(source),
        ]
        deadline = time.monotonic() + 300
        with subprocess.Popen(
            command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as process:
            while process.poll() is None:
                if stop.wait(0.2) or time.monotonic() > deadline:
                    process.kill()
                    raise ValueError("Lettura interrotta. Prova con una sola pagina.")
        results = list(dest.rglob("*.mxl"))
        if process.returncode or len(results) != 1:
            raise ValueError(
                "Spartito non leggibile come brano unico. Prova una pagina nitida, dritta e completa."
            )
        with results[0].open("rb") as file:
            return file.read(16_000_001)
