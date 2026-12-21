"""Scarica una nuova copia di Studio per il sistema corrente. Richiede solo Git e Python."""

import argparse
import platform
import subprocess
from pathlib import Path

REPOSITORY = "https://github.com/DDR-web/GhePensAI.git"


def paths(system, machine):
    if system not in {"Linux", "Windows", "Darwin"}:
        raise ValueError(f"Sistema non supportato: {system}")
    files = [
        "/.gitignore",
        "/LICENSE",
        "/README.md",
        "/THIRD_PARTY_NOTICES.md",
        "/pyproject.toml",
        "/frontend/dist/",
        "/ghepensai/",
    ]
    if system == "Windows":
        files.extend(["/INSTALLA.bat", "/AVVIA.bat", "/run_studio.ps1"])
    else:
        files.extend(["/INSTALLA.sh", "/AVVIA.sh", "/run_studio.sh", "!/ghepensai/windows_*.py"])
    if system != "Linux":
        files.append("!/ghepensai/linux_*.py")
    if system == "Darwin":
        files.append("!/ghepensai/whisper_rocm.py")
    if system != "Darwin" or machine.lower() != "arm64":
        files.append("!/ghepensai/transcriber/mlx_adapter.py")
    return files


def download(folder, system, machine, repository=REPOSITORY):
    patterns = paths(system, machine)
    if folder.exists():
        raise FileExistsError(f"{folder} esiste già. Scegli una nuova cartella.")
    # Set the sparse patterns before checkout so Git never requests excluded blobs.
    subprocess.run(
        [
            "git",
            "clone",
            "--depth=1",
            "--no-tags",
            "--branch=main",
            "--single-branch",
            "--filter=blob:none",
            "--no-checkout",
            "--",
            repository,
            str(folder),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "sparse-checkout", "set", "--no-cone", "--stdin"],
        input="\n".join(patterns) + "\n",
        text=True,
        cwd=folder,
        check=True,
    )
    subprocess.run(["git", "checkout", "main"], cwd=folder, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cartella", type=Path, nargs="?", default=Path("GhePensAI"))
    args = parser.parse_args()
    system = platform.system()
    try:
        download(args.cartella, system, platform.machine())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Download non riuscito. {exc}\n")
    installer = "INSTALLA.bat" if system == "Windows" else "./INSTALLA.sh"
    print(f"Apri la cartella {args.cartella} ed esegui {installer}.")
