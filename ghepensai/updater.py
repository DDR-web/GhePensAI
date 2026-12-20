"""
GhePensAI Studio — GitHub Auto-Update Checker & Safe Self-Updater (v0.6.3-beta)
===============================================================================
Controlla in modo non bloccante (e 100% offline-safe) la presenza di nuove release
su GitHub e, solo su conferma esplicita dell'utente, aggiorna il repository locale
tramite `git pull --ff-only`, installa eventuali nuove dipendenze leggere senza MAI
toccare PyTorch/ROCm/CUDA e riavvia pulitamente il server Studio.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from ghepensai import config
from ghepensai.hardware import HardwareBackendManager

logger = logging.getLogger(__name__)

GITHUB_REPO = os.getenv("GHEPENSAI_GITHUB_REPO", "DDR-web/GhePensAI").strip() or "DDR-web/GhePensAI"

# Librerie core GPU/DL protette: l'auto-updater NON deve MAI sovrascrivere o reinstallare
# PyTorch ROCm/CUDA o librerie driver NVIDIA/AMD dell'ambiente locale.
PROTECTED_PACKAGE_PREFIXES: tuple[str, ...] = (
    "torch",
    "torchaudio",
    "torchvision",
    "triton",
    "nvidia-",
    "rocm",
    "cuda",
)

_CACHE_TTL_SEC = 300.0
_CHECK_CACHE: dict[tuple[str, str], tuple[float, dict]] = {}
_CACHE_LOCK = threading.Lock()

_VERSION_RE = re.compile(
    r"^\s*[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:[-._]?(a|alpha|b|beta|rc)(\d*))?",
    re.IGNORECASE,
)
_STAGE_RANK = {
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "rc": 2,
}


def parse_version(version_str: str) -> tuple[int, int, int, int, int]:
    """
    Converte un tag versione (es. 'v0.6.2-beta', '0.6.3b0', 'v1.0.0-rc1', 'v1.0.0')
    in una tupla ordinabile `(major, minor, patch, stage_rank, stage_num)`.
    Ordine stage: alpha (0) < beta (1) < rc (2) < stable (3).
    """
    if not version_str:
        return (0, 0, 0, 0, 0)
    m = _VERSION_RE.match(str(version_str).strip())
    if not m:
        return (0, 0, 0, 0, 0)
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3) or 0)
    stage_raw = (m.group(4) or "").lower()
    if stage_raw:
        stage_rank = _STAGE_RANK.get(stage_raw, 1)
        stage_num = int(m.group(5) or 0)
    else:
        stage_rank = 3
        stage_num = 0
    return (major, minor, patch, stage_rank, stage_num)


def is_newer_version(latest: str, current: str) -> bool:
    """Restituisce True solo se `latest` è strettamente più recente di `current`."""
    return parse_version(latest) > parse_version(current)


def clear_update_cache() -> None:
    """Svuota la cache in-memory del controllo aggiornamenti."""
    with _CACHE_LOCK:
        _CHECK_CACHE.clear()


def _inspect_git_repo(repo_root: Path) -> tuple[bool, Optional[str]]:
    """
    Verifica se la cartella è un clone Git pulito aggiornabile in sicurezza
    con `git pull --ff-only`.
    """
    if not (repo_root / ".git").exists():
        return False, "Installazione non-Git: scarica la nuova versione dalla pagina GitHub."
    if shutil.which("git") is None:
        return False, "Comando `git` non trovato nel PATH: scarica l'aggiornamento da GitHub."
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return False, "Impossibile verificare lo stato del repository Git locale."
        if res.stdout.strip():
            return (
                False,
                "Cartella locale con modifiche non committate: esegui `git pull` manualmente per evitare conflitti.",
            )
    except Exception as exc:
        return False, f"Controllo Git non riuscito: {exc}"
    return True, None


def _get_releases_api_url(repo: str) -> str:
    return f"https://api.github.com/repos/{repo}/releases?per_page=10"


def check_for_updates(
    current_version: str = config.VERSION,
    repo_root: Path = config.PROJECT_ROOT,
    *,
    force: bool = False,
    timeout: float = 4.0,
    repo: Optional[str] = None,
) -> dict:
    """
    Interroga le release GitHub (incluse pre-release beta) senza mai sollevare eccezioni
    in caso di assenza di rete. Cache automatica di 5 minuti se `force=False`.
    """
    target_repo = (repo or os.getenv("GHEPENSAI_GITHUB_REPO") or GITHUB_REPO).strip()
    releases_page = f"https://github.com/{target_repo}/releases"

    disabled = os.getenv("GHEPENSAI_NO_UPDATE_CHECK", "0").strip().lower() in ("1", "true", "yes")
    if disabled:
        return {
            "enabled": False,
            "offline": False,
            "current_version": current_version,
            "latest_version": current_version,
            "update_available": False,
            "release_name": "",
            "release_notes": "",
            "release_url": releases_page,
            "published_at": "",
            "is_prerelease": False,
            "can_auto_update": False,
            "cannot_update_reason": "Controllo aggiornamenti disabilitato (GHEPENSAI_NO_UPDATE_CHECK=1).",
        }

    cache_key = (target_repo, current_version)
    if not force:
        with _CACHE_LOCK:
            cached = _CHECK_CACHE.get(cache_key)
            if cached and (time.monotonic() - cached[0]) < _CACHE_TTL_SEC:
                return dict(cached[1])

    try:
        req = urllib.request.Request(
            _get_releases_api_url(target_repo),
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"GhePensAI-Studio/{current_version}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        releases = json.loads(raw)
        if not isinstance(releases, list):
            releases = []
    except Exception as exc:
        logger.debug("Controllo aggiornamenti GitHub saltato (offline o timeout): %s", exc)
        return {
            "enabled": True,
            "offline": True,
            "current_version": current_version,
            "latest_version": current_version,
            "update_available": False,
            "release_name": "",
            "release_notes": "",
            "release_url": releases_page,
            "published_at": "",
            "is_prerelease": False,
            "can_auto_update": False,
            "cannot_update_reason": "Nessuna connessione a GitHub (modalità offline).",
        }

    published = [r for r in releases if isinstance(r, dict) and not r.get("draft", False) and r.get("tag_name")]
    if not published:
        payload = {
            "enabled": True,
            "offline": False,
            "current_version": current_version,
            "latest_version": current_version,
            "update_available": False,
            "release_name": "",
            "release_notes": "",
            "release_url": releases_page,
            "published_at": "",
            "is_prerelease": False,
            "can_auto_update": False,
            "cannot_update_reason": None,
        }
    else:
        latest_rel = max(published, key=lambda r: parse_version(str(r.get("tag_name", ""))))
        latest_tag = str(latest_rel.get("tag_name", "")).strip()
        can_auto, reason = _inspect_git_repo(Path(repo_root))
        payload = {
            "enabled": True,
            "offline": False,
            "current_version": current_version,
            "latest_version": latest_tag,
            "update_available": is_newer_version(latest_tag, current_version),
            "release_name": str(latest_rel.get("name") or latest_tag),
            "release_notes": str(latest_rel.get("body") or "").strip(),
            "release_url": str(latest_rel.get("html_url") or releases_page),
            "published_at": str(latest_rel.get("published_at") or ""),
            "is_prerelease": bool(latest_rel.get("prerelease", False)),
            "can_auto_update": can_auto,
            "cannot_update_reason": reason,
        }

    with _CACHE_LOCK:
        _CHECK_CACHE[cache_key] = (time.monotonic(), dict(payload))
    return payload


def _read_pyproject_deps(repo_root: Path) -> list[str]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return []
    try:
        with pyproject.open("rb") as f:
            data = tomllib.load(f)
        deps = data.get("project", {}).get("dependencies", [])
        return [str(d).strip() for d in deps if isinstance(d, str) and d.strip()]
    except Exception:
        return []


def _extract_pkg_name(spec: str) -> str:
    """Estrae il nome base normalizzato da una specifica PEP-508."""
    head = spec.split(";", 1)[0].strip()
    m = re.match(r"^([A-Za-z0-9_.\-]+)", head)
    if not m:
        return ""
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def _marker_matches_platform(spec: str) -> bool:
    """Filtro minimale per marker `sys_platform` così non installa pacchetti Windows su Linux."""
    if ";" not in spec:
        return True
    marker = spec.split(";", 1)[1].strip().lower()
    if "sys_platform" in marker:
        if "win32" in marker and "==" in marker and sys.platform != "win32":
            return False
        if "darwin" in marker and "==" in marker and sys.platform != "darwin":
            return False
        if "linux" in marker and "==" in marker and not sys.platform.startswith("linux"):
            return False
    return True


def _extract_safe_new_deps(old_deps: list[str], new_deps: list[str]) -> list[str]:
    """
    Restituisce solo le nuove dipendenze non-PyTorch/non-GPU aggiunte in `pyproject.toml`.
    """
    old_set = {d.strip() for d in old_deps}
    safe: list[str] = []
    for spec in new_deps:
        clean = spec.strip()
        if not clean or clean in old_set:
            continue
        if not _marker_matches_platform(clean):
            continue
        pkg = _extract_pkg_name(clean)
        if not pkg:
            continue
        if any(pkg == pref or pkg.startswith(pref) for pref in PROTECTED_PACKAGE_PREFIXES):
            logger.info("Auto-updater: dipendenza GPU/PyTorch protetta saltata: %s", clean)
            continue
        safe.append(clean)
    return safe


def _read_config_version(repo_root: Path) -> str:
    cfg_path = repo_root / "ghepensai" / "config.py"
    if cfg_path.is_file():
        try:
            text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'^VERSION\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
            if m:
                return m.group(1).strip()
        except Exception:
            pass
    return config.VERSION


def apply_update(repo_root: Path = config.PROJECT_ROOT) -> dict:
    """
    Esegue l'aggiornamento sicuro del repository locale da GitHub:
      1. Verifica che la working tree sia pulita.
      2. Esegue `git fetch origin --tags` e `git pull --ff-only origin main`.
      3. Installa eventuali nuove dipendenze leggere (mai torch/ROCm/CUDA).
      4. Restituisce i metadati per il riavvio automatico.
    """
    root = Path(repo_root)
    can_auto, reason = _inspect_git_repo(root)
    if not can_auto:
        raise RuntimeError(reason or "Aggiornamento automatico non disponibile.")

    def _git(*args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    old_rev_res = _git("rev-parse", "--short", "HEAD", timeout=5)
    old_commit = old_rev_res.stdout.strip() if old_rev_res.returncode == 0 else ""
    old_deps = _read_pyproject_deps(root)

    fetch_res = _git("fetch", "origin", "--tags", timeout=30)
    if fetch_res.returncode != 0:
        raise RuntimeError(f"Impossibile contattare GitHub (git fetch): {fetch_res.stderr.strip()}")

    pull_res = _git("pull", "--ff-only", "origin", "main", timeout=60)
    if pull_res.returncode != 0:
        raise RuntimeError(
            f"Aggiornamento fast-forward non riuscito (git pull): {pull_res.stderr.strip()}"
        )

    new_rev_res = _git("rev-parse", "--short", "HEAD", timeout=5)
    new_commit = new_rev_res.stdout.strip() if new_rev_res.returncode == 0 else old_commit
    new_deps = _read_pyproject_deps(root)
    safe_new_deps = _extract_safe_new_deps(old_deps, new_deps)

    installed_deps: list[str] = []
    if safe_new_deps:
        logger.info("Auto-updater: installazione nuove dipendenze sicure: %s", safe_new_deps)
        pip_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade-strategy",
                "only-if-needed",
                *safe_new_deps,
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if pip_res.returncode != 0:
            raise RuntimeError(
                f"Codice aggiornato, ma installazione dipendenze fallita: {pip_res.stderr.strip()[-400:]}"
            )
        installed_deps = safe_new_deps

    new_version = _read_config_version(root)
    clear_update_cache()
    return {
        "ok": True,
        "updated": new_commit != old_commit,
        "old_commit": old_commit,
        "new_commit": new_commit,
        "new_version": new_version,
        "installed_deps": installed_deps,
        "restarting": True,
    }


def schedule_self_restart(
    delay_sec: float = 0.65,
    on_before_exec: Optional[Callable[[], None]] = None,
) -> None:
    """
    Riavvia in modo pulito il processo corrente di GhePensAI Studio sulla stessa
    porta (con `--no-open` così il browser già aperto si ricarica senza duplicare finestre).
    """
    host = os.getenv("GHEPENSAI_ACTUAL_HOST", config.STUDIO_HOST)
    port = os.getenv("GHEPENSAI_ACTUAL_PORT", str(config.STUDIO_PORT))
    auto_sd = os.getenv("GHEPENSAI_AUTO_SHUTDOWN", "1") == "1"

    restart_argv = [
        sys.executable,
        "-m",
        "ghepensai",
        "studio",
        "--no-open",
        "--host",
        str(host),
        "--port",
        str(port),
        "--auto-shutdown" if auto_sd else "--no-auto-shutdown",
    ]

    def _do_restart() -> None:
        time.sleep(max(0.15, delay_sec))
        logger.info("Riavvio automatico GhePensAI Studio dopo aggiornamento: %s", " ".join(restart_argv))
        if on_before_exec is not None:
            try:
                on_before_exec()
            except Exception:
                pass
        HardwareBackendManager.clear_memory()
        if os.name == "nt":
            helper_code = (
                "import subprocess, sys, time; "
                "time.sleep(1.2); "
                "subprocess.Popen(sys.argv[1:])"
            )
            subprocess.Popen(
                [sys.executable, "-c", helper_code, *restart_argv],
                cwd=str(config.PROJECT_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os._exit(0)
        else:
            os.chdir(str(config.PROJECT_ROOT))
            os.execv(sys.executable, restart_argv)

    threading.Thread(target=_do_restart, name="ghepensai_self_restart", daemon=True).start()
