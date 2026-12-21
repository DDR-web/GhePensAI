"""
GhePensAI Studio v3.0 — CLI Entry Point
=======================================
Comandi:
  ghepensai studio               Avvia GhePensAI Studio (FastAPI + Finestra App locale)
  ghepensai process AUDIO_FILE   Elabora un file audio in 100% locale -> .md, .pdf, .cho
  ghepensai check                Verifica dipendenze v3.0, GPU/Tier e cache Modelli AI
  ghepensai version              Mostra la versione
"""

from __future__ import annotations

import sys as _sys

if _sys.platform == "win32":
    try:
        if hasattr(_sys.stdout, "reconfigure"):
            _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(_sys.stderr, "reconfigure"):
            _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

import importlib
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from time import perf_counter
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from typing_extensions import Annotated

# La scelta del runtime precede il rilevamento hardware in config.
if (
    _sys.platform in ("linux", "win32")
    and _sys.argv[1:2] in (["studio"], ["process"], ["check"])
    and "--help" not in _sys.argv
):
    from dotenv import load_dotenv

    from ghepensai.whisper_rocm import enable_whisper_rocm

    load_dotenv()
    enable_whisper_rocm()

from ghepensai import config
from ghepensai.hardware import (
    AcceleratorType,
    HardwareBackendManager,
    _detect_unaccelerated_windows_gpu,
)

console = Console(highlight=True, legacy_windows=False)

app = typer.Typer(
    name="ghepensai",
    help=(
        "GhePensAI Studio 3.0 - Suite musicale AI 100% locale.\n\n"
        "Genera canzonieri multilingua (.md, .pdf, .cho) con accordi neurali BTC 170+\n"
        "allineati alla sillaba, oppure avvia l'interfaccia Studio locale."
    ),
    add_completion=False,
    rich_markup_mode=None,
    no_args_is_help=True,
)

_VERSION = config.VERSION.lstrip("v")

_BANNER = r"""
  ____ _   _ _____ ____  _____ _   _ ____    _    ___
 / ___| | | | ____|  _ \| ____| \ | / ___|  / \  |_ _|
| |  _| |_| |  _| | |_) |  _| |  \| \___ \ / _ \  | |
| |_| |  _  | |___|  __/| |___| |\  |___) / ___ \ | |
 \____|_| |_|_____|_|   |_____|_| \_|____/_/   \_\___|
"""
_LINE = "\u2500" * 56


def _print_banner() -> None:
    hw = config.HW_PROFILE
    tier_lbl = (hw.tier.value if hw.tier else "portable").upper()
    console.print()
    console.print(f"[bold yellow]{_BANNER}[/bold yellow]")
    console.print(f"  [dim yellow]{_LINE}[/dim yellow]  [dim white]v{_VERSION}[/dim white]")
    console.print("  [bold white]GhePensAI Studio — Canzonieri AI 100% Locali[/bold white]")
    console.print(
        "  [dim]Mel-Band RoFormer 2-Stem  \u00b7  Beat This!  \u00b7  Neural BTC 170+  \u00b7  Whisper large-v3-turbo[/dim]"
    )
    console.print(f"  [bold cyan]\u26a1 {hw.short_badge}  [Tier: {tier_lbl}][/bold cyan]")
    if hw.accelerator == AcceleratorType.CPU:
        unaccel = _detect_unaccelerated_windows_gpu()
        if unaccel:
            console.print(
                f"  [bold yellow]Attenzione:[/bold yellow] GPU dedicata rilevata ({unaccel}), "
                "ma PyTorch attivo è solo CPU. Esegui [bold]INSTALLA.bat[/bold] e avvia con [bold]AVVIA.bat[/bold]."
            )
    console.print()


def _fmt_sec(sec: float) -> str:
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = int(sec // 60), int(sec % 60)
    return f"{m}m {s:02d}s"


def _rtf_label(rtf: float) -> str:
    if rtf < 0.5:
        return f"[bold green]{rtf:.2f}x[/bold green]  (molto piu' veloce del real-time)"
    if rtf < 1.0:
        return f"[green]{rtf:.2f}x[/green]  (piu' veloce del real-time)"
    if rtf < 2.0:
        return f"[yellow]{rtf:.2f}x[/yellow]  (piu' lento del real-time)"
    return f"[red]{rtf:.2f}x[/red]  (lento — prova --tier portable)"


def _unique_chords(labels: list[str], max_show: int = 10) -> str:
    seen: list[str] = []
    for c in labels:
        if c and c != "N" and not c.startswith("[") and c not in seen:
            seen.append(c)
    tail = "..." if len(seen) > max_show else ""
    return ", ".join(seen[:max_show]) + tail


def _section_summary(sections) -> str:
    parts = []
    for s in sections:
        suffix = f" x{s.repeat_count}" if s.repeat_count > 1 else ""
        parts.append(f"{s.label}{suffix}")
    return " - ".join(parts) or "(nessuna sezione)"


def _strip_markup(text: str) -> str:
    return re.sub(r"\[/?[a-zA-Z_ #0-9]*\]", "", text)


def _find_free_port(host: str, preferred_port: int) -> int:
    for p in range(preferred_port, preferred_port + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred_port


def _open_studio_window(url: str) -> None:
    """Apre una finestra App dedicata senza barre browser se disponibile, altrimenti browser."""
    python = os.getenv("GHEPENSAI_WINDOW_PYTHON")
    engine = os.getenv("GHEPENSAI_WINDOW_ENGINE")
    if python and engine:
        folder = config.PROJECT_ROOT / "desktop"
        env = os.environ.copy()
        if _sys.platform == "linux":
            env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        window = subprocess.Popen(
            [python, "-I", str(folder / "window.py"), engine, url],
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if _sys.platform == "win32" else 0,
        )
        try:
            if window.wait(timeout=2) == 0:
                return
        except subprocess.TimeoutExpired:
            return
        logging.warning("Finestra desktop non disponibile. Apro Studio nel browser.")
    browser_bins = (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "microsoft-edge",
        "msedge",
    )
    for exe in browser_bins:
        resolved = shutil.which(exe)
        if resolved:
            try:
                subprocess.Popen(
                    [resolved, f"--app={url}", "--window-size=1440,920"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    webbrowser.open(url)


# ===========================================================================
# Comando: studio (e alias gui)
# ===========================================================================


@app.command(name="studio")
def studio(
    host: Annotated[str, typer.Option("--host", help="Indirizzo locale di bind.")] = config.STUDIO_HOST,
    port: Annotated[int, typer.Option("--port", "-p", help="Porta HTTP locale.")] = config.STUDIO_PORT,
    no_open: Annotated[bool, typer.Option("--no-open", help="Avvia il server senza aprire la finestra.")] = False,
    auto_shutdown: Annotated[
        bool,
        typer.Option(
            "--auto-shutdown/--no-auto-shutdown",
            help="Chiude automaticamente il server e libera RAM/VRAM alla chiusura del browser.",
        ),
    ] = True,
) -> None:
    """Avvia GhePensAI Studio 3.0 (Backend FastAPI locale + App React)."""
    _print_banner()

    # Se un'istanza GhePensAI Studio è già attiva sulla porta preferita, riaprila senza duplicare GB in RAM
    # La versione 0.8.01 passa --no-open anche dopo un avvio grafico.
    restarting = os.environ.pop("GHEPENSAI_RESTART", "") == "1"
    if (
        not restarting
        and no_open
        and os.getenv("GHEPENSAI_ACTUAL_PORT") == str(port)
        and os.getenv("GHEPENSAI_AUTO_SHUTDOWN") == "1"
    ):
        restarting, no_open = True, False
    os.environ["GHEPENSAI_NO_OPEN"] = "1" if no_open else "0"
    if not no_open and not restarting:
        existing_url = f"http://{host}:{port}"
        try:
            with urllib.request.urlopen(f"{existing_url}/api/system/info", timeout=0.6) as resp:
                if resp.status == 200:
                    console.print(f"  [bold green]Istanza già attiva:[/bold green] {existing_url}")
                    _open_studio_window(f"{existing_url}/?v={config.VERSION}")
                    return
        except Exception:
            pass

    os.environ["GHEPENSAI_AUTO_SHUTDOWN"] = "1" if (auto_shutdown and not no_open) else "0"
    actual_port = port if restarting else _find_free_port(host, port)
    os.environ["GHEPENSAI_ACTUAL_HOST"] = str(host)
    os.environ["GHEPENSAI_ACTUAL_PORT"] = str(actual_port)
    url = f"http://{host}:{actual_port}"

    dist_index = config.PROJECT_ROOT / "frontend" / "dist" / "index.html"
    if not dist_index.exists():
        console.print(
            "[yellow]Attenzione:[/yellow] frontend/dist non trovato. "
            "Compila la UI con `cd frontend && npm run build` oppure usa Vite in dev."
        )

    console.print(f"  [bold green]Studio URL:[/bold green]  [bold white]{url}[/bold white]")
    console.print("  [dim]Premi Ctrl+C per arrestare il server locale.[/dim]\n")

    import uvicorn

    from ghepensai.server.app import app as studio_app

    if not no_open:
        def _wait_and_launch() -> None:
            health_url = f"{url}/api/system/info"
            for _ in range(120):
                try:
                    with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                        if resp.status == 200:
                            if not restarting or not studio_app.state.window_loaded.wait(6):
                                _open_studio_window(f"{url}/?v={config.VERSION}")
                            return
                except OSError:
                    pass
                time.sleep(0.25)

        threading.Thread(target=_wait_and_launch, daemon=True).start()

    uvicorn.run(
        studio_app,
        host=host,
        port=actual_port,
        log_level="warning",
        timeout_graceful_shutdown=2,
    )


@app.command(name="gui")
def gui(
    host: str = config.STUDIO_HOST,
    port: int = config.STUDIO_PORT,
    no_open: bool = False,
) -> None:
    """Alias per `ghepensai studio`."""
    studio(host=host, port=port, no_open=no_open)


# ===========================================================================
# Comando: process (Pipeline v3.0 100% Locale)
# ===========================================================================


@app.command(name="process")
def process(
    audio_file: Annotated[
        Path,
        typer.Argument(help="File audio da elaborare (MP3, WAV, FLAC, M4A, OGG...)"),
    ],
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Percorso output Markdown. Default: {stem}.md"),
    ] = None,
    lang: Annotated[
        Optional[str],
        typer.Option("--lang", "--language", "-l", help="Codice lingua ISO 639-1 (default: auto-detection reale)."),
    ] = None,
    title: Annotated[
        Optional[str],
        typer.Option("--title", "-t", help="Titolo del brano. Default: nome del file."),
    ] = None,
    tier: Annotated[
        str,
        typer.Option("--tier", help="Profilo hardware: 'auto', 'studio' (GPU) o 'portable' (leggero)."),
    ] = "auto",
    chord_mode: Annotated[
        str,
        typer.Option("--chord-mode", help="Complessita' accordi: 'full' o 'simplified'."),
    ] = config.CHORD_VOCAB_MODE,
    notation: Annotated[
        str,
        typer.Option("--notation", help="Notazione accordi in output: 'en' (Am, F) o 'it' (Lam, Fa)."),
    ] = "en",
    transpose: Annotated[
        int,
        typer.Option("--transpose", help="Trasposizione in semitoni [-12..+12]."),
    ] = 0,
    snap_ms: Annotated[
        int,
        typer.Option("--snap-ms", help="Tolleranza snap accordi ai beat in ms (default: 140)."),
    ] = config.SNAP_TOLERANCE_MS,
    lrclib: Annotated[
        bool,
        typer.Option("--lrclib/--no-lrclib", help="Opt-in: cerca testo cover online su LRCLIB (default: OFF, 100% locale)."),
    ] = False,
    lyrics_file: Annotated[
        Optional[Path],
        typer.Option("--lyrics-file", help="File testo locale (.txt/.lrc) da allineare offline."),
    ] = None,
    bpm_prior: Annotated[
        float,
        typer.Option("--bpm-prior", help="BPM prior per il fallback librosa (default: 120.0)."),
    ] = 120.0,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Log di debug verboso."),
    ] = False,
) -> None:
    """
    Elabora un file audio in 100% locale e genera Markdown (.md), PDF A4 (.pdf) e ChordPro (.cho).
    """
    from rich.logging import RichHandler

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
    )

    _print_banner()

    audio_file = audio_file.resolve()
    if not audio_file.exists():
        console.print(Panel(f"[red]File non trovato:[/red]\n{audio_file}", border_style="red"))
        raise typer.Exit(1)

    custom_lyrics_text: Optional[str] = None
    if lyrics_file is not None:
        lyrics_file = lyrics_file.resolve()
        if not lyrics_file.exists():
            console.print(Panel(f"[red]File testo non trovato:[/red]\n{lyrics_file}", border_style="red"))
            raise typer.Exit(1)
        custom_lyrics_text = lyrics_file.read_text(encoding="utf-8", errors="replace")

    resolved_tier = HardwareBackendManager.resolve_tier(tier)
    stem = audio_file.stem
    song_title = title or stem.replace("_", " ").replace("-", " ").title()

    if output:
        output_path = output.resolve()
    else:
        output_path = (Path.cwd() / f"{stem}.md").resolve()
    pdf_path = output_path.with_suffix(".pdf")
    cho_path = output_path.with_suffix(".cho")

    timings: dict[str, float] = {}
    audio_dur = 1.0

    try:
        with Progress(
            SpinnerColumn(spinner_name="dots", finished_text="[green]OK[/green]"),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            # 1. Separazione 2-stem
            t1 = progress.add_task("[yellow]1/5[/yellow] Separazione 2-stem AI...", total=None)
            from ghepensai.separator.audio_io import load_audio
            from ghepensai.separator.roformer_adapter import SmartAudioSeparator

            t0 = perf_counter()
            audio_info = load_audio(str(audio_file))
            audio_dur = audio_info.duration_seconds
            separated = SmartAudioSeparator().separate_for_songbook(audio_info, tier=resolved_tier)
            HardwareBackendManager.clear_memory()
            timings["Separazione 2-stem"] = perf_counter() - t0
            progress.update(t1, total=1, completed=1, description=f"[green]1/5[/green] Separazione 2-stem ({_fmt_sec(timings['Separazione 2-stem'])})")

            # 2. Beat This!
            t2 = progress.add_task("[yellow]2/5[/yellow] Beat & Downbeat (Beat This!)...", total=None)
            from ghepensai.chord_detector.bpm import BPMAnalyzer

            t0 = perf_counter()
            bpm_result = BPMAnalyzer(start_bpm=bpm_prior).analyze(separated)
            HardwareBackendManager.clear_memory()
            timings["Beat This!"] = perf_counter() - t0
            progress.update(t2, total=1, completed=1, description=f"[green]2/5[/green] BPM: {bpm_result.bpm:.0f} ({len(bpm_result.downbeat_times)} battute)")

            # 3. Neural BTC Chords
            t3 = progress.add_task("[yellow]3/5[/yellow] Riconoscimento Neurale Accordi BTC 170+...", total=None)
            from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer

            t0 = perf_counter()
            frame_embs = None
            frame_times = None
            btc = NeuralBTCChordRecognizer()
            try:
                btc_res = btc.recognize_audio(
                    separated.accompaniment_path,
                    bpm=bpm_result.bpm,
                    beat_times=bpm_result.beat_times,
                    downbeat_times=bpm_result.downbeat_times,
                    vocab_mode=chord_mode,
                    snap_tolerance_ms=snap_ms,
                )
                chord_timeline = btc_res.timeline
                frame_embs = btc_res.frame_embeddings
                frame_times = btc_res.frame_times
            except Exception:
                from ghepensai.chord_detector.chord_recognizer import recognize_chords
                from ghepensai.chord_detector.chroma import ChromaExtractor

                chroma_res = ChromaExtractor().extract(separated)
                chord_timeline = recognize_chords(
                    chroma_res,
                    bpm=bpm_result.bpm,
                    beat_times=bpm_result.beat_times,
                    downbeat_times=bpm_result.downbeat_times,
                    vocab_mode=chord_mode,
                )
            finally:
                btc.clear_model()
                HardwareBackendManager.clear_memory()
            timings["Accordi BTC"] = perf_counter() - t0
            progress.update(t3, total=1, completed=1, description=f"[green]3/5[/green] Accordi BTC: {len(chord_timeline.events)} cambi, tonalita' {chord_timeline.estimated_key or '?'}")

            # 4. Trascrizione locale
            t4 = progress.add_task("[yellow]4/5[/yellow] Trascrizione del cantato...", total=None)
            from ghepensai.transcriber.qwen_asr_adapter import transcribe_hybrid

            t0 = perf_counter()
            transcript = transcribe_hybrid(
                vocals_path=separated.vocals_path,
                source_audio_path=audio_file,
                duration_seconds=audio_dur,
                language=lang,
                enable_lrclib=lrclib,
                custom_lyrics=custom_lyrics_text,
                tier=resolved_tier,
            )
            HardwareBackendManager.clear_memory()
            timings["Trascrizione ASR"] = perf_counter() - t0
            progress.update(t4, total=1, completed=1, description=f"[green]4/5[/green] {len(transcript.words)} parole ({transcript.language.upper()}, {transcript.lyrics_source.upper()})")

            # 5. Alignment + Structure + Render (.md, .pdf, .cho)
            t5 = progress.add_task("[yellow]5/5[/yellow] Allineamento sillabe, struttura & export...", total=None)
            from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner
            from ghepensai.aggregator.chordpro_renderer import ChordProRenderer
            from ghepensai.aggregator.pdf_renderer import PDFRenderer
            from ghepensai.aggregator.renderer import MarkdownRenderer
            from ghepensai.aggregator.structure import StructureConfig, StructureDetector
            from ghepensai.chord_detector.theory import transform_song_sheet

            t0 = perf_counter()
            aligned_lines = ChordTextAligner(AlignerConfig(snap_tolerance_ms=snap_ms)).align(
                chord_timeline, transcript, beat_times=list(bpm_result.beat_times)
            )
            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=chord_timeline,
                bpm=bpm_result.bpm,
                title=song_title,
                duration_seconds=audio_dur,
                source_audio=str(audio_file),
                language=lang or transcript.language or "en",
                frame_embeddings=frame_embs,
                frame_times=frame_times,
            )
            out_sheet = transform_song_sheet(
                song_sheet,
                semitones=transpose,
                notation=notation if notation in ("en", "it") else "en",
                vocab_mode=chord_mode if chord_mode in ("full", "simplified") else "full",
            )
            MarkdownRenderer().save(out_sheet, output_path)
            PDFRenderer().render(out_sheet, pdf_path)
            ChordProRenderer().save(out_sheet, cho_path)
            timings["Struttura & Export"] = perf_counter() - t0
            progress.update(t5, total=1, completed=1, description=f"[bold green]5/5[/bold green] Completato: {_strip_markup(_section_summary(out_sheet.sections))}")

    except KeyboardInterrupt:
        console.print("\n[yellow]Elaborazione interrotta dall'utente.[/yellow]")
        raise typer.Exit(0)
    except Exception as exc:
        console.print(Panel(f"[bold red]{type(exc).__name__}[/bold red]\n{exc}", border_style="red"))
        if verbose:
            console.print_exception(show_locals=False)
        raise typer.Exit(1)

    total_time = sum(timings.values())
    rtf = total_time / max(audio_dur, 1.0)
    console.print()
    console.print(Rule(title="[bold green]  COMPLETATO  [/bold green]", style="dim green"))
    console.print(
        f"  [green]Canzonieri salvati ({_fmt_sec(total_time)}, RTF {_rtf_label(rtf)}):[/green]\n"
        f"  - MD:       [bold white]{output_path}[/bold white]\n"
        f"  - PDF:      [bold white]{pdf_path}[/bold white]\n"
        f"  - ChordPro: [bold white]{cho_path}[/bold white]"
    )
    console.print()


# ===========================================================================
# Comando: check
# ===========================================================================


@app.command(name="check")
def check() -> None:
    """Verifica dipendenze v3.0, profilo hardware Auto-Tier e cache modelli AI."""
    _print_banner()
    console.print(Rule(title=f"[bold yellow]  DIPENDENZE STUDIO {config.VERSION}  [/bold yellow]", style="dim yellow"))
    console.print()

    console.print(f"  Whisper: {config.WHISPER_DEVICE} · {config.WHISPER_COMPUTE_TYPE}")
    deps: list[tuple[str, str, str]] = [
        ("torch",           "torch (PyTorch)",   "Core ML"),
        ("audio_separator", "audio-separator",   "Separazione RoFormer / MDX"),
        ("ml_collections",  "ml-collections",    "RoFormer Configs"),
        ("demucs",          "demucs",            "Separazione Fallback"),
        ("pedalboard",      "pedalboard",        "Mixer DSP (C++)"),
        ("pyloudnorm",      "pyloudnorm",        "Normalizzazione -14 LUFS"),
        ("beat_this",       "beat-this",         "Beat & Downbeat"),
        ("transformers",    "transformers",      "BTC & Qwen3"),
        ("huggingface_hub", "huggingface-hub",   "Model Manager"),
        ("qwen_asr",        "qwen-asr",          "Qwen3-ASR + ForcedAligner"),
        ("faster_whisper",  "faster-whisper",    "Whisper"),
        ("librosa",         "librosa",           "MIR / CQT"),
        ("fastapi",         "fastapi",           "Studio Backend API"),
        ("uvicorn",         "uvicorn",           "Studio ASGI Server"),
        ("fpdf",            "fpdf2",             "Export PDF"),
        ("pypdf",           "pypdf",             "Setlist Compiler"),
    ]

    dep_tbl = Table(box=box.SQUARE, header_style="bold yellow", border_style="dim yellow", padding=(0, 2))
    dep_tbl.add_column("PACKAGE", style="white", no_wrap=True)
    dep_tbl.add_column("RUOLO", style="dim")
    dep_tbl.add_column("STATUS", style="bold")
    dep_tbl.add_column("VERSIONE", style="yellow")

    all_ok = True
    for mod_name, display, role in deps:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "?")
            status = "[green]OK[/green]"
        except ImportError:
            ver = "-"
            status = "[red]MANCANTE[/red]"
            all_ok = False
        dep_tbl.add_row(display, role, status, str(ver))

    hw = config.HW_PROFILE
    dep_tbl.add_row(
        "Hardware Auto-Tier",
        f"Tier: {(hw.tier.value if hw.tier else 'portable').upper()}",
        f"[bold green]{hw.accelerator.value.upper()}[/bold green]" if hw.is_gpu else "[yellow]CPU[/yellow]",
        hw.device_name,
    )
    console.print(dep_tbl)
    console.print()

    # Tabella Model Manager
    from ghepensai.model_manager import ModelManager

    console.print(Rule(title="[bold yellow]  MODELLI AI LOCALI  [/bold yellow]", style="dim yellow"))
    console.print()
    mm = ModelManager()
    mod_tbl = Table(box=box.SQUARE, header_style="bold yellow", border_style="dim yellow", padding=(0, 2))
    mod_tbl.add_column("MODELLO", style="white")
    mod_tbl.add_column("TIER", style="cyan")
    mod_tbl.add_column("STATO", style="bold")
    mod_tbl.add_column("DIMENSIONE", style="dim")

    for m in mm.list_models():
        st = f"[green]PRONTO ({m['disk_mb']:.0f} MB)[/green]" if m["downloaded"] else "[yellow]On-Demand[/yellow]"
        mod_tbl.add_row(m["display_name"], m["tier"].upper(), st, f"~{m['size_mb_approx']} MB")
    console.print(mod_tbl)
    console.print()

    dist_ok = (config.PROJECT_ROOT / "frontend" / "dist" / "index.html").exists()
    console.print(
        f"  Frontend Studio Build: {'[bold green]PRONTO[/bold green]' if dist_ok else '[yellow]Non compilato (esegui npm run build in frontend/)[/yellow]'}"
    )
    if all_ok:
        console.print(f"\n[bold green]Tutte le dipendenze Studio {config.VERSION} sono presenti.[/bold green]\n")


@app.command(name="version")
def version() -> None:
    """Mostra la versione di GhePensAI Studio."""
    console.print(f"\n  [bold yellow]GHEPENSAI STUDIO[/bold yellow]  [dim yellow]{_LINE}[/dim yellow]  [dim white]v{_VERSION}[/dim white]\n")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
