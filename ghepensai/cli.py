"""
GhePensAI — CLI Entry Point
============================
Orchestratore della pipeline completa (Fasi 1-5) via Typer + Rich.

Comandi:
  ghepensai process AUDIO_FILE   Processa un file audio, genera il canzoniere .md
  ghepensai check                Verifica le dipendenze installate e LM Studio
  ghepensai version              Mostra la versione

Uso rapido:
  ghepensai process sala_prove.mp3
  ghepensai process registrazione.wav -o canzoniere.md --llm
  ghepensai process audio.mp3 --lang it --title "La nostra canzone" --verbose
  ghepensai check
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# PRIMO BLOCCO: fix encoding Windows PRIMA di qualsiasi import che produca
# output (Rich, Typer, ecc.).  Su Windows il terminale cp1252 non regge
# i caratteri Unicode dei box-drawing di Rich.  Reconfiguriamo stdout/stderr
# a UTF-8 in modo che l'intero processo usi la codifica corretta.
# ---------------------------------------------------------------------------
import sys as _sys

if _sys.platform == "win32":
    try:
        if hasattr(_sys.stdout, "reconfigure"):
            _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(_sys.stderr, "reconfigure"):
            _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

# ---------------------------------------------------------------------------
# Import standard (leggeri — nessuna dipendenza ML)
# ---------------------------------------------------------------------------
import importlib
import json
import logging
import re
import urllib.request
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

from ghepensai import config

# ---------------------------------------------------------------------------
# Console — legacy_windows=False forza ANSI invece del renderer Win32 cp1252
# ---------------------------------------------------------------------------
console = Console(highlight=True, legacy_windows=False)

# ---------------------------------------------------------------------------
# Typer app — NESSUN emoji/Unicode nella stringa help (Typer usa il suo
# renderer interno che potrebbe ancora usare cp1252 sul vecchio PowerShell)
# ---------------------------------------------------------------------------
app = typer.Typer(
    name="ghepensai",
    help=(
        "GhePensAI - Generatore automatico di canzonieri musicali.\n\n"
        "Elabora registrazioni audio (MP3/WAV) da sala prove e produce\n"
        "un canzoniere .md con BPM, sezioni e accordi allineati al testo."
    ),
    add_completion=False,
    rich_markup_mode=None,   # disabilita il markup Rich nel help di Typer
    no_args_is_help=True,
)

_VERSION = config.VERSION.lstrip("v")

# ---------------------------------------------------------------------------
# Banner ASCII grande (sicuro su Windows)
# ---------------------------------------------------------------------------
_BANNER = r"""
  ____ _   _ _____ ____  _____ _   _ ____    _    ___ 
 / ___| | | | ____|  _ \| ____| \ | / ___|  / \  |_ _|
| |  _| |_| |  _| | |_) |  _| |  \| \___ \ / _ \  | | 
| |_| |  _  | |___|  __/| |___| |\  |___) / ___ \ | | 
 \____|_| |_|_____|_|   |_____|_| \_|____/_/   \_\___|
"""
_LINE = "\u2500" * 56   # linea orizzontale Unicode sicura su UTF-8


# ===========================================================================
# Helpers
# ===========================================================================


def _print_banner() -> None:
    """Header con scritta grande ASCII GHEPENSAI + em-dash line in giallo."""
    console.print()
    console.print(f"[bold yellow]{_BANNER}[/bold yellow]")
    console.print(
        f"  [dim yellow]{_LINE}[/dim yellow]  "
        f"[dim white]v{_VERSION}[/dim white]"
    )
    console.print(
        "  [bold white]Generatore automatico di canzonieri musicali[/bold white]"
    )
    console.print(
        "  [dim]htdemucs_6s  \u00b7  Beat This!  \u00b7  BTC Chords  \u00b7  Qwen3-ASR / Whisper  \u00b7  LRCLIB[/dim]"
    )
    console.print(
        f"  [bold cyan]\u26a1 {config.HW_PROFILE.short_badge}[/bold cyan]"
    )
    console.print()


def _fmt_sec(sec: float) -> str:
    """Secondi -> stringa leggibile (es. 142.3 -> '2m 22s', 8.1 -> '8.1s')."""
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = int(sec // 60), int(sec % 60)
    return f"{m}m {s:02d}s"


def _rtf_label(rtf: float) -> str:
    """Commento colorato sul Real-Time Factor."""
    if rtf < 0.5:
        return f"[bold green]{rtf:.2f}x[/bold green]  (molto piu' veloce del real-time)"
    if rtf < 1.0:
        return f"[green]{rtf:.2f}x[/green]  (piu' veloce del real-time)"
    if rtf < 2.0:
        return f"[yellow]{rtf:.2f}x[/yellow]  (piu' lento del real-time)"
    return f"[red]{rtf:.2f}x[/red]  (significativamente piu' lento)"


def _unique_chords(labels: list[str], max_show: int = 10) -> str:
    """Lista de-duplicata degli accordi in ordine di prima apparizione."""
    seen: list[str] = []
    for c in labels:
        if c and c != "N" and not c.startswith("[") and c not in seen:
            seen.append(c)
    tail = "..." if len(seen) > max_show else ""
    return ", ".join(seen[:max_show]) + tail


def _section_summary(sections) -> str:
    """Struttura compatta: 'Intro - Strofa A x2 - Ritornello x2'."""
    parts = []
    for s in sections:
        suffix = f" x{s.repeat_count}" if s.repeat_count > 1 else ""
        parts.append(f"{s.label}{suffix}")
    return " - ".join(parts) or "(nessuna sezione)"


def _strip_markup(text: str) -> str:
    """Rimuove i tag Rich Markup per uso in contesti plain-text."""
    return re.sub(r"\[/?[a-zA-Z_ #0-9]*\]", "", text)


def _build_summary_table(
    *,
    title: str,
    bpm: float,
    key: str,
    language: str,
    lang_prob: float,
    chords_str: str,
    n_words: int,
    sections_str: str,
    output_path: Path,
    pdf_path: Path,
    timings: dict[str, float],
    audio_dur: float,
    lyrics_source: str = "asr",
) -> Table:
    """
    Costruisce la tabella Rich del riepilogo finale con metadati e tempi.

    Layout:
      Blocco 1 — metadati del brano (BPM, tonalita', lingua, accordi, struttura)
      Blocco 2 — tempi per fase + totale
      Blocco 3 — RTF con badge colorato
    """
    total_time = sum(timings.values())
    rtf        = total_time / max(audio_dur, 1.0)

    tbl = Table(
        title=None,
        box=box.SQUARE,
        show_header=True,
        header_style="bold yellow",
        border_style="dim yellow",
        expand=False,
        padding=(0, 2),
    )
    tbl.add_column("METADATO",  style="yellow", no_wrap=True, min_width=24)
    tbl.add_column("VALORE",    style="white",               min_width=34)

    # ── Metadati brano ──────────────────────────────────────────────────
    tbl.add_row("Titolo",            title)
    tbl.add_row("BPM",               f"{bpm:.0f}")
    tbl.add_row("Tonalita'",         key or "?")
    tbl.add_row("Lingua",            f"{language.upper()}  ({lang_prob:.2f})")
    tbl.add_row("Sorgente testo",    lyrics_source.upper())
    tbl.add_row("Accordi rilevati",  chords_str or "-")
    tbl.add_row("Parole trascritte", str(n_words))
    tbl.add_row("Struttura",         _strip_markup(sections_str))
    tbl.add_row("File Markdown",     str(output_path.name))
    tbl.add_row("File PDF",          str(pdf_path.name))

    tbl.add_section()

    # ── Tempi per fase ──────────────────────────────────────────────────
    for phase, sec in timings.items():
        tbl.add_row(f"  {phase}", _fmt_sec(sec))
    tbl.add_row("  [bold white]TOTALE[/bold white]", f"[bold white]{_fmt_sec(total_time)}[/bold white]")

    tbl.add_section()

    # ── RTF ──────────────────────────────────────────────────────────
    tbl.add_row("RTF (Real-Time Factor)", _rtf_label(rtf))

    return tbl


# ===========================================================================
# Comando: process
# ===========================================================================


@app.command(name="process")
def process(
    audio_file: Annotated[
        Path,
        typer.Argument(help="File audio da elaborare (MP3, WAV, FLAC, M4A...)"),
    ],
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Percorso output Markdown. Default: {stem}_canzoniere.md"),
    ] = None,
    lang: Annotated[
        Optional[str],
        typer.Option("--lang", "--language", "-l", help="Codice lingua ISO 639-1 (default: auto-detection)."),
    ] = None,
    title: Annotated[
        Optional[str],
        typer.Option("--title", "-t", help="Titolo del brano. Default: nome del file."),
    ] = None,
    llm: Annotated[
        bool,
        typer.Option("--llm/--no-llm", help="Abilita/disabilita il refinement LM Studio."),
    ] = False,
    llm_model: Annotated[
        str,
        typer.Option("--llm-model", help=f"Modello LM Studio (default: {config.LM_STUDIO_MODEL})."),
    ] = config.LM_STUDIO_MODEL,
    whisper_model: Annotated[
        str,
        typer.Option("--whisper-model", help=f"Modello Whisper (default: {config.WHISPER_MODEL})."),
    ] = config.WHISPER_MODEL,
    chord_mode: Annotated[
        str,
        typer.Option("--chord-mode", help="Modalita' accordi: 'full' (7, maj7, sus4, slash) o 'simplified' (solo triadi)."),
    ] = config.CHORD_VOCAB_MODE,
    no_lrclib: Annotated[
        bool,
        typer.Option("--no-lrclib", help="Disabilita la ricerca automatica del testo ufficiale su LRCLIB."),
    ] = False,
    lyrics_file: Annotated[
        Optional[Path],
        typer.Option("--lyrics-file", help="File di testo (.txt/.lrc) esterno da forzare sull'audio."),
    ] = None,
    bpm_prior: Annotated[
        float,
        typer.Option("--bpm-prior", help="BPM prior per il beat tracker (default: 120.0)."),
    ] = 120.0,
    no_vad: Annotated[
        bool,
        typer.Option("--no-vad", help="Disabilita il filtro VAD di Whisper."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Log di debug verboso."),
    ] = False,
) -> None:
    """
    Processa un file audio e genera il canzoniere Markdown + PDF.

    Pipeline v2.0 in 5 fasi:
      1. Separazione audio (htdemucs_6s 6-stem — ROCm/CUDA/MPS/DirectML/CPU)
      2. Analisi BPM, Downbeat (Beat This!) e Accordi (BTC 170+ Key-Aware Viterbi)
      3. Trascrizione vocale ibrida (LRCLIB + Qwen3-ASR / faster-whisper anti-loop)
      4. Allineamento chord-text (Downbeat Lead-In + Sub-word positioning)
      5. Struttura + rendering Markdown/PDF (SSM + LM Studio opzionale)
    """
    # ── Logging ────────────────────────────────────────────────────────────
    from rich.logging import RichHandler
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
    )

    _print_banner()

    # ── Validazione input ──────────────────────────────────────────────────
    audio_file = audio_file.resolve()
    if not audio_file.exists():
        console.print(Panel(
            f"[red]File non trovato:[/red]\n{audio_file}",
            title="[red]Errore — File non trovato[/red]",
            border_style="red",
        ))
        raise typer.Exit(1)

    custom_lyrics_text: Optional[str] = None
    if lyrics_file is not None:
        lyrics_file = lyrics_file.resolve()
        if not lyrics_file.exists():
            console.print(Panel(
                f"[red]File testo non trovato:[/red]\n{lyrics_file}",
                title="[red]Errore — File non trovato[/red]",
                border_style="red",
            ))
            raise typer.Exit(1)
        custom_lyrics_text = lyrics_file.read_text(encoding="utf-8", errors="replace")

    stem = audio_file.stem
    known_exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".wma", ".aac", ".webm"}
    while True:
        inner_p = Path(stem)
        if inner_p.suffix.lower() in known_exts:
            stem = inner_p.stem
        else:
            break

    song_title  = title or stem.replace("_", " ").replace("-", " ").title()

    if output:
        output_path = output.resolve()
        pdf_path    = output_path.with_suffix(".pdf")
    else:
        output_path = (Path.cwd() / f"{stem}.md").resolve()
        pdf_path    = (Path.cwd() / f"{stem}.pdf").resolve()

    # ── Pannello configurazione: Rule + tabella piatta ─────────────────────
    console.print(Rule(title="[bold yellow]  CONFIGURAZIONE  [/bold yellow]", style="dim yellow"))
    console.print()
    cfg_tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    cfg_tbl.add_column("K", style="dim yellow", no_wrap=True, min_width=14)
    cfg_tbl.add_column("V", style="white")
    cfg_tbl.add_row("File audio",   str(audio_file.name))
    cfg_tbl.add_row("Titolo",       song_title)
    cfg_tbl.add_row("Output MD",    str(output_path))
    cfg_tbl.add_row("Output PDF",   str(pdf_path))
    cfg_tbl.add_row("Hardware",     config.HW_PROFILE.short_badge)
    cfg_tbl.add_row("Lingua",       lang.upper() if lang else "AUTO-DETECTION")
    cfg_tbl.add_row("Motore Testo", f"Custom ({lyrics_file.name})" if lyrics_file else ("Ibrido (LRCLIB + ASR)" if not no_lrclib else "Solo ASR (Offline)"))
    cfg_tbl.add_row("Accordi",      f"BTC 170+ ({chord_mode.upper()})")
    cfg_tbl.add_row("Demucs Model", f"{config.DEMUCS_MODEL} ({config.DEMUCS_DEVICE})")
    cfg_tbl.add_row("LLM Refiner",  f"ON  ({llm_model})" if llm else "OFF")
    cfg_tbl.add_row("VAD",          "OFF" if no_vad else "ON")
    console.print(cfg_tbl)
    console.print()

    # ── Inizializza variabili che saranno visibili nel summary ─────────────
    timings:      dict[str, float] = {}
    chords_str    = ""
    n_words       = 0
    sections_str  = ""
    audio_dur     = 1.0
    bpm_val       = bpm_prior
    key_val       = "?"
    lang_detected = lang
    lang_prob     = 1.0
    lyrics_source = "asr"

    # ── Pipeline con Progress ──────────────────────────────────────────────
    try:
        with Progress(
            SpinnerColumn(spinner_name="dots", finished_text="[green]OK[/green]"),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:

            # ==============================================================
            # Fase 1 — Caricamento + Separazione
            # ==============================================================
            t1_id = progress.add_task(
                "[yellow]1/5[/yellow] Caricamento audio...",
                total=None,
            )

            # Import lazy (torch/demucs hanno startup lento)
            from ghepensai.separator.audio_io import load_audio
            from ghepensai.separator.demucs_adapter import DemucsAdapter

            t0 = perf_counter()
            audio_input = load_audio(str(audio_file))
            audio_dur   = audio_input.duration_seconds

            progress.update(
                t1_id,
                description=f"[yellow]1/5[/yellow] Separazione Demucs ({config.DEMUCS_MODEL})  [dim]({audio_dur:.1f}s audio)[/dim]",
            )

            separated = DemucsAdapter().separate(audio_input)
            timings["Separazione (Demucs)"] = perf_counter() - t0

            progress.update(
                t1_id, total=1, completed=1,
                description=(
                    f"[bold green]1/5[/bold green] Separazione completata  "
                    f"[dim]{_fmt_sec(timings['Separazione (Demucs)'])}[/dim]"
                ),
            )

            # ==============================================================
            # Fase 2 — BPM + Downbeat + Accordi BTC
            # ==============================================================
            t2_id = progress.add_task(
                "[yellow]2/5[/yellow] Analisi BPM, Downbeat e Accordi BTC...",
                total=None,
            )

            from ghepensai.chord_detector.bpm import BPMAnalyzer
            from ghepensai.chord_detector.chroma import ChromaExtractor
            from ghepensai.chord_detector.chord_recognizer import recognize_chords

            t0 = perf_counter()
            bpm_result     = BPMAnalyzer(start_bpm=bpm_prior).analyze(separated)
            chroma_result  = ChromaExtractor().extract(separated)
            chord_timeline = recognize_chords(
                chroma_result,
                bpm=bpm_result.bpm,
                beat_times=bpm_result.beat_times,
                downbeat_times=bpm_result.downbeat_times,
                vocab_mode=chord_mode,
            )
            timings["Analisi accordi"] = perf_counter() - t0

            bpm_val    = bpm_result.bpm
            key_val    = chord_timeline.estimated_key or "?"
            chords_str = _unique_chords([e.chord_label for e in chord_timeline.events])

            progress.update(
                t2_id, total=1, completed=1,
                description=(
                    f"[green]2/5[/green] "
                    f"BPM: [yellow]{bpm_val:.0f}[/yellow]  "
                    f"Tonalita': [yellow]{key_val}[/yellow]  "
                    f"Battute: [yellow]{len(bpm_result.downbeat_times)}[/yellow]  "
                    f"[dim]{_fmt_sec(timings['Analisi accordi'])}[/dim]"
                ),
            )

            # ==============================================================
            # Fase 3 — Trascrizione vocale Ibrida (LRCLIB + ASR + ForcedAligner)
            # ==============================================================
            t3_id = progress.add_task(
                f"[yellow]3/5[/yellow] Trascrizione vocale ibrida...",
                total=None,
            )

            from ghepensai.transcriber.qwen_asr_adapter import transcribe_hybrid

            prev_whisper_model = config.WHISPER_MODEL
            config.WHISPER_MODEL = whisper_model
            try:
                t0 = perf_counter()
                transcript = transcribe_hybrid(
                    vocals_path=separated.vocals_path,
                    source_audio_path=audio_file,
                    duration_seconds=audio_dur,
                    language=lang,
                    vad_filter=not no_vad,
                    enable_lrclib=not no_lrclib,
                    custom_lyrics=custom_lyrics_text,
                )
                timings["Trascrizione (Ibrida)"] = perf_counter() - t0
            finally:
                config.WHISPER_MODEL = prev_whisper_model

            n_words       = len(transcript.words)
            lang_detected = transcript.language
            lang_prob     = transcript.language_probability
            lyrics_source = getattr(transcript, "lyrics_source", "asr") or "asr"
            w_rtf         = timings["Trascrizione (Ibrida)"] / max(audio_dur, 1.0)

            progress.update(
                t3_id, total=1, completed=1,
                description=(
                    f"[green]3/5[/green] "
                    f"{n_words} parole  "
                    f"[dim]sorgente: {lyrics_source.upper()}  "
                    f"lingua: {lang_detected.upper()} (p={lang_prob:.2f})  "
                    f"RTF={w_rtf:.2f}x  "
                    f"{_fmt_sec(timings['Trascrizione (Ibrida)'])}[/dim]"
                ),
            )

            # ==============================================================
            # Fase 4 — Allineamento chord-text
            # ==============================================================
            t4_id = progress.add_task(
                "[yellow]4/5[/yellow] Allineamento chord-text...",
                total=None,
            )

            from ghepensai.aggregator.aligner import ChordTextAligner

            t0            = perf_counter()
            aligned_lines = ChordTextAligner().align(chord_timeline, transcript, beat_times=list(bpm_result.beat_times))
            timings["Allineamento"] = perf_counter() - t0

            n_instr = sum(1 for l in aligned_lines if l.line_text.startswith("["))
            progress.update(
                t4_id, total=1, completed=1,
                description=(
                    f"[green]4/5[/green] "
                    f"{len(aligned_lines)} linee  "
                    f"[dim]({n_instr} strumentali)  "
                    f"{_fmt_sec(timings['Allineamento'])}[/dim]"
                ),
            )

            # ==============================================================
            # Fase 5 — Struttura + Rendering + LLM (opzionale)
            # ==============================================================
            llm_label = f" + LM Studio ({llm_model})" if llm else ""
            t5_id = progress.add_task(
                f"[yellow]5/5[/yellow] Struttura e rendering{llm_label}...",
                total=None,
            )

            from ghepensai.aggregator.structure import (
                StructureDetector,
                StructureConfig,
                LLMRefiner,
            )
            from ghepensai.aggregator.renderer import MarkdownRenderer

            t0 = perf_counter()

            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=chord_timeline,
                bpm=bpm_val,
                title=song_title,
                duration_seconds=audio_dur,
                source_audio=str(audio_file),
                language=lang_detected or "it",
            )

            markdown = MarkdownRenderer().render(song_sheet)

            # LLM Refinement — opzionale, fail-safe
            if llm:
                refiner_cfg = StructureConfig(
                    llm_enabled=True,
                    llm_model=llm_model,
                    llm_base_url=config.LM_STUDIO_BASE_URL,
                    llm_api_key=config.LM_STUDIO_API_KEY,
                )
                markdown = LLMRefiner(refiner_cfg).refine(markdown, song_sheet=song_sheet)

            # Se l'utente ha specificato esplicitamente la lingua, questa ha priorità assoluta
            if lang is not None:
                song_sheet.language = lang

            lang_detected = song_sheet.language

            # Salva su disco (Markdown)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(markdown, encoding="utf-8")

            # Esportazione automatica PDF A4
            from ghepensai.aggregator.pdf_renderer import PDFRenderer
            pdf_renderer = PDFRenderer()
            pdf_renderer.render(song_sheet, pdf_path)

            timings["Struttura + Rendering"] = perf_counter() - t0

            sections_str = _section_summary(song_sheet.sections)
            progress.update(
                t5_id, total=1, completed=1,
                description=(
                    f"[bold green]5/5[/bold green] "
                    f"Struttura: [yellow]{_strip_markup(sections_str)}[/yellow]  "
                    f"[dim]{_fmt_sec(timings['Struttura + Rendering'])}[/dim]"
                ),
            )

    except KeyboardInterrupt:
        console.print()
        console.print("[yellow]Elaborazione interrotta dall'utente (Ctrl+C).[/yellow]")
        raise typer.Exit(0)

    except Exception as exc:
        console.print()
        console.print(Panel(
            f"[bold red]{type(exc).__name__}[/bold red]\n{exc}",
            title="[red]Errore durante l'elaborazione[/red]",
            border_style="red",
        ))
        if verbose:
            console.print_exception(show_locals=False)
        raise typer.Exit(1)

    # ── Riepilogo finale ────────────────────────────────────────────────
    console.print()
    console.print(Rule(title="[bold yellow]  RIEPILOGO ANALISI  [/bold yellow]", style="dim yellow"))
    console.print()

    summary_tbl = _build_summary_table(
        title=song_title,
        bpm=bpm_val,
        key=key_val,
        language=lang_detected,
        lang_prob=lang_prob,
        chords_str=chords_str,
        n_words=n_words,
        sections_str=sections_str,
        output_path=output_path,
        pdf_path=pdf_path,
        timings=timings,
        audio_dur=audio_dur,
        lyrics_source=lyrics_source,
    )
    console.print(summary_tbl, justify="center")
    console.print()

    console.print()
    console.print(Rule(title="[bold green]  COMPLETATO  [/bold green]", style="dim green"))
    console.print(
        f"  [green]Canzonieri salvati:[/green]\n"
        f"  - MD:  [bold white]{output_path}[/bold white]\n"
        f"  - PDF: [bold white]{pdf_path}[/bold white]"
    )
    console.print(Rule(style="dim green"))
    console.print()


# ===========================================================================
# Comando: check
# ===========================================================================


@app.command(name="check")
def check(
    lm_studio_url: Annotated[
        str,
        typer.Option("--lm-studio-url", help="URL LM Studio da verificare."),
    ] = config.LM_STUDIO_BASE_URL,
) -> None:
    """
    Verifica che tutte le dipendenze di GhePensAI siano installate.

    Controlla: pacchetti Python, accelerazione GPU (ROCm/CUDA/MPS/DirectML), LM Studio, cache modelli.
    """
    _print_banner()
    console.print(Rule(title="[bold yellow]  DIPENDENZE  [/bold yellow]", style="dim yellow"))
    console.print()

    # ── Dipendenze Python ──────────────────────────────────────────────────
    deps: list[tuple[str, str, str]] = [
        ("librosa",         "librosa",          "Fase 2 - MIR"),
        ("beat_this",       "beat-this",        "Fase 2 - Beat & Downbeat (opz.)"),
        ("soundfile",       "soundfile",        "Fase 1 - Audio I/O"),
        ("pydub",           "pydub",            "Fase 1 - Audio I/O"),
        ("demucs",          "demucs",           "Fase 1 - Separazione 6-stem"),
        ("audio_separator", "audio-separator",  "Fase 1 - Mel-Band RoFormer (opz.)"),
        ("faster_whisper",  "faster-whisper",   "Fase 3 - STT"),
        ("qwen_asr",        "qwen-asr",         "Fase 3 - Qwen3-ASR + Aligner (opz.)"),
        ("torch",           "torch (PyTorch)",  "Core ML"),
        ("numpy",           "numpy",            "Core"),
        ("scipy",           "scipy",            "Core"),
        ("pydantic",        "pydantic",         "Core - Data Models"),
        ("openai",          "openai",           "Fase 5 - LLM (opz.)"),
        ("typer",           "typer",            "CLI"),
        ("rich",            "rich",             "CLI"),
    ]

    dep_tbl = Table(
        title=None,
        box=box.SQUARE,
        header_style="bold yellow",
        border_style="dim yellow",
        padding=(0, 2),
    )
    dep_tbl.add_column("PACKAGE",   style="white",  no_wrap=True, min_width=20)
    dep_tbl.add_column("CATEGORIA", style="dim",    min_width=18)
    dep_tbl.add_column("STATUS",    style="bold",   min_width=12)
    dep_tbl.add_column("VERSIONE",  style="yellow", min_width=10)

    all_ok = True
    for mod_name, display, categoria in deps:
        try:
            mod    = importlib.import_module(mod_name)
            ver    = getattr(mod, "__version__", "?")
            status = "[green]OK[/green]"
        except ImportError:
            ver    = "-"
            status = "[yellow]OPZIONALE[/yellow]" if "opz." in categoria else "[red]MANCANTE[/red]"
            if "opz." not in categoria:
                all_ok = False
        dep_tbl.add_row(display, categoria, status, ver)

    # Hardware Accelerator row
    hw = config.HW_PROFILE
    hw_status = f"[bold green]{hw.accelerator.value.upper()}[/bold green]" if hw.is_gpu else "[yellow]CPU[/yellow]"
    dep_tbl.add_row("Hardware Backend", "Acceleratore ML", hw_status, hw.device_name)

    console.print(dep_tbl)
    console.print()
    console.print(Rule(title="[bold yellow]  SERVIZI LOCALI  [/bold yellow]", style="dim yellow"))
    console.print()
    svc_tbl = Table(
        title=None,
        box=box.SQUARE,
        header_style="bold yellow",
        border_style="dim yellow",
        padding=(0, 2),
    )
    svc_tbl.add_column("SERVIZIO",  style="white", min_width=12)
    svc_tbl.add_column("URL",       style="dim",   min_width=32)
    svc_tbl.add_column("STATUS",    style="bold",  min_width=16)
    svc_tbl.add_column("INFO",      style="yellow")

    try:
        models_url = lm_studio_url.rstrip("/v1").rstrip("/") + "/v1/models"
        with urllib.request.urlopen(models_url, timeout=3) as resp:
            data   = json.loads(resp.read().decode())
            models = [m.get("id", "?") for m in data.get("data", [])]
            info   = ", ".join(models[:3]) + ("..." if len(models) > 3 else "") or "nessun modello caricato"
            lm_status = "[green]Raggiungibile[/green]"
    except Exception as exc:
        lm_status = "[yellow]Non raggiungibile[/yellow]"
        info      = "Avvia LM Studio e carica un modello, poi abilita il server locale"

    svc_tbl.add_row("LM Studio", lm_studio_url, lm_status, info)
    console.print(svc_tbl)
    console.print()

    # ── Cache Whisper ───────────────────────────────────────────────────
    console.print(Rule(title="[bold yellow]  MODELLI AI  [/bold yellow]", style="dim yellow"))
    console.print()
    whisper_cache = config.CACHE_DIR / "whisper"
    model_dirs    = list(whisper_cache.glob("*large*")) if whisper_cache.exists() else []
    if model_dirs:
        console.print(f"  [green]OK[/green]  Whisper cache:  [yellow]{model_dirs[0].name}[/yellow]")
    else:
        console.print(
            "  [yellow]![/yellow]  Whisper non in cache "
            f"({whisper_cache}). Sara' scaricato automaticamente."
        )

    console.print()
    if all_ok:
        console.print("[bold green]Tutte le dipendenze principali sono presenti.[/bold green]")
    else:
        console.print(
            "[bold yellow]Alcune dipendenze mancano. "
            "Esegui: pip install -e .[dev][/bold yellow]"
        )


# ===========================================================================
# Comando: gui
# ===========================================================================


@app.command(name="gui")
def gui() -> None:
    """Avvia l'interfaccia grafica (GUI) di GhePensAI."""
    from ghepensai.gui import launch_gui
    launch_gui()


# ===========================================================================
# Comando: version
# ===========================================================================


@app.command(name="version")
def version() -> None:
    """Mostra la versione di GhePensAI."""
    console.print()
    console.print(
        f"  [bold yellow]GHEPENSAI[/bold yellow]"
        f"  [dim yellow]{_LINE}[/dim yellow]  "
        f"[dim white]v{_VERSION}[/dim white]"
    )
    console.print("  [bold white]Generatore automatico di canzonieri musicali[/bold white]")
    console.print("  [dim]htdemucs_6s  \u00b7  Beat This!  \u00b7  BTC Chords  \u00b7  Qwen3-ASR / Whisper  \u00b7  LRCLIB[/dim]")
    console.print(f"  [bold cyan]\u26a1 {config.HW_PROFILE.short_badge}[/bold cyan]")
    console.print()


# ===========================================================================
# Entry point
# ===========================================================================


def main() -> None:
    """Entry point dichiarato in pyproject.toml [project.scripts]."""
    app()


if __name__ == "__main__":
    main()
