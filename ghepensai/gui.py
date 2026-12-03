"""
GhePensAI v2.0 — Studio Desktop GUI
=====================================
Interfaccia grafica desktop moderna, responsiva e intuitiva basata su CustomTkinter
e TkinterDnD2, progettata con architettura Split-Pane regolabile a 3 regioni:

  1. Top Studio Header Bar:
     - Brand & versione, Badge Hardware GPU/CPU live, Stato LM Studio,
       Gestione Cache rapida e accesso al Setlist Compiler.
  2. Pannello Sinistro (Controlli & Input — ridimensionabile e scrollabile):
     - Drag & Drop Audio ad alto contrasto
     - Destinazione file (.md e .pdf)
     - Impostazioni Musicali Principali (Accordi Completi/Semplificati con switch
       istantaneo <0.5s, Testo Ufficiale LRCLIB 100%, Editor Testo <1s)
     - Parametri Esperti sbloccabili (Lingua, Smoothing CQT, Snap Metrico, VAD, LLM)
     - Barra di Azione Fissa con pulsante "AVVIA PROCESSO" e apertura rapida PDF/MD.
  3. Pannello Destro + Dock Inferiore (ridimensionabili in orizzontale e verticale):
     - Dashboard Telemetria Musicale (5 Card responsive: BPM & Battute, Tonalità,
       Sorgente Testo, Accordi Rilevati, Velocità RTF)
     - Canzoniere Interattivo (Sheet Viewer con zoom carattere A-/A+, copia 1-click,
       commutazione istantanea accordi Completi/Semplificati, e Anteprima PDF)
     - Stepper Visuale a 5 Fasi + Barra di Progresso continua con ETA + Console Log.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import queue
import re
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
from tkinterdnd2 import DND_FILES, TkinterDnD

from ghepensai import config

logger = logging.getLogger(__name__)


# =============================================================================
# Utility UI: ToolTip & Redirector Coda Log
# =============================================================================


class ToolTip:
    """Tooltip moderno scuro con bordo giallo (#FFD300) al passaggio del mouse."""

    def __init__(self, widget, text: str, delay: int = 350):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.tip_window: Optional[tk.Toplevel] = None
        self.id: Optional[str] = None
        self.widget.bind("<Enter>", self.enter, add="+")
        self.widget.bind("<Leave>", self.leave, add="+")
        self.widget.bind("<ButtonPress>", self.leave, add="+")

    def enter(self, event=None):
        self.schedule()

    def leave(self, event=None):
        self.unschedule()
        self.hide()

    def schedule(self):
        self.unschedule()
        self.id = self.widget.after(self.delay, self.show)

    def unschedule(self):
        id_ = self.id
        self.id = None
        if id_:
            self.widget.after_cancel(id_)

    def show(self):
        if self.tip_window:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")

        frame = tk.Frame(
            tw,
            background="#181818",
            highlightbackground="#FFD300",
            highlightthickness=1,
        )
        frame.pack()

        label = tk.Label(
            frame,
            text=self.text,
            justify="left",
            background="#181818",
            foreground="#E0E0E0",
            font=("Inter", 10, "normal"),
            padx=10,
            pady=7,
            wraplength=300,
        )
        label.pack()

    def hide(self):
        tw = self.tip_window
        self.tip_window = None
        if tw:
            tw.destroy()


class QueueLoggerHandler(logging.Handler):
    """Invia i record di logging Python alla coda thread-safe della GUI."""

    def __init__(self, log_queue: queue.Queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_queue.put(msg + "\n")
        except Exception:
            self.handleError(record)


class StdoutRedirector:
    """Reindirizza sys.stdout / sys.stderr alla coda thread-safe della GUI."""

    def __init__(self, log_queue: queue.Queue):
        self.log_queue = log_queue

    def write(self, text: str):
        if text:
            self.log_queue.put(text)

    def flush(self):
        pass


# =============================================================================
# Finestra Principale: GhePensAIGUI (Studio v2.0)
# =============================================================================


class GhePensAIGUI(ctk.CTk, TkinterDnD.DnDWrapper):
    """
    Finestra principale di GhePensAI v2.0.
    Architettura Split-Pane responsiva a 3 quadranti ridimensionabili con
    Dashboard Telemetria, Stepper a 5 Fasi e Canzoniere Interattivo.
    """

    # Palette Colori Ufficiale GhePensAI
    BG_ROOT = "#121212"
    BG_PANEL = "#1A1A1A"
    BG_CARD = "#222222"
    BG_INPUT = "#141414"
    BORDER_COLOR = "#2E2E2E"
    SASH_BG = "#2A2A2A"

    def __init__(self):
        super().__init__()
        self.TkdndVersion = TkinterDnD._require(self)

        # Configurazione finestra principale
        self.title(f"GhePensAI {config.VERSION} — Canzonieri Automatici")
        self.geometry("1480x900")
        self.minsize(1024, 680)
        self.configure(fg_color=self.BG_ROOT)

        ctk.set_appearance_mode("Dark")
        self.accent_color = "#FFD300"      # Giallo brillante GhePensAI
        self.btn_hover_color = "#FFE344"   # Giallo chiaro hover

        # Configura Font TrueType/OpenType vettoriali con anti-aliasing Xft (Inter + JetBrains Mono)
        self.font_sans, self.font_mono = self._configure_crisp_fonts()

        # Icona finestra (256x256 G Gialla)
        try:
            icon_path = self._generate_g_icon()
            if icon_path and icon_path.exists():
                from PIL import Image, ImageTk
                self._icon_photo = ImageTk.PhotoImage(Image.open(icon_path), master=self)
                self.iconphoto(False, self._icon_photo)
        except Exception as e:
            logger.warning("Impossibile caricare l'icona personalizzata: %s", e)

        # Stato applicazione
        self.selected_audio_path: Optional[Path] = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.running_thread: Optional[threading.Thread] = None
        self.llm_connected = False
        self.last_input_dir = str(Path.home())
        self._sheet_font_size = 13

        # Stato v2.0 per Ri-Allineamento Istantaneo (<1s) e Cambio Vocabolario Accordi (<0.5s)
        self.custom_lyrics_override: Optional[str] = None
        self._last_chroma_result = None
        self._last_chord_timeline = None
        self._last_bpm_result = None
        self._last_transcript = None
        self._last_audio_dur: float = 0.0
        self._last_output_path: Optional[Path] = None
        self._last_pdf_path: Optional[Path] = None
        self._last_markdown: str = ""

        # Stato Progresso Continuo & Calibrazione (compatibile con test suite)
        self.progress_active = False
        self.current_phase = "init"
        self.phase_start_time = 0.0
        self.pipeline_start_time = 0.0
        self.expected_durations: dict[str, float] = {}
        self.phase_weights = {
            "demucs": 0.163,
            "librosa": 0.199,
            "whisper": 0.148,
            "aligner": 0.006,
            "structure": 0.157,
        }
        self.completed_parallel_phases: set[str] = set()
        self._recalculate_phase_ranges()

        # Costruzione interfaccia grafica
        self._build_layout()

        # Reindirizzamento stdout/stderr/logging verso la Console GUI
        self._setup_logging_redirect()

        # Blocca i parametri tecnici esperti di default (modalità automatica)
        self._set_widgets_state("disabled")

        # Carica le impostazioni utente salvate
        self._load_settings()

        # Gestione chiusura e loop asincroni
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_log_queue()

        self.llm_check_thread = threading.Thread(
            target=self._check_llm_connection_loop, daemon=True
        )
        self.llm_check_thread.start()

    def _configure_crisp_fonts(self) -> tuple[str, str]:
        """
        Seleziona e applica globalmente i migliori font vettoriali anti-aliased
        (Inter per la UI e JetBrains Mono per il canzoniere/accordi), evitando
        il fallback di X11 sui vecchi font bitmap pixellati ('fixed' / 'Courier').
        """
        import tkinter.font as tkfont

        available = {f.lower(): f for f in tkfont.families(self)}

        sans_candidates = [
            "Inter",
            "DejaVu Sans",
            "Liberation Sans",
            "Ubuntu",
            "Cantarell",
            "Noto Sans",
        ]
        mono_candidates = [
            "JetBrains Mono",
            "DejaVu Sans Mono",
            "Liberation Mono",
            "Fira Code",
            "Ubuntu Mono",
            "Nimbus Mono PS",
        ]

        chosen_sans = "DejaVu Sans"
        for cand in sans_candidates:
            if cand.lower() in available:
                chosen_sans = available[cand.lower()]
                break

        chosen_mono = "DejaVu Sans Mono"
        for cand in mono_candidates:
            if cand.lower() in available:
                chosen_mono = available[cand.lower()]
                break

        # Imposta il font predefinito di CustomTkinter (sostituendo 'Roboto' se assente)
        try:
            ctk.ThemeManager.theme["CTkFont"]["family"] = chosen_sans
        except Exception:
            pass

        # Aggiorna anche i font predefiniti di Tkinter
        for tk_font_name, fam in [
            ("TkDefaultFont", chosen_sans),
            ("TkTextFont", chosen_sans),
            ("TkMenuFont", chosen_sans),
            ("TkHeadingFont", chosen_sans),
            ("TkTooltipFont", chosen_sans),
            ("TkFixedFont", chosen_mono),
        ]:
            try:
                f_obj = tkfont.nametofont(tk_font_name, root=self)
                f_obj.configure(family=fam)
            except Exception:
                pass

        return chosen_sans, chosen_mono

    # =========================================================================
    # COSTRUZIONE LAYOUT RESPONSIVE A 3 REGIONI
    # =========================================================================

    def _build_layout(self):
        self.grid_rowconfigure(0, weight=0)  # Top Header Bar fissa
        self.grid_rowconfigure(1, weight=1)  # Main PanedWindow espandibile
        self.grid_columnconfigure(0, weight=1)

        # ── 1. TOP STUDIO HEADER BAR ─────────────────────────────────────────
        self._build_header_bar()

        # ── 2. MAIN VERTICAL PANEDWINDOW (Sopra: Workspace | Sotto: Stepper & Log)
        self.main_pane = tk.PanedWindow(
            self,
            orient="vertical",
            bd=0,
            bg="#232323",
            sashwidth=4,
            sashpad=0,
            sashrelief="flat",
            showhandle=False,
            opaqueresize=True,
        )
        self.main_pane.grid(row=1, column=0, sticky="nsew", padx=6, pady=(2, 6))

        # ── 2A. TOP HORIZONTAL PANEDWINDOW (Sinistra: Controlli | Destra: Canzoniere & Metriche)
        self.top_pane = tk.PanedWindow(
            self.main_pane,
            orient="horizontal",
            bd=0,
            bg="#232323",
            sashwidth=4,
            sashpad=0,
            sashrelief="flat",
            showhandle=False,
            opaqueresize=True,
        )
        self.main_pane.add(self.top_pane, minsize=380, stretch="always")

        # Costruisce Pannello Sinistro (Controlli) e Pannello Destro (Canzoniere + Telemetria)
        self._build_left_control_panel()
        self._build_right_studio_panel()

        # ── 2B. BOTTOM DOCK (Stepper 5 Fasi + Progress Bar + Console Log) ────
        self._build_bottom_pipeline_dock()

        # Imposta le proporzioni iniziali ottimali dopo il rendering iniziale
        self.after(60, self._set_initial_sash_positions)

    def _set_initial_sash_positions(self):
        """Imposta proporzioni iniziali bilanciate per i divisori regolabili."""
        try:
            total_w = self.winfo_width()
            total_h = self.winfo_height()
            if total_w > 800:
                left_w = max(390, min(460, int(total_w * 0.30)))
                self.top_pane.sash_place(0, left_w, 0)
            if total_h > 600:
                top_h = max(460, int(total_h * 0.72))
                self.main_pane.sash_place(0, 0, top_h)
        except Exception:
            pass

    # ── Top Header Bar ───────────────────────────────────────────────────────

    def _build_header_bar(self):
        header = ctk.CTkFrame(
            self,
            fg_color=self.BG_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
            height=48,
        )
        header.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 2))
        header.grid_columnconfigure(1, weight=1)

        # Brand Sinistra
        brand_frame = ctk.CTkFrame(header, fg_color="transparent")
        brand_frame.grid(row=0, column=0, padx=12, pady=6, sticky="w")

        logo_badge = ctk.CTkLabel(
            brand_frame,
            text="G",
            width=30,
            height=30,
            fg_color=self.accent_color,
            text_color="#000000",
            corner_radius=7,
            font=ctk.CTkFont(size=17, weight="bold"),
        )
        logo_badge.pack(side="left", padx=(0, 10))

        title_stack = ctk.CTkFrame(brand_frame, fg_color="transparent")
        title_stack.pack(side="left")

        ver_str = config.VERSION if str(config.VERSION).startswith("v") else f"v{config.VERSION}"
        ctk.CTkLabel(
            title_stack,
            text=f"GhePensAI  {ver_str}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#FFFFFF",
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_stack,
            text="Generatore Automatico di Canzonieri Musicali (Testo 100% + Accordi BTC)",
            font=ctk.CTkFont(size=10),
            text_color="#999999",
        ).pack(anchor="w")

        # Status & Strumenti Destra
        right_bar = ctk.CTkFrame(header, fg_color="transparent")
        right_bar.grid(row=0, column=2, padx=12, pady=6, sticky="e")

        # Badge Hardware GPU/CPU
        hw_color = "#4CAF50" if config.HW_PROFILE.is_gpu else "#FFA726"
        self.hw_badge_lbl = ctk.CTkLabel(
            right_bar,
            text=f"⚡ {config.HW_PROFILE.short_badge}",
            fg_color="#142618" if config.HW_PROFILE.is_gpu else "#2A2012",
            text_color=hw_color,
            corner_radius=6,
            padx=10,
            pady=3,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.hw_badge_lbl.pack(side="left", padx=(0, 6))
        ToolTip(
            self.hw_badge_lbl,
            "Accelerazione hardware attiva per Demucs 6-Stem, Beat This! e trascrizione vocale.",
        )

        # Badge Stato LM Studio
        self.llm_status_lbl = ctk.CTkLabel(
            right_bar,
            text="LM Studio: offline",
            fg_color="#241616",
            text_color="#F44336",
            corner_radius=6,
            padx=10,
            pady=3,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.llm_status_lbl.pack(side="left", padx=(0, 6))
        ToolTip(
            self.llm_status_lbl,
            "Stato del server locale opzionale LM Studio (localhost:1234).",
        )

        # Cache Info + Pulsante Svuota
        cache_box = ctk.CTkFrame(right_bar, fg_color="#141414", corner_radius=6)
        cache_box.pack(side="left", padx=(0, 6))

        self.cache_size_lbl = ctk.CTkLabel(
            cache_box,
            text="Cache: 0 MB",
            font=ctk.CTkFont(size=11),
            text_color="#888888",
            padx=8,
        )
        self.cache_size_lbl.pack(side="left", pady=3)

        self.clear_cache_btn = ctk.CTkButton(
            cache_box,
            text="🗑",
            width=26,
            height=24,
            fg_color="#2E1A1A",
            hover_color="#4E2222",
            text_color="#FF6B6B",
            corner_radius=5,
            font=ctk.CTkFont(size=12),
            command=self._clear_demucs_cache,
        )
        self.clear_cache_btn.pack(side="left", padx=(0, 4), pady=2)
        ToolTip(self.clear_cache_btn, "Svuota la cache delle tracce separate da Demucs.")
        self._update_cache_size_label()

        # Pulsante Setlist Compiler
        self.setlist_btn = ctk.CTkButton(
            right_bar,
            text="📚 Setlist PDF",
            height=28,
            width=110,
            fg_color="#262626",
            hover_color="#363636",
            border_width=1,
            border_color=self.accent_color,
            text_color=self.accent_color,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._open_setlist_compiler,
        )
        self.setlist_btn.pack(side="left")
        ToolTip(
            self.setlist_btn,
            "Unisce più canzonieri PDF in un unico libro con indice cliccabile.",
        )

    # ── Pannello Sinistro: Input, Impostazioni & Avvio ───────────────────────

    def _build_left_control_panel(self):
        left_container = ctk.CTkFrame(
            self.top_pane,
            fg_color=self.BG_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        left_container.grid_rowconfigure(0, weight=1)  # Area scrollabile
        left_container.grid_rowconfigure(1, weight=0)  # Barra Avvio fissa in basso
        left_container.grid_columnconfigure(0, weight=1)
        self.top_pane.add(left_container, minsize=350, stretch="never")

        # Area scrollabile compatta con supporto completo alla rotella del mouse su Linux
        scroll = ctk.CTkScrollableFrame(
            left_container,
            fg_color="transparent",
            scrollbar_button_color="#2A2A2A",
            scrollbar_button_hover_color="#444444",
        )
        scroll.grid(row=0, column=0, sticky="nsew", padx=2, pady=(2, 0))
        scroll.grid_columnconfigure(0, weight=1)
        self.left_scroll = scroll

        # ── SEZIONE 1: TRACCIA AUDIO (DRAG & DROP) ───────────────────────────
        sec1 = ctk.CTkFrame(
            scroll,
            fg_color=self.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        sec1.pack(fill="x", padx=4, pady=(2, 5))

        sec1_hdr = ctk.CTkFrame(sec1, fg_color="transparent")
        sec1_hdr.pack(fill="x", padx=10, pady=(7, 4))
        ctk.CTkLabel(
            sec1_hdr,
            text="①  TRACCIA AUDIO IN INPUT",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        ).pack(side="left")

        self.dnd_frame = ctk.CTkFrame(
            sec1,
            fg_color=self.BG_INPUT,
            border_width=2,
            border_color=self.accent_color,
            corner_radius=7,
        )
        self.dnd_frame.pack(fill="x", padx=10, pady=(0, 8))

        self.dnd_label = ctk.CTkLabel(
            self.dnd_frame,
            text="🎵  Trascina qui un file audio\n(.flac, .mp3, .wav, .ogg, .m4a)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#CCCCCC",
            justify="center",
        )
        self.dnd_label.pack(fill="x", padx=10, pady=(8, 4))

        browse_btn = ctk.CTkButton(
            self.dnd_frame,
            text="📂  Sfoglia File Audio...",
            height=28,
            fg_color="#2E2E2E",
            hover_color="#424242",
            text_color="#FFFFFF",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._browse_file,
        )
        browse_btn.pack(pady=(0, 8))

        self.dnd_frame.drop_target_register(DND_FILES)
        self.dnd_frame.dnd_bind("<<Drop>>", self._on_file_drop)

        # ── SEZIONE 2: DESTINAZIONE & NOME CANZONIERE ────────────────────────
        sec2 = ctk.CTkFrame(
            scroll,
            fg_color=self.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        sec2.pack(fill="x", padx=4, pady=(0, 5))

        ctk.CTkLabel(
            sec2,
            text="②  DESTINAZIONE CANZONIERE (.MD & .PDF)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        ).pack(anchor="w", padx=10, pady=(7, 4))

        ctk.CTkLabel(
            sec2,
            text="Titolo / Nome file di output:",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(anchor="w", padx=10, pady=(0, 1))

        self.out_name_entry = ctk.CTkEntry(
            sec2,
            placeholder_text="Autocompilato dal nome del brano...",
            height=28,
            fg_color=self.BG_INPUT,
            border_color="#383838",
        )
        self.out_name_entry.pack(fill="x", padx=10, pady=(0, 5))

        ctk.CTkLabel(
            sec2,
            text="Cartella di salvataggio:",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(anchor="w", padx=10, pady=(0, 1))

        dest_row = ctk.CTkFrame(sec2, fg_color="transparent")
        dest_row.pack(fill="x", padx=10, pady=(0, 8))
        dest_row.grid_columnconfigure(0, weight=1)

        self.dest_entry = ctk.CTkEntry(
            dest_row,
            height=28,
            fg_color=self.BG_INPUT,
            border_color="#383838",
        )
        self.dest_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        dest_btn = ctk.CTkButton(
            dest_row,
            text="📂 Scegli",
            width=76,
            height=28,
            fg_color="#2E2E2E",
            hover_color="#424242",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._browse_directory,
        )
        dest_btn.grid(row=0, column=1)

        # ── SEZIONE 3: ACCORDI & TESTO (SEMPRE ATTIVI E IMMEDIATI) ───────────
        sec3 = ctk.CTkFrame(
            scroll,
            fg_color=self.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        sec3.pack(fill="x", padx=4, pady=(0, 5))

        ctk.CTkLabel(
            sec3,
            text="③  STILE ACCORDI & TESTO UFFICIALE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        ).pack(anchor="w", padx=10, pady=(7, 4))

        ctk.CTkLabel(
            sec3,
            text="Complessità Accordi:",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(anchor="w", padx=10, pady=(0, 1))

        self.chord_mode_menu = ctk.CTkOptionMenu(
            sec3,
            values=[
                "COMPLETI (7, maj7, sus4, /basso)",
                "SEMPLIFICATI (Triadi base)",
            ],
            height=28,
            fg_color="#2A2A2A",
            button_color="#3A3A3A",
            button_hover_color="#4A4A4A",
            text_color="#FFFFFF",
            command=self._on_chord_mode_changed,
        )
        self.chord_mode_menu.set("COMPLETI (7, maj7, sus4, /basso)")
        self.chord_mode_menu.pack(fill="x", padx=10, pady=(0, 7))
        ToolTip(
            self.chord_mode_menu,
            "Scegli se visualizzare gli accordi estesi (maj7, m7, sus4, rivolti) "
            "o semplificarli alle sole triadi Maggiori/Minori. Se cambi dopo l'analisi, "
            "il canzoniere si aggiorna in meno di mezzo secondo!",
        )

        # Switch LRCLIB + Pulsante Editor Testo
        lrc_row = ctk.CTkFrame(sec3, fg_color="transparent")
        lrc_row.pack(fill="x", padx=10, pady=(0, 8))
        lrc_row.grid_columnconfigure(0, weight=1)

        self.lrclib_switch = ctk.CTkSwitch(
            lrc_row,
            text="Testo Ufficiale LRCLIB",
            progress_color=self.accent_color,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._save_settings,
        )
        self.lrclib_switch.select()
        self.lrclib_switch.grid(row=0, column=0, sticky="w")
        ToolTip(
            self.lrclib_switch,
            "Cerca automaticamente il testo sincronizzato ufficiale su LRCLIB "
            "per garantire il 100% di parole esatte.",
        )

        self.edit_lyrics_btn = ctk.CTkButton(
            lrc_row,
            text="✎ Testo / Ri-Allinea (1s)",
            height=28,
            width=160,
            fg_color="#262626",
            hover_color="#383838",
            border_width=1,
            border_color=self.accent_color,
            text_color=self.accent_color,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._open_lyrics_editor,
        )
        self.edit_lyrics_btn.grid(row=0, column=1, sticky="e", padx=(6, 0))
        ToolTip(
            self.edit_lyrics_btn,
            "Incolla il testo ufficiale o correggi una parola e ri-allinea gli accordi "
            "istantaneamente (<1s) senza rielaborare l'audio!",
        )

        # ── SEZIONE 4: PARAMETRI TECNICI AVANZATI (SBLOCCABILI) ──────────────
        sec4 = ctk.CTkFrame(
            scroll,
            fg_color=self.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        sec4.pack(fill="x", padx=4, pady=(0, 4))

        sec4_hdr = ctk.CTkFrame(sec4, fg_color="transparent")
        sec4_hdr.pack(fill="x", padx=10, pady=(7, 4))

        ctk.CTkLabel(
            sec4_hdr,
            text="④  PARAMETRI TECNICI",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        ).pack(side="left")

        self.unlock_switch = ctk.CTkSwitch(
            sec4_hdr,
            text="Personalizza",
            progress_color=self.accent_color,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._on_unlock_toggle,
        )
        self.unlock_switch.pack(side="right")
        ToolTip(
            self.unlock_switch,
            "Di default GhePensAI usa i parametri ottimali calibrati. "
            "Attiva questo switch per modificare manualmente lingua, smoothing, snap e VAD.",
        )

        # Lingua
        lang_row = ctk.CTkFrame(sec4, fg_color="transparent")
        lang_row.pack(fill="x", padx=10, pady=(1, 4))
        ctk.CTkLabel(
            lang_row,
            text="Lingua Audio:",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(side="left")

        self.lang_menu = ctk.CTkOptionMenu(
            lang_row,
            values=["AUTO-DETECTION", "IT", "EN", "ES", "FR", "DE"],
            width=165,
            height=26,
            fg_color="#2A2A2A",
            button_color="#3A3A3A",
            text_color="#FFFFFF",
            command=lambda _: self._save_settings(),
        )
        self.lang_menu.set("AUTO-DETECTION")
        self.lang_menu.pack(side="right")

        # Smoothing Slider
        sm_hdr = ctk.CTkFrame(sec4, fg_color="transparent")
        sm_hdr.pack(fill="x", padx=10, pady=(1, 0))
        ctk.CTkLabel(
            sm_hdr,
            text="Smoothing Armonico (frame):",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(side="left")
        self.smooth_val_lbl = ctk.CTkLabel(
            sm_hdr,
            text="11",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        )
        self.smooth_val_lbl.pack(side="right")

        self.smooth_slider = ctk.CTkSlider(
            sec4,
            from_=3,
            to=21,
            number_of_steps=9,
            height=14,
            button_color=self.accent_color,
            progress_color=self.accent_color,
            command=self._on_smooth_changed,
        )
        self.smooth_slider.set(11)
        self.smooth_slider.pack(fill="x", padx=10, pady=(1, 4))

        # Snap Tolerance Slider
        sn_hdr = ctk.CTkFrame(sec4, fg_color="transparent")
        sn_hdr.pack(fill="x", padx=10, pady=(1, 0))
        ctk.CTkLabel(
            sn_hdr,
            text="Tolleranza Snap ai Beat:",
            font=ctk.CTkFont(size=11),
            text_color="#BBBBBB",
        ).pack(side="left")
        self.snap_val_lbl = ctk.CTkLabel(
            sn_hdr,
            text="150 ms",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.accent_color,
        )
        self.snap_val_lbl.pack(side="right")

        self.snap_slider = ctk.CTkSlider(
            sec4,
            from_=50,
            to=300,
            number_of_steps=25,
            height=14,
            button_color=self.accent_color,
            progress_color=self.accent_color,
            command=self._on_snap_changed,
        )
        self.snap_slider.set(150)
        self.snap_slider.pack(fill="x", padx=10, pady=(1, 5))

        # Switch VAD & LLM Refiner sulla stessa riga compatta
        toggles_row = ctk.CTkFrame(sec4, fg_color="transparent")
        toggles_row.pack(fill="x", padx=10, pady=(0, 8))

        self.vad_switch = ctk.CTkSwitch(
            toggles_row,
            text="Filtro Silenzi VAD",
            progress_color=self.accent_color,
            font=ctk.CTkFont(size=11),
            command=self._save_settings,
        )
        self.vad_switch.select()
        self.vad_switch.pack(side="left")

        self.llm_switch = ctk.CTkSwitch(
            toggles_row,
            text="LLM Refiner",
            progress_color=self.accent_color,
            font=ctk.CTkFont(size=11),
            command=self._on_llm_switch_clicked,
        )
        self.llm_switch.pack(side="right")

        # Abilita lo scroll con la rotella del mouse su tutto il pannello sinistro (Linux X11/Wayland)
        self._bind_mousewheel_recursive(scroll)

        # ── BARRA DI AZIONE FISSA IN BASSO A SINISTRA ────────────────────────
        action_bar = ctk.CTkFrame(
            left_container,
            fg_color="#161616",
            corner_radius=8,
            border_width=1,
            border_color="#2A2A2A",
        )
        action_bar.grid(row=1, column=0, sticky="ew", padx=6, pady=(2, 6))
        action_bar.grid_columnconfigure(0, weight=1)
        action_bar.grid_columnconfigure(1, weight=1)

        self.start_btn = ctk.CTkButton(
            action_bar,
            text="AVVIA PROCESSO",
            height=42,
            fg_color=self.accent_color,
            hover_color=self.btn_hover_color,
            text_color="#000000",
            corner_radius=7,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._start_pipeline,
        )
        self.start_btn.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(8, 5))

        self.open_pdf_quick_btn = ctk.CTkButton(
            action_bar,
            text="📄 Apri PDF",
            height=28,
            fg_color="#262626",
            hover_color="#383838",
            text_color="#CCCCCC",
            font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled",
            command=self._open_last_pdf,
        )
        self.open_pdf_quick_btn.grid(row=1, column=0, sticky="ew", padx=(8, 3), pady=(0, 6))

        self.open_md_quick_btn = ctk.CTkButton(
            action_bar,
            text="📝 Apri Markdown",
            height=28,
            fg_color="#262626",
            hover_color="#383838",
            text_color="#CCCCCC",
            font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled",
            command=self._open_last_md,
        )
        self.open_md_quick_btn.grid(row=1, column=1, sticky="ew", padx=(3, 8), pady=(0, 6))

    def _bind_mousewheel_recursive(self, widget):
        """Collega gli eventi rotella del mouse (<Button-4>, <Button-5>, <MouseWheel>) a tutti i widget figli."""
        try:
            widget.bind("<Button-4>", lambda e: self._on_left_mousewheel(-1), add="+")
            widget.bind("<Button-5>", lambda e: self._on_left_mousewheel(1), add="+")
            widget.bind(
                "<MouseWheel>",
                lambda e: self._on_left_mousewheel(-1 if e.delta > 0 else 1),
                add="+",
            )
            for child in widget.winfo_children():
                self._bind_mousewheel_recursive(child)
        except Exception:
            pass

    def _on_left_mousewheel(self, direction: int):
        """Scorre l'area di sinistra solo se il contenuto supera l'altezza visibile."""
        try:
            canvas = self.left_scroll._parent_canvas
            bbox = canvas.bbox("all")
            if not bbox:
                return
            content_h = bbox[3] - bbox[1]
            visible_h = canvas.winfo_height()
            if content_h <= visible_h + 4:
                canvas.yview_moveto(0.0)
                return
            canvas.yview_scroll(direction * 2, "units")
        except Exception:
            pass

    # ── Pannello Destro: Dashboard Telemetria & Canzoniere Interattivo ───────

    def _build_right_studio_panel(self):
        right_container = ctk.CTkFrame(
            self.top_pane,
            fg_color=self.BG_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        right_container.grid_rowconfigure(0, weight=0)  # Telemetria Musicale (5 Card)
        right_container.grid_rowconfigure(1, weight=1)  # Canzoniere & PDF Viewer
        right_container.grid_columnconfigure(0, weight=1)
        self.top_pane.add(right_container, minsize=480, stretch="always")

        # ── 1. DASHBOARD TELEMETRIA MUSICALE (5 CARD RESPONSIVE) ─────────────
        metrics_frame = ctk.CTkFrame(right_container, fg_color="transparent")
        metrics_frame.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 2))
        for col_idx in range(5):
            metrics_frame.grid_columnconfigure(col_idx, weight=1, uniform="metric_col")

        self.metric_bpm_val, self.metric_bpm_sub = self._create_metric_card(
            metrics_frame, 0, "🥁 BPM & METRICA", "—", "In attesa brano"
        )
        self.metric_key_val, self.metric_key_sub = self._create_metric_card(
            metrics_frame, 1, "🎹 TONALITÀ", "—", "Krumhansl-Kessler"
        )
        self.metric_chords_val, self.metric_chords_sub = self._create_metric_card(
            metrics_frame, 2, "🎸 ACCORDI", "—", "Vocabolario BTC 170+"
        )
        self.metric_lyrics_val, self.metric_lyrics_sub = self._create_metric_card(
            metrics_frame, 3, "🎤 TESTO & LINGUA", "—", "LRCLIB + ASR Ibrido"
        )
        self.metric_perf_val, self.metric_perf_sub = self._create_metric_card(
            metrics_frame, 4, "⚡ PRESTAZIONI", "—", config.HW_PROFILE.accelerator.value.upper()
        )

        # ── 2. CONTENITORE UNIFICATO CANZONIERE + PDF (SENZA SPAZI VUOTI) ────
        viewer_card = ctk.CTkFrame(
            right_container,
            fg_color=self.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        viewer_card.grid(row=1, column=0, sticky="nsew", padx=8, pady=(2, 6))
        viewer_card.grid_rowconfigure(0, weight=0)  # Barra unica superiore (Tab + Strumenti)
        viewer_card.grid_rowconfigure(1, weight=1)  # Contenuto (Sheet o PDF)
        viewer_card.grid_columnconfigure(0, weight=1)

        # Barra superiore unificata: Selettore Vista a sinistra | Stato al centro | Azioni a destra
        sheet_toolbar = ctk.CTkFrame(viewer_card, fg_color="#161616", corner_radius=6)
        sheet_toolbar.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))

        self.view_mode_seg = ctk.CTkSegmentedButton(
            sheet_toolbar,
            values=["🎵 Sheet Viewer", "📄 PDF View"],
            selected_color=self.accent_color,
            selected_hover_color=self.btn_hover_color,
            unselected_color="#242424",
            unselected_hover_color="#343434",
            text_color="#000000",
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28,
            command=self._on_view_mode_switched,
        )
        self.view_mode_seg.set("🎵 Sheet Viewer")
        self.view_mode_seg.pack(side="left", padx=(6, 10), pady=4)

        self._sheet_info_lbl = ctk.CTkLabel(
            sheet_toolbar,
            text="Seleziona un brano e premi 'AVVIA PROCESSO'",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#999999",
        )
        self._sheet_info_lbl.pack(side="left", padx=4, pady=4)

        # Controlli rapidi a destra nella toolbar unificata
        ctk.CTkButton(
            sheet_toolbar,
            text="⎘ Copia",
            width=72,
            height=26,
            fg_color="#282828",
            hover_color="#3A3A3A",
            text_color="#FFFFFF",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._copy_sheet_to_clipboard,
        ).pack(side="right", padx=(4, 6), pady=4)

        ctk.CTkButton(
            sheet_toolbar,
            text="A+",
            width=32,
            height=26,
            fg_color="#282828",
            hover_color="#3A3A3A",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._change_sheet_font_size(1),
        ).pack(side="right", padx=2, pady=4)

        ctk.CTkButton(
            sheet_toolbar,
            text="A-",
            width=32,
            height=26,
            fg_color="#282828",
            hover_color="#3A3A3A",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._change_sheet_font_size(-1),
        ).pack(side="right", padx=2, pady=4)

        self.quick_chord_toggle_btn = ctk.CTkButton(
            sheet_toolbar,
            text="🎸 Completi ⇄ Semplificati",
            height=26,
            fg_color="#282828",
            hover_color="#3A3A3A",
            text_color=self.accent_color,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._toggle_chord_mode_quick,
        )
        self.quick_chord_toggle_btn.pack(side="right", padx=4, pady=4)
        ToolTip(
            self.quick_chord_toggle_btn,
            "Commuta istantaneamente (<0.5s) tra accordi Completi (7, maj7, sus4, /basso) "
            "e accordi Semplificati (triadi base).",
        )

        # Textbox Monospace per il Canzoniere (Vista 1)
        self.sheet_textbox = ctk.CTkTextbox(
            viewer_card,
            fg_color="#0D0D0D",
            text_color="#F2F2F2",
            font=ctk.CTkFont(family=self.font_mono, size=self._sheet_font_size),
            border_width=1,
            border_color="#2A2A2A",
            corner_radius=6,
            wrap="none",
        )
        self.sheet_textbox.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._configure_sheet_tags()
        self._show_welcome_sheet_placeholder()

        # Frame Anteprima PDF (Vista 2, nascosto inizialmente)
        self._pdf_view_frame = ctk.CTkFrame(viewer_card, fg_color="#0D0D0D", corner_radius=6)
        self._pdf_view_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._pdf_view_frame.grid_rowconfigure(0, weight=1)
        self._pdf_view_frame.grid_columnconfigure(0, weight=1)
        self._pdf_view_frame.grid_remove()

        ctk.CTkLabel(
            self._pdf_view_frame,
            text="📄  L'anteprima grafica del PDF apparirà qui al termine dell'elaborazione.",
            font=ctk.CTkFont(size=12),
            text_color="#666666",
        ).grid(row=0, column=0)

    def _on_view_mode_switched(self, value: str):
        if "PDF" in value:
            self.sheet_textbox.grid_remove()
            self._pdf_view_frame.grid()
        else:
            self._pdf_view_frame.grid_remove()
            self.sheet_textbox.grid()

    def _create_metric_card(
        self, parent, col: int, title: str, initial_val: str, initial_sub: str
    ) -> tuple[ctk.CTkLabel, ctk.CTkLabel]:
        card = ctk.CTkFrame(
            parent,
            fg_color=self.BG_CARD,
            corner_radius=7,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        card.grid(row=0, column=col, sticky="nsew", padx=2, pady=0)

        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#888888",
        ).pack(anchor="w", padx=9, pady=(5, 0))

        val_lbl = ctk.CTkLabel(
            card,
            text=initial_val,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.accent_color,
            anchor="w",
        )
        val_lbl.pack(fill="x", padx=9, pady=(0, 0))

        sub_lbl = ctk.CTkLabel(
            card,
            text=initial_sub,
            font=ctk.CTkFont(size=10),
            text_color="#AAAAAA",
            anchor="w",
        )
        sub_lbl.pack(fill="x", padx=9, pady=(0, 5))
        return val_lbl, sub_lbl

    # ── Bottom Dock: Stepper 5 Fasi + Progress Bar + Console Log ─────────────

    def _build_bottom_pipeline_dock(self):
        bottom_dock = ctk.CTkFrame(
            self.main_pane,
            fg_color=self.BG_PANEL,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER_COLOR,
        )
        bottom_dock.grid_rowconfigure(0, weight=0)  # Stepper 5 fasi + Progress Bar
        bottom_dock.grid_rowconfigure(1, weight=1)  # Console Log espandibile
        bottom_dock.grid_columnconfigure(0, weight=1)
        self.main_pane.add(bottom_dock, minsize=135, stretch="never")

        # ── 1. STEPPER VISUALE 5 FASI + BARRA DI PROGRESSO ───────────────────
        prog_card = ctk.CTkFrame(bottom_dock, fg_color=self.BG_CARD, corner_radius=7)
        prog_card.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 4))
        prog_card.grid_columnconfigure(0, weight=1)

        # Riga Stepper a 5 pillole
        stepper_row = ctk.CTkFrame(prog_card, fg_color="transparent")
        stepper_row.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 3))
        for i in range(5):
            stepper_row.grid_columnconfigure(i, weight=1, uniform="step_col")

        step_defs = [
            ("demucs", "① Separazione 6-Stem"),
            ("librosa", "② Beat & Accordi BTC"),
            ("whisper", "③ Testo (LRCLIB / ASR)"),
            ("aligner", "④ Allineamento Sillabe"),
            ("structure", "⑤ Struttura & PDF"),
        ]
        self._step_badges: dict[str, ctk.CTkLabel] = {}
        for idx, (key, text) in enumerate(step_defs):
            badge = ctk.CTkLabel(
                stepper_row,
                text=text,
                fg_color="#161616",
                text_color="#777777",
                corner_radius=5,
                height=22,
                font=ctk.CTkFont(size=11, weight="bold"),
            )
            badge.grid(row=0, column=idx, sticky="ew", padx=2)
            self._step_badges[key] = badge

        # Riga Testo Progresso + Barra
        prog_info_row = ctk.CTkFrame(prog_card, fg_color="transparent")
        prog_info_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(1, 1))
        prog_info_row.grid_columnconfigure(0, weight=1)

        self.progress_lbl = ctk.CTkLabel(
            prog_info_row,
            text="Pronto — Trascina un file audio o clicca 'Sfoglia File Audio' per iniziare",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#AAAAAA",
            anchor="w",
        )
        self.progress_lbl.grid(row=0, column=0, sticky="w")

        self.progress_bar = ctk.CTkProgressBar(
            prog_card,
            progress_color=self.accent_color,
            fg_color="#141414",
            height=8,
            corner_radius=4,
        )
        self.progress_bar.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 6))
        self.progress_bar.set(0.0)

        # ── 2. CONSOLE LOG TECNICO ───────────────────────────────────────────
        log_frame = ctk.CTkFrame(bottom_dock, fg_color="transparent")
        log_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 6))
        log_frame.grid_rowconfigure(1, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        log_hdr = ctk.CTkFrame(log_frame, fg_color="transparent")
        log_hdr.grid(row=0, column=0, sticky="ew", pady=(0, 2))

        ctk.CTkLabel(
            log_hdr,
            text="▸  REGISTRO EVENTI IN TEMPO REALE",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#888888",
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            log_hdr,
            text="Pulisci Log",
            width=75,
            height=20,
            fg_color="#242424",
            hover_color="#343434",
            text_color="#AAAAAA",
            font=ctk.CTkFont(size=10),
            command=self._clear_log_textbox,
        ).pack(side="right", padx=4)

        self.textbox = ctk.CTkTextbox(
            log_frame,
            fg_color="#0D0D0D",
            text_color="#CFCFCF",
            font=ctk.CTkFont(family=self.font_mono, size=11),
            border_width=1,
            border_color="#262626",
            corner_radius=6,
            state="disabled",
        )
        self.textbox.grid(row=1, column=0, sticky="nsew")

    # =========================================================================
    # HELPER INTERATTIVI SHEET VIEWER & TELEMETRIA
    # =========================================================================

    def _configure_sheet_tags(self):
        inner = self.sheet_textbox._textbox
        inner.tag_configure(
            "header_tag",
            foreground=self.accent_color,
            font=(self.font_mono, self._sheet_font_size + 2, "bold"),
        )
        inner.tag_configure(
            "chord_tag",
            foreground="#FF6B6B",
            font=(self.font_mono, self._sheet_font_size, "bold"),
        )
        inner.tag_configure(
            "meta_tag",
            foreground="#888888",
            font=(self.font_mono, max(9, self._sheet_font_size - 1), "italic"),
        )

    def _show_welcome_sheet_placeholder(self):
        welcome = (
            "# 🎸 Benvenuto in GhePensAI v2.0 Studio\n"
            "**Motore Armonico:** BTC 170+ Accordi + Beat This! | **Motore Testo:** LRCLIB 100% + ASR Ibrido\n\n"
            "---\n\n"
            "## Come funziona in 3 passaggi\n"
            "*(Trascina i divisori grigi tra i pannelli per regolare liberamente le proporzioni!)*\n\n"
            "Am                         F                     C                 G\n"
            "1. Trascina un file audio (.flac, .mp3, .wav) nel riquadro in alto a sinistra\n\n"
            "Dm7                        Am                    Fmaj7             E7\n"
            "2. Scegli se vuoi Accordi Completi (7, maj7, sus4) o Semplificati (Triadi base)\n\n"
            "Am                         F                     C         G       Am\n"
            "3. Premi 'AVVIA PROCESSO': il canzoniere e il PDF appariranno qui in automatico!\n"
        )
        self._populate_sheet_viewer(welcome, is_placeholder=True)

    def _change_sheet_font_size(self, delta: int):
        new_size = max(10, min(22, self._sheet_font_size + delta))
        if new_size == self._sheet_font_size:
            return
        self._sheet_font_size = new_size
        self.sheet_textbox.configure(
            font=ctk.CTkFont(family=self.font_mono, size=self._sheet_font_size)
        )
        self._configure_sheet_tags()
        if self._last_markdown:
            self._populate_sheet_viewer(self._last_markdown)

    def _copy_sheet_to_clipboard(self):
        text = self.sheet_textbox.get("1.0", "end").strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._sheet_info_lbl.configure(
            text="✓ Canzoniere copiato negli appunti!", text_color="#4CAF50"
        )

    def _clear_log_textbox(self):
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.configure(state="disabled")

    def _open_last_pdf(self):
        if self._last_pdf_path and self._last_pdf_path.exists():
            self._open_pdf_external(self._last_pdf_path)

    def _open_last_md(self):
        if self._last_output_path and self._last_output_path.exists():
            from ghepensai.utils import open_file_in_default_app
            open_file_in_default_app(self._last_output_path)

    def _toggle_chord_mode_quick(self):
        curr = self.chord_mode_menu.get()
        if "SEMPLIFICATI" in curr.upper():
            new_val = "COMPLETI (7, maj7, sus4, /basso)"
        else:
            new_val = "SEMPLIFICATI (Triadi base)"
        self.chord_mode_menu.set(new_val)
        self._on_chord_mode_changed(new_val)

    def _on_chord_mode_changed(self, value: str):
        self._save_settings()
        # Se abbiamo già elaborato un brano in sessione, ri-renderizza istantaneamente (<0.5s)!
        if (
            self._last_chroma_result is not None
            and self._last_bpm_result is not None
            and self._last_transcript is not None
            and self.selected_audio_path is not None
        ):
            self._recompute_chords_instant()

    def _recompute_chords_instant(self):
        """Ricalcola la timeline accordi con il nuovo vocabolario (Full/Simplified) in <0.5s."""
        try:
            t0 = time.perf_counter()
            from ghepensai.chord_detector.chord_recognizer import recognize_chords
            from ghepensai.aggregator.aligner import ChordTextAligner
            from ghepensai.aggregator.structure import StructureDetector, StructureConfig
            from ghepensai.aggregator.renderer import MarkdownRenderer
            from ghepensai.aggregator.pdf_renderer import PDFRenderer

            chord_mode_str = self.chord_mode_menu.get()
            chord_vocab_mode = (
                "simplified" if "SEMPLIFICATI" in chord_mode_str.upper() else "full"
            )
            config.CHORD_VOCAB_MODE = chord_vocab_mode

            chord_tl = recognize_chords(
                self._last_chroma_result,
                bpm=self._last_bpm_result.bpm,
                beat_times=self._last_bpm_result.beat_times,
                downbeat_times=self._last_bpm_result.downbeat_times,
                vocab_mode=chord_vocab_mode,
            )
            self._last_chord_timeline = chord_tl

            aligned_lines = ChordTextAligner().align(
                chord_tl,
                self._last_transcript,
                beat_times=list(self._last_bpm_result.beat_times),
            )
            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=chord_tl,
                bpm=self._last_bpm_result.bpm,
                title=self.selected_audio_path.stem.replace("_", " ").title(),
                duration_seconds=self._last_audio_dur,
                source_audio=str(self.selected_audio_path),
                language=self._last_transcript.language or "it",
            )
            markdown = MarkdownRenderer().render(song_sheet)

            if self._last_output_path is not None:
                pdf_path = self._last_output_path.with_suffix(".pdf")
                self._last_output_path.write_text(markdown, encoding="utf-8")
                PDFRenderer().render(song_sheet, pdf_path)
                self._populate_pdf_preview(pdf_path)

            self._populate_sheet_viewer(markdown)
            self._update_telemetry_cards(
                bpm_result=self._last_bpm_result,
                chord_timeline=chord_tl,
                transcript=self._last_transcript,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"⚡ Modalità accordi commutata a {chord_vocab_mode.upper()} in {elapsed_ms:.0f} ms!"
            )
        except Exception as exc:
            logger.warning("Errore nel cambio rapido modalità accordi: %s", exc)

    def _update_telemetry_cards(
        self,
        bpm_result=None,
        chord_timeline=None,
        transcript=None,
        elapsed_total: Optional[float] = None,
        audio_dur: Optional[float] = None,
    ):
        """Aggiorna le 5 card della Dashboard Telemetria Musicale."""
        if bpm_result is not None:
            db = getattr(bpm_result, "downbeat_times", None)
            n_bars = len(db) if db is not None else 0
            self.metric_bpm_val.configure(text=f"{bpm_result.bpm:.0f} BPM")
            self.metric_bpm_sub.configure(
                text=f"{n_bars} battute (Beat This!)" if n_bars else "4/4 Beat Grid"
            )

        if chord_timeline is not None:
            key_str = chord_timeline.estimated_key or "?"
            self.metric_key_val.configure(text=key_str)
            unique_chords = list(
                dict.fromkeys(
                    e.chord_label
                    for e in chord_timeline.events
                    if e.chord_label and e.chord_label != "N"
                )
            )
            self.metric_key_sub.configure(text=f"{len(chord_timeline.events)} cambi totali")
            self.metric_chords_val.configure(text=f"{len(unique_chords)} accordi")
            preview_c = ", ".join(unique_chords[:6])
            if len(unique_chords) > 6:
                preview_c += "…"
            self.metric_chords_sub.configure(text=preview_c or "Nessun accordo")

        if transcript is not None:
            n_words = len(transcript.words)
            src = getattr(transcript, "lyrics_source", "asr").upper()
            lang_code = (transcript.language or "it").upper()
            badge_src = "LRCLIB 100%" if "LRCLIB" in src else ("CUSTOM 100%" if "MANUAL" in src or "LOCAL" in src else "ASR AI")
            self.metric_lyrics_val.configure(text=f"{badge_src} ({lang_code})")
            self.metric_lyrics_sub.configure(text=f"{n_words} parole sincronizzate")

        if elapsed_total is not None and audio_dur and audio_dur > 0:
            rtf = elapsed_total / audio_dur
            self.metric_perf_val.configure(text=f"RTF {rtf:.2f}x")
            self.metric_perf_sub.configure(text=f"Completato in {elapsed_total:.1f}s")

    def _update_stepper_visuals(self, active_phase: Optional[str] = None, completed: set[str] | None = None):
        """Aggiorna i colori dei 5 badge dello Stepper in base alla fase attiva/completata."""
        if not hasattr(self, "_step_badges"):
            return
        completed = completed or set()
        for key, badge in self._step_badges.items():
            if key in completed:
                badge.configure(fg_color="#142818", text_color="#4CAF50")
            elif key == active_phase:
                badge.configure(fg_color=self.accent_color, text_color="#000000")
            else:
                badge.configure(fg_color="#161616", text_color="#777777")

    # =========================================================================
    # LOGGING, PARAMETRI E IMPOSTAZIONI
    # =========================================================================

    def _setup_logging_redirect(self):
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        sys.stdout = StdoutRedirector(self.log_queue)  # type: ignore[assignment]
        sys.stderr = StdoutRedirector(self.log_queue)  # type: ignore[assignment]

        root_logger = logging.getLogger()
        self.queue_handler = QueueLoggerHandler(self.log_queue)
        self.queue_handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
        )
        root_logger.addHandler(self.queue_handler)

    def __del__(self):
        if hasattr(self, "original_stdout"):
            sys.stdout = self.original_stdout
        if hasattr(self, "original_stderr"):
            sys.stderr = self.original_stderr

    def _on_smooth_changed(self, value: float):
        val = int(value)
        if val % 2 == 0:
            val = max(1, val - 1)
        self.smooth_slider.set(val)
        self.smooth_val_lbl.configure(text=str(val))
        self._save_settings()

    def _on_snap_changed(self, value: float):
        val = int(value)
        self.snap_slider.set(val)
        self.snap_val_lbl.configure(text=f"{val} ms")
        self._save_settings()

    def _on_unlock_toggle(self):
        """Abilita o disabilita i controlli tecnici in base allo switch 'Personalizza'."""
        if self.unlock_switch.get() == 1:
            self._set_widgets_state("normal")
            if not self.llm_connected:
                self.llm_switch.configure(state="disabled")
        else:
            self._set_widgets_state("disabled")
            self.lang_menu.set("AUTO-DETECTION")
            self.smooth_slider.set(11)
            self.smooth_val_lbl.configure(text="11")
            self.snap_slider.set(150)
            self.snap_val_lbl.configure(text="150 ms")
            self.vad_switch.select()
            if self.llm_connected:
                self.llm_switch.select()
            else:
                self.llm_switch.deselect()
        self._save_settings()

    def _set_widgets_state(self, state: str):
        """Imposta lo stato dei widget tecnici esperti (compatibile con test_gui.py)."""
        self.lang_menu.configure(state=state)
        self.smooth_slider.configure(state=state)
        self.snap_slider.configure(state=state)
        self.llm_switch.configure(state=state)
        self.vad_switch.configure(state=state)

    def _on_llm_switch_clicked(self):
        if not self.llm_connected and self.llm_switch.get() == 1:
            self.llm_switch.deselect()
            messagebox.showwarning(
                "LM Studio Offline",
                "Non è stata rilevata alcuna istanza di LM Studio attiva su localhost:1234.",
            )
        self._save_settings()

    def _check_llm_connection_loop(self):
        import urllib.request

        base_url = config.LM_STUDIO_BASE_URL.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        url = f"{base_url}/v1/models"

        while True:
            connected = False
            status_text = "LM Studio: offline"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Authorization": f"Bearer {config.LM_STUDIO_API_KEY}"},
                )
                with urllib.request.urlopen(req, timeout=1.5) as response:
                    if response.status == 200:
                        data = json.loads(response.read().decode())
                        if data and "data" in data and len(data["data"]) > 0:
                            model_name = data["data"][0]["id"]
                            connected = True
                            status_text = f"LM Studio: {model_name[:22]}"
                        else:
                            status_text = "LM Studio: nessun modello"
            except Exception:
                pass

            try:
                self.after(0, lambda c=connected, t=status_text: self._update_llm_status(c, t))
            except (RuntimeError, tk.TclError):
                break
            time.sleep(3.0)

    def _update_llm_status(self, connected: bool, text: str):
        if (
            hasattr(self, "llm_connected")
            and self.llm_connected == connected
            and self.llm_status_lbl.cget("text") == text
        ):
            return

        self.llm_connected = connected
        self.llm_status_lbl.configure(text=text)

        if connected:
            self.llm_status_lbl.configure(fg_color="#142618", text_color="#4CAF50")
            if self.unlock_switch.get() == 1:
                self.llm_switch.configure(state="normal")
            self.llm_switch.select()
        else:
            self.llm_status_lbl.configure(fg_color="#241616", text_color="#F44336")
            self.llm_switch.deselect()
            self.llm_switch.configure(state="disabled")

    def _load_settings(self):
        settings_file = config.CACHE_DIR / "gui_settings.json"
        self.last_input_dir = str(Path.home())
        default_dest = str(Path.cwd())

        if settings_file.exists():
            try:
                data = json.loads(settings_file.read_text(encoding="utf-8"))
                self.last_input_dir = data.get("last_input_dir", str(Path.home()))
                dest_dir = data.get("last_output_dir", default_dest)
                self.dest_entry.delete(0, "end")
                self.dest_entry.insert(0, dest_dir)

                unlock_val = data.get("unlock_params", 0)
                if unlock_val == 1:
                    self.unlock_switch.select()
                    self._set_widgets_state("normal")
                else:
                    self.unlock_switch.deselect()
                    self._set_widgets_state("disabled")

                self.lang_menu.set(data.get("lang", "AUTO-DETECTION"))
                self.chord_mode_menu.set(
                    data.get("chord_mode", "COMPLETI (7, maj7, sus4, /basso)")
                )

                smooth = data.get("smooth_window", 11)
                self.smooth_slider.set(smooth)
                self.smooth_val_lbl.configure(text=str(smooth))

                snap = data.get("snap_tolerance", 150)
                self.snap_slider.set(snap)
                self.snap_val_lbl.configure(text=f"{snap} ms")

                if data.get("vad_filter", 1) == 1:
                    self.vad_switch.select()
                else:
                    self.vad_switch.deselect()

                if data.get("lrclib_enabled", 1) == 1:
                    self.lrclib_switch.select()
                else:
                    self.lrclib_switch.deselect()

                if data.get("llm_refiner", 1) == 1:
                    self.llm_switch.select()
                else:
                    self.llm_switch.deselect()
            except Exception as e:
                logger.warning("Impossibile caricare le impostazioni salvate: %s", e)
        else:
            self.dest_entry.delete(0, "end")
            self.dest_entry.insert(0, default_dest)

    def _save_settings(self):
        settings_file = config.CACHE_DIR / "gui_settings.json"
        data = {
            "last_input_dir": self.last_input_dir,
            "last_output_dir": self.dest_entry.get().strip(),
            "unlock_params": self.unlock_switch.get(),
            "lang": self.lang_menu.get(),
            "chord_mode": self.chord_mode_menu.get(),
            "smooth_window": int(self.smooth_slider.get()),
            "snap_tolerance": int(self.snap_slider.get()),
            "llm_refiner": self.llm_switch.get(),
            "vad_filter": self.vad_switch.get(),
            "lrclib_enabled": self.lrclib_switch.get(),
        }
        try:
            config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            settings_file.write_text(
                json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as e:
            logger.warning("Impossibile salvare le impostazioni: %s", e)

    def _on_close(self):
        self._save_settings()
        self.destroy()

    def _browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Seleziona file audio",
            initialdir=self.last_input_dir,
            filetypes=[("File audio", "*.mp3 *.wav *.flac *.ogg *.m4a")],
        )
        if file_path:
            self._set_input_file(Path(file_path))

    def _browse_directory(self):
        dir_path = filedialog.askdirectory(
            title="Seleziona cartella di destinazione",
            initialdir=self.dest_entry.get() or str(Path.cwd()),
        )
        if dir_path:
            self.dest_entry.delete(0, "end")
            self.dest_entry.insert(0, str(Path(dir_path).resolve()))
            self._save_settings()

    def _on_file_drop(self, event):
        file_path = event.data
        if not file_path:
            return
        if file_path.startswith("{") and file_path.endswith("}"):
            file_path = file_path[1:-1]
        path = Path(file_path).resolve()
        if path.suffix.lower() in [".mp3", ".wav", ".flac", ".ogg", ".m4a"]:
            self._set_input_file(path)
        else:
            messagebox.showerror(
                "Formato non supportato",
                f"Il file trascinato non è un formato audio valido:\n{path.suffix}",
            )

    def _set_input_file(self, path: Path):
        self.selected_audio_path = path
        self.last_input_dir = str(path.parent)
        self.custom_lyrics_override = None
        size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0
        self.dnd_label.configure(
            text=f"✓ {path.name}\n({path.suffix.upper().lstrip('.')} · {size_mb:.1f} MB)",
            text_color="#4CAF50",
        )
        self.out_name_entry.delete(0, "end")
        self.out_name_entry.insert(0, path.stem)
        self.progress_lbl.configure(
            text=f"Traccia pronta: {path.name} — Premi 'AVVIA PROCESSO'",
            text_color=self.accent_color,
        )
        self._save_settings()

        # Se esiste già un canzoniere generato per questo brano, mostralo subito in anteprima
        try:
            dest_dir = Path(self.dest_entry.get().strip() or str(Path.cwd()))
            existing_md = dest_dir / f"{path.stem}.md"
            existing_pdf = dest_dir / f"{path.stem}.pdf"
            if existing_md.exists():
                self._last_output_path = existing_md
                self._populate_sheet_viewer(existing_md.read_text(encoding="utf-8"))
                self.open_md_quick_btn.configure(state="normal", text_color="#FFFFFF")
            if existing_pdf.exists():
                self._last_pdf_path = existing_pdf
                self._populate_pdf_preview(existing_pdf)
                self.open_pdf_quick_btn.configure(state="normal", text_color=self.accent_color)
        except Exception:
            pass

    def _poll_log_queue(self):
        try:
            while True:
                log_msg = self.log_queue.get_nowait()
                self.textbox.configure(state="normal")
                self.textbox.insert("end", log_msg)
                self.textbox.see("end")
                self.textbox.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(80, self._poll_log_queue)

    # =========================================================================
    # ESECUZIONE PIPELINE & BARRA DI PROGRESSO CALIBRATA
    # =========================================================================

    def _start_pipeline(self):
        if not self.selected_audio_path:
            messagebox.showerror(
                "Nessun file audio",
                "Trascina un file audio o clicca 'Sfoglia File Audio' prima di avviare.",
            )
            return

        out_name = self.out_name_entry.get().strip()
        if not out_name:
            messagebox.showerror(
                "Nome mancante", "Inserisci un nome per il canzoniere di output."
            )
            return

        dest_dir_str = self.dest_entry.get().strip()
        if not dest_dir_str:
            messagebox.showerror(
                "Cartella mancante", "Seleziona una cartella di salvataggio valida."
            )
            return

        dest_dir = Path(dest_dir_str)
        output_path = dest_dir / f"{out_name}.md"
        pdf_path = dest_dir / f"{out_name}.pdf"

        self._save_settings()

        self.start_btn.configure(state="disabled", text="⏳ ELABORAZIONE IN CORSO...")
        self.textbox.configure(state="normal")
        self.textbox.insert("end", f"\n─── Avvio Pipeline GhePensAI {config.VERSION} ───\n")
        self.textbox.configure(state="disabled")

        lang_val = self.lang_menu.get()
        lang = None if lang_val == "AUTO-DETECTION" else lang_val.lower()

        smooth_window = int(self.smooth_slider.get())
        snap_tolerance = int(self.snap_slider.get())

        use_llm = self.llm_switch.get() == 1 and self.llm_connected
        use_vad = self.vad_switch.get() == 1
        use_lrclib = self.lrclib_switch.get() == 1
        chord_mode_str = self.chord_mode_menu.get()
        chord_vocab_mode = (
            "simplified" if "SEMPLIFICATI" in chord_mode_str.upper() else "full"
        )

        # Reset stato progresso e stepper
        self.progress_active = True
        self.current_phase = "init"
        self._completed_steps_ui: set[str] = set()
        self._update_stepper_visuals(active_phase="demucs", completed=set())
        self.pipeline_start_time = time.perf_counter()
        self.phase_start_time = self.pipeline_start_time

        self._initialize_expected_durations(180.0, use_llm)
        self.after(100, self._tick_progress)

        self.running_thread = threading.Thread(
            target=self._run_pipeline_thread,
            args=(
                self.selected_audio_path,
                output_path,
                pdf_path,
                lang,
                smooth_window,
                snap_tolerance,
                use_llm,
                use_vad,
                chord_vocab_mode,
                use_lrclib,
                self.custom_lyrics_override,
            ),
            daemon=True,
        )
        self.running_thread.start()

    def _initialize_expected_durations(self, duration: float, use_llm: bool):
        """Inizializza le durate stimate per ciascuna fase (v1.6.0+)."""
        self.expected_durations = {
            "init": 0.5,
            "demucs": 0.163 * duration,
            "librosa": 0.199 * duration,
            "whisper": 0.148 * duration,
            "aligner": 0.006 * duration,
            "structure": 0.157 * duration,
        }
        self.phase_weights = {
            "demucs": 0.163 * duration,
            "librosa": 0.199 * duration,
            "whisper": 0.148 * duration,
            "aligner": 0.006 * duration,
            "structure": 0.157 * duration if use_llm else 0.05 * duration,
        }
        self._recalculate_phase_ranges()

    def _recalculate_phase_ranges(self):
        """Calcola dinamicamente i range percentuali (start, end) della barra di progresso."""
        total_w = sum(self.phase_weights.values())
        if total_w == 0:
            self.phase_ranges = {
                "init": (0.0, 0.0),
                "demucs": (0.0, 1.0),
                "librosa": (0.0, 1.0),
                "whisper": (0.0, 1.0),
                "aligner": (0.0, 1.0),
                "structure": (0.0, 1.0),
            }
            return

        ranges = {"init": (0.0, 0.0)}
        current_val = 0.0
        for k in ["demucs", "librosa", "whisper", "aligner", "structure"]:
            w = self.phase_weights.get(k, 0.0)
            p_start = current_val
            p_end = current_val + (w / total_w)
            ranges[k] = (p_start, p_end)
            current_val = p_end

        self.phase_ranges = ranges

    def _on_phase_completed(self, completed_phase: str):
        """Notifica il completamento di una fase e aggiorna Stepper e Progress Bar."""
        if not self.progress_active:
            return

        if not hasattr(self, "_completed_steps_ui"):
            self._completed_steps_ui = set()
        if completed_phase != "init":
            self._completed_steps_ui.add(completed_phase)

        phases_keys = ["init", "demucs", "librosa", "whisper", "aligner", "structure"]

        if completed_phase in ("librosa", "whisper"):
            if not hasattr(self, "completed_parallel_phases"):
                self.completed_parallel_phases = set()
            self.completed_parallel_phases.add(completed_phase)

            if len(self.completed_parallel_phases) < 2:
                _, p_end = self.phase_ranges.get(completed_phase, (0.0, 1.0))
                if p_end > self.progress_bar.get():
                    self.progress_bar.set(p_end)
                self.current_phase = "whisper" if completed_phase == "librosa" else "librosa"
                self.phase_start_time = time.perf_counter()
                self._update_stepper_visuals(
                    active_phase=self.current_phase, completed=self._completed_steps_ui
                )
                return
            else:
                completed_phase = "whisper"

        try:
            curr_idx = phases_keys.index(completed_phase)
            next_idx = curr_idx + 1
        except ValueError:
            return

        elapsed_phase = time.perf_counter() - self.phase_start_time
        if completed_phase != "init" and elapsed_phase < 1.5:
            self.phase_weights[completed_phase] = 0.0
            self.expected_durations[completed_phase] = 0.0
            self._recalculate_phase_ranges()

        _, p_end = self.phase_ranges.get(completed_phase, (0.0, 1.0))
        if p_end > self.progress_bar.get():
            self.progress_bar.set(p_end)

        if next_idx >= len(phases_keys):
            self.progress_active = False
            elapsed = time.perf_counter() - self.pipeline_start_time
            self.progress_lbl.configure(
                text=f"✓ Elaborazione completata al 100% in {elapsed:.1f}s!",
                text_color="#4CAF50",
            )
            self._update_stepper_visuals(active_phase=None, completed=self._completed_steps_ui)
            return

        next_phase = phases_keys[next_idx]
        self.current_phase = next_phase
        self.phase_start_time = time.perf_counter()
        self._update_stepper_visuals(
            active_phase=next_phase, completed=self._completed_steps_ui
        )

        if completed_phase == "demucs":
            self._update_cache_size_label()

    def _tick_progress(self):
        if not self.progress_active:
            return

        now = time.perf_counter()
        elapsed_total = now - self.pipeline_start_time

        phase = self.current_phase
        p_start, p_end = self.phase_ranges.get(phase, (0.0, 1.0))
        expected_dur = self.expected_durations.get(phase, 1.0)

        elapsed_phase = now - self.phase_start_time
        ratio_in_phase = (
            min(0.95, elapsed_phase / expected_dur) if expected_dur > 0 else 0.95
        )
        ratio_global = p_start + (p_end - p_start) * ratio_in_phase

        remaining_phase = max(0.0, expected_dur - elapsed_phase)
        phases_keys = ["init", "demucs", "librosa", "whisper", "aligner", "structure"]
        try:
            current_idx = phases_keys.index(phase)
            next_phases = phases_keys[current_idx + 1 :]
        except ValueError:
            next_phases = []

        remaining_future = sum(self.expected_durations.get(k, 0.0) for k in next_phases)
        remaining_total = remaining_phase + remaining_future

        self.progress_bar.set(ratio_global)
        percentage = int(ratio_global * 100)

        self.progress_lbl.configure(
            text=(
                f"Progresso: {percentage}% — {self._get_phase_display_name(phase)}  |  "
                f"Trascorso: {elapsed_total:.1f}s  |  ETA stimato: ~{remaining_total:.0f}s"
            ),
            text_color=self.accent_color,
        )
        self.after(100, self._tick_progress)

    def _get_phase_display_name(self, phase: str) -> str:
        names = {
            "init": "Inizializzazione...",
            "demucs": "Fase 1/5: Separazione 6-stem (htdemucs_6s)",
            "librosa": "Fase 2/5: Beat This! & Accordi BTC",
            "whisper": "Fase 3/5: Trascrizione Ibrida (LRCLIB + ASR)",
            "aligner": "Fase 4/5: Allineamento Accordi-Sillabe",
            "structure": "Fase 5/5: Struttura & Generazione PDF",
        }
        return names.get(phase, phase)

    def _run_pipeline_thread(
        self,
        audio_file: Path,
        output_path: Path,
        pdf_path: Path,
        lang: Optional[str],
        smooth_window: int,
        snap_tolerance: int,
        use_llm: bool,
        use_vad: bool,
        chord_vocab_mode: str = "full",
        use_lrclib: bool = True,
        custom_lyrics: Optional[str] = None,
    ):
        try:
            t_pipeline_0 = time.perf_counter()
            config.CHORD_SMOOTH_WINDOW = smooth_window
            config.SNAP_TOLERANCE_MS = snap_tolerance
            config.CHORD_VOCAB_MODE = chord_vocab_mode

            print(f"File audio:       {audio_file.name}")
            print(f"Hardware:         {config.HW_PROFILE.short_badge}")
            print(f"Lingua:           {lang.upper() if lang else 'AUTO-DETECTION'}")
            print(
                f"Accordi BTC:      {chord_vocab_mode.upper()} (Smooth={smooth_window}, Snap={snap_tolerance}ms)"
            )
            print(
                f"Motore Testo:     {'Custom Override' if custom_lyrics else ('Ibrido (LRCLIB + ASR)' if use_lrclib else 'Solo ASR Offline')}"
            )
            print("-" * 54)

            # Fase 1 — Separazione
            print(f"[1/5] Separazione audio ({config.DEMUCS_MODEL})...")
            from ghepensai.separator.audio_io import load_audio
            from ghepensai.separator.demucs_adapter import DemucsAdapter

            t0 = time.perf_counter()
            audio_info = load_audio(audio_file)
            audio_dur = audio_info.duration_seconds

            self.after(0, lambda: self._initialize_expected_durations(audio_dur, use_llm))
            self.after(0, lambda: self._on_phase_completed("init"))

            separated = DemucsAdapter().separate(audio_info)
            print(f"✓ Separazione completata in {time.perf_counter() - t0:.1f}s")
            self.after(0, lambda: self._on_phase_completed("demucs"))

            # Fasi 2 + 3 in Parallelo
            from ghepensai.chord_detector.bpm import BPMAnalyzer
            from ghepensai.chord_detector.chroma import ChromaExtractor
            from ghepensai.chord_detector.chord_recognizer import recognize_chords
            from ghepensai.transcriber.qwen_asr_adapter import transcribe_hybrid

            _phase2_result: dict = {}
            _phase3_result: dict = {}
            _phase_errors: list = []

            def _run_phase2() -> None:
                print("[2/5] Analisi BPM, Downbeat ed estrazione accordi BTC...")
                t_start = time.perf_counter()
                bpm_r = BPMAnalyzer().analyze(separated)
                chroma_r = ChromaExtractor().extract(separated)
                chord_tl = recognize_chords(
                    chroma_r,
                    bpm=bpm_r.bpm,
                    beat_times=bpm_r.beat_times,
                    downbeat_times=bpm_r.downbeat_times,
                    vocab_mode=chord_vocab_mode,
                )
                elapsed = time.perf_counter() - t_start
                print(
                    f"✓ BPM: {bpm_r.bpm:.0f}  Tonalita': {chord_tl.estimated_key or '?'}  "
                    f"Battute: {len(bpm_r.downbeat_times)} ({elapsed:.1f}s)"
                )
                _phase2_result["bpm_result"] = bpm_r
                _phase2_result["chroma_result"] = chroma_r
                _phase2_result["chord_timeline"] = chord_tl
                self.after(
                    0,
                    lambda: self._update_telemetry_cards(
                        bpm_result=bpm_r, chord_timeline=chord_tl
                    ),
                )
                self.after(0, lambda: self._on_phase_completed("librosa"))

            def _run_phase3() -> None:
                print("[3/5] Trascrizione vocale ibrida...")
                t_start = time.perf_counter()
                transcript_r = transcribe_hybrid(
                    vocals_path=separated.vocals_path,
                    source_audio_path=audio_file,
                    duration_seconds=audio_dur,
                    language=lang,
                    vad_filter=use_vad,
                    enable_lrclib=use_lrclib,
                    custom_lyrics=custom_lyrics,
                )
                elapsed = time.perf_counter() - t_start
                n_words = len(transcript_r.words)
                src_lbl = getattr(transcript_r, "lyrics_source", "asr").upper()
                print(
                    f"✓ Rilevate {n_words} parole [sorgente: {src_lbl}] ({elapsed:.1f}s)"
                )
                _phase3_result["transcript"] = transcript_r
                self.after(
                    0, lambda: self._update_telemetry_cards(transcript=transcript_r)
                )
                self.after(0, lambda: self._on_phase_completed("whisper"))

            self.completed_parallel_phases = set()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="ghepensai_phase"
            ) as executor:
                fut2 = executor.submit(_run_phase2)
                fut3 = executor.submit(_run_phase3)
                for fut in concurrent.futures.as_completed([fut2, fut3]):
                    if fut.cancelled():
                        continue
                    exc = fut.exception()
                    if exc is not None:
                        for other in (fut2, fut3):
                            if other is not fut:
                                other.cancel()
                        _phase_errors.append(exc)
                        break

            if _phase_errors:
                raise _phase_errors[0]

            bpm_result = _phase2_result["bpm_result"]
            chroma_result = _phase2_result["chroma_result"]
            chord_timeline = _phase2_result["chord_timeline"]
            transcript = _phase3_result["transcript"]

            # Salva riferimenti per Ri-Allineamento Istantaneo (<1s) e Switch Accordi (<0.5s)
            self._last_bpm_result = bpm_result
            self._last_chroma_result = chroma_result
            self._last_chord_timeline = chord_timeline
            self._last_transcript = transcript
            self._last_audio_dur = audio_dur
            self._last_output_path = output_path
            self._last_pdf_path = pdf_path

            # Fase 4 — Allineamento
            print("[4/5] Allineamento chord-text...")
            from ghepensai.aggregator.aligner import ChordTextAligner

            aligned_lines = ChordTextAligner().align(
                chord_timeline, transcript, beat_times=list(bpm_result.beat_times)
            )
            self.after(0, lambda: self._on_phase_completed("aligner"))

            # Fase 5 — Struttura e Rendering
            print("[5/5] Analisi struttura canzone e rendering finale...")
            from ghepensai.aggregator.structure import (
                StructureDetector,
                StructureConfig,
                LLMRefiner,
            )
            from ghepensai.aggregator.renderer import MarkdownRenderer
            from ghepensai.aggregator.pdf_renderer import PDFRenderer

            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=chord_timeline,
                bpm=bpm_result.bpm,
                title=audio_file.stem.replace("_", " ").title(),
                duration_seconds=audio_dur,
                source_audio=str(audio_file),
                language=transcript.language or "it",
            )

            markdown = MarkdownRenderer().render(song_sheet)

            if use_llm:
                print(f"Avvio LLM Refiner ({config.LM_STUDIO_BASE_URL})...")
                refiner_cfg = StructureConfig(
                    llm_enabled=True,
                    llm_base_url=config.LM_STUDIO_BASE_URL,
                    llm_api_key=config.LM_STUDIO_API_KEY,
                )
                markdown = LLMRefiner(refiner_cfg).refine(markdown, song_sheet=song_sheet)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(markdown, encoding="utf-8")
            PDFRenderer().render(song_sheet, pdf_path)

            total_elapsed = time.perf_counter() - t_pipeline_0
            print(f"✓ Canzonieri salvati: {output_path.name} & {pdf_path.name}")
            print(f"🚀 PIPELINE COMPLETATA IN {total_elapsed:.1f}s!")

            self.after(0, lambda: self._on_phase_completed("structure"))
            self.after(
                0,
                lambda: self._update_telemetry_cards(
                    bpm_result=bpm_result,
                    chord_timeline=chord_timeline,
                    transcript=transcript,
                    elapsed_total=total_elapsed,
                    audio_dur=audio_dur,
                ),
            )

            _md_snap = markdown
            _pdf_snap = pdf_path
            self.after(0, lambda: self._populate_sheet_viewer(_md_snap))
            self.after(100, lambda: self._populate_pdf_preview(_pdf_snap))
            self.after(
                0,
                lambda: (
                    self.open_pdf_quick_btn.configure(state="normal", text_color=self.accent_color),
                    self.open_md_quick_btn.configure(state="normal", text_color="#FFFFFF"),
                ),
            )

        except Exception as exc:
            logger.exception("Eccezione durante l'esecuzione della pipeline:")
            self.progress_active = False
            self.after(0, lambda: self.progress_bar.set(0.0))
            self.after(
                0,
                lambda: self.progress_lbl.configure(
                    text="✗ Errore durante l'elaborazione!", text_color="#F44336"
                ),
            )
            err_msg = str(exc)
            self.after(
                0,
                lambda: messagebox.showerror(
                    "Errore di Elaborazione",
                    f"Si è verificato un errore:\n\n{err_msg}",
                ),
            )
        finally:
            self.after(0, self._reset_start_button)

    def _reset_start_button(self):
        self.start_btn.configure(state="normal", text="AVVIA PROCESSO")

    # =========================================================================
    # GESTIONE CACHE & ICONA
    # =========================================================================

    def _get_cache_size(self) -> tuple[int, int]:
        total_bytes = 0
        songs = set()
        cache_dir = config.CACHE_DIR
        if cache_dir.exists():
            for f in cache_dir.glob("*.wav"):
                total_bytes += f.stat().st_size
                songs.add(f.name.split("_")[0])
        demucs_cache = cache_dir / "demucs"
        if demucs_cache.exists():
            for d in demucs_cache.iterdir():
                if d.is_dir():
                    songs.add(d.name.split("_")[0])
                    for f in d.rglob("*"):
                        if f.is_file():
                            total_bytes += f.stat().st_size
        return len(songs), total_bytes

    def _update_cache_size_label(self):
        try:
            n_songs, total_bytes = self._get_cache_size()
            if n_songs == 0:
                self.cache_size_lbl.configure(text="Cache: 0 MB", text_color="#666666")
            else:
                size_mb = total_bytes / (1024 * 1024)
                self.cache_size_lbl.configure(
                    text=f"Cache: {n_songs} brani ({size_mb:.0f} MB)",
                    text_color="#AAAAAA",
                )
        except Exception:
            pass

    def _clear_demucs_cache(self):
        n_songs, total_bytes = self._get_cache_size()
        if n_songs == 0:
            messagebox.showinfo("Cache già vuota", "Non ci sono file in cache da eliminare.")
            return

        size_mb = total_bytes / (1024 * 1024)
        if not messagebox.askyesno(
            "Pulisci Cache GhePensAI",
            f"Eliminare le tracce separate in cache per {n_songs} brani ({size_mb:.0f} MB)?",
        ):
            return

        try:
            demucs_cache = config.CACHE_DIR / "demucs"
            if demucs_cache.exists():
                shutil.rmtree(demucs_cache)
                demucs_cache.mkdir(parents=True, exist_ok=True)
            from ghepensai.separator.audio_io import clear_audio_cache
            clear_audio_cache(config.CACHE_DIR)
            print(f"🗑 Cache svuotata ({size_mb:.0f} MB liberati)")
            self._update_cache_size_label()
        except Exception as e:
            messagebox.showerror("Errore", f"Impossibile eliminare la cache:\n{e}")

    def _generate_g_icon(self) -> Optional[Path]:
        """Genera un'icona 'G' gialla su sfondo scuro 256x256 (PNG e ICO)."""
        icon_path = config.CACHE_DIR / "ghepensai_icon.png"
        if icon_path.exists() and icon_path.stat().st_size > 2000:
            return icon_path

        try:
            from PIL import Image, ImageDraw, ImageFont
            size = 256
            img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            draw.ellipse(
                [8, 8, size - 8, size - 8],
                fill=(26, 26, 26, 255),
                outline=(255, 211, 0, 255),
                width=12,
            )

            font = None
            candidate_fonts = [
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
                "DejaVuSans-Bold.ttf",
                "arialbd.ttf",
                "arial.ttf",
            ]
            for font_name in candidate_fonts:
                try:
                    font = ImageFont.truetype(font_name, 148)
                    break
                except OSError:
                    continue
            if font is None:
                font = ImageFont.load_default()

            text = "G"
            text_color = (255, 211, 0, 255)

            if hasattr(draw, "textbbox"):
                bbox = draw.textbbox((0, 0), text, font=font)
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                x = (size - w) / 2 - bbox[0]
                y = (size - h) / 2 - bbox[1]
            else:
                w, h = draw.textsize(text, font=font)
                x = (size - w) / 2
                y = (size - h) / 2 - 12

            draw.text((x, y), text, fill=text_color, font=font)

            icon_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(icon_path, "PNG")

            ico_path = config.CACHE_DIR / "ghepensai_icon.ico"
            img.save(ico_path, format="ICO", sizes=[(64, 64), (128, 128), (256, 256)])
            return icon_path
        except Exception as e:
            logger.warning("Impossibile generare l'icona 'G': %s", e)
            return None

    # =========================================================================
    # POPOLAMENTO SHEET VIEWER, PDF VIEW E RI-ALLINEAMENTO ISTANTANEO (<1s)
    # =========================================================================

    def _populate_sheet_viewer(self, markdown: str, is_placeholder: bool = False) -> None:
        try:
            if not is_placeholder:
                self._last_markdown = markdown

            self.sheet_textbox.configure(state="normal")
            self.sheet_textbox.delete("1.0", "end")

            inner = self.sheet_textbox._textbox
            lines = markdown.split("\n")

            _chord_line_re = re.compile(
                r"^[\s]*([A-G][#b]?(m|maj|min|sus|aug|dim|add|7|9|11|13|M7)?"
                r"(\d+)?(/[A-G][#b]?)?[\s]*)+$"
            )

            for line in lines:
                line_stripped = line.strip()
                if line_stripped.startswith("## ") or line_stripped.startswith("# "):
                    tag = "header_tag"
                elif line_stripped.startswith("---") or (
                    line_stripped.startswith("*") and line_stripped.endswith("*")
                ):
                    tag = "meta_tag"
                elif (
                    line_stripped
                    and _chord_line_re.match(line_stripped)
                    and len(line_stripped) < 160
                ):
                    tag = "chord_tag"
                else:
                    tag = None

                start_idx = inner.index("end - 1c")
                inner.insert("end", line + "\n")
                if tag:
                    end_idx = inner.index("end - 1c")
                    inner.tag_add(tag, start_idx, end_idx)

            self.sheet_textbox.configure(state="disabled")

            if not is_placeholder and hasattr(self, "_sheet_info_lbl"):
                self._sheet_info_lbl.configure(
                    text=f"✓ Canzoniere pronto ({len(lines)} righe) — Usa i pulsanti a destra per zoom, accordi o copia",
                    text_color=self.accent_color,
                )
        except Exception as exc:
            logger.warning("Errore durante il popolamento dello Sheet Viewer: %s", exc)

    def _populate_pdf_preview(self, pdf_path: Path) -> None:
        try:
            self._last_pdf_path = pdf_path
            for w in self._pdf_view_frame.winfo_children():
                w.destroy()

            fitz = None
            try:
                import pymupdf as _fitz  # type: ignore[import]
                fitz = _fitz
            except ImportError:
                try:
                    import fitz as _fitz  # type: ignore[import]
                    fitz = _fitz
                except ImportError:
                    pass

            if fitz is not None and pdf_path.exists():
                try:
                    doc = fitz.open(str(pdf_path))
                    page = doc[0]
                    pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                    doc.close()

                    import io
                    from PIL import Image as PILImage

                    pil_img = PILImage.open(io.BytesIO(pix.tobytes("png")))
                    pil_img.thumbnail((820, 560), PILImage.LANCZOS)

                    self._pdf_tk_image = ctk.CTkImage(
                        light_image=pil_img, dark_image=pil_img, size=pil_img.size
                    )
                    self._pdf_view_frame.grid_rowconfigure(0, weight=1)
                    self._pdf_view_frame.grid_rowconfigure(1, weight=0)

                    img_label = ctk.CTkLabel(
                        self._pdf_view_frame, image=self._pdf_tk_image, text=""
                    )
                    img_label.grid(row=0, column=0, padx=10, pady=(8, 4))

                    open_btn = ctk.CTkButton(
                        self._pdf_view_frame,
                        text="📂  Apri PDF completo nel viewer di sistema",
                        height=34,
                        fg_color=self.accent_color,
                        hover_color=self.btn_hover_color,
                        text_color="#000000",
                        font=ctk.CTkFont(size=12, weight="bold"),
                        command=lambda p=pdf_path: self._open_pdf_external(p),
                    )
                    open_btn.grid(row=1, column=0, pady=(0, 10))
                    return
                except Exception as render_exc:
                    logger.warning("PyMuPDF rendering fallito: %s", render_exc)

            self._pdf_view_frame.grid_rowconfigure(0, weight=1)
            self._pdf_view_frame.grid_rowconfigure(1, weight=0)

            ctk.CTkLabel(
                self._pdf_view_frame,
                text=f"📄  Canzoniere PDF generato con successo:\n\n{pdf_path.name}",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#CCCCCC",
                justify="center",
            ).grid(row=0, column=0, pady=(20, 8))

            ctk.CTkButton(
                self._pdf_view_frame,
                text="📂  Apri PDF nel viewer predefinito",
                height=42,
                fg_color=self.accent_color,
                hover_color=self.btn_hover_color,
                text_color="#000000",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda p=pdf_path: self._open_pdf_external(p),
            ).grid(row=1, column=0, pady=(0, 24))

        except Exception as exc:
            logger.warning("Errore nel PDF View: %s", exc)

    @staticmethod
    def _open_pdf_external(pdf_path: Path) -> None:
        from ghepensai.utils import open_file_in_default_app
        open_file_in_default_app(pdf_path)

    def _open_setlist_compiler(self) -> None:
        win = SetlistWindow(self)
        win.focus()

    def _open_lyrics_editor(self) -> None:
        win = LyricsEditorWindow(self)
        win.focus()

    def realign_custom_lyrics_now(self, custom_text: str) -> None:
        """Ri-allinea in <1s il testo modificato/incollato dall'utente."""
        self.custom_lyrics_override = custom_text.strip() or None
        if not self.custom_lyrics_override:
            print("ℹ️ Testo personalizzato rimosso: verrà usato il rilevamento automatico.")
            return

        if (
            self._last_transcript is None
            or self._last_chord_timeline is None
            or self._last_bpm_result is None
            or self.selected_audio_path is None
        ):
            print("💾 Testo personalizzato salvato per la prossima esecuzione.")
            messagebox.showinfo(
                "Testo Pronto",
                "Il testo personalizzato è stato registrato!\n\n"
                "Premi 'AVVIA PROCESSO' per allinearlo con precisione del 100%.",
            )
            return

        try:
            t0 = time.perf_counter()
            from ghepensai.transcriber.qwen_asr_adapter import (
                realign_transcript_with_custom_lyrics,
            )
            from ghepensai.aggregator.aligner import ChordTextAligner
            from ghepensai.aggregator.structure import StructureDetector, StructureConfig
            from ghepensai.aggregator.renderer import MarkdownRenderer
            from ghepensai.aggregator.pdf_renderer import PDFRenderer

            new_transcript = realign_transcript_with_custom_lyrics(
                self._last_transcript, self.custom_lyrics_override
            )
            self._last_transcript = new_transcript

            aligned_lines = ChordTextAligner().align(
                self._last_chord_timeline,
                new_transcript,
                beat_times=list(self._last_bpm_result.beat_times),
            )
            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=self._last_chord_timeline,
                bpm=self._last_bpm_result.bpm,
                title=self.selected_audio_path.stem.replace("_", " ").title(),
                duration_seconds=self._last_audio_dur,
                source_audio=str(self.selected_audio_path),
                language=new_transcript.language or "it",
            )
            markdown = MarkdownRenderer().render(song_sheet)

            out_path = self._last_output_path
            if out_path is not None:
                pdf_path = out_path.with_suffix(".pdf")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(markdown, encoding="utf-8")
                PDFRenderer().render(song_sheet, pdf_path)
                self._populate_pdf_preview(pdf_path)

            self._populate_sheet_viewer(markdown)
            self._update_telemetry_cards(transcript=new_transcript)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"⚡ Ri-allineamento istantaneo completato in {elapsed_ms:.0f} ms!")
            self.view_mode_seg.set("🎵 Sheet Viewer")
            self._on_view_mode_switched("🎵 Sheet Viewer")
        except Exception as exc:
            logger.exception("Errore durante il ri-allineamento istantaneo:")
            messagebox.showerror(
                "Errore Ri-Allineamento", f"Impossibile ri-allineare il testo:\n{exc}"
            )


# =============================================================================
# LyricsEditorWindow — Modale per Modifica/Incolla Testo & Ri-Allinea (1s)
# =============================================================================


class LyricsEditorWindow(ctk.CTkToplevel):
    """Finestra modale per incollare il testo ufficiale o correggerlo e ri-allineare in <1s."""

    ACCENT = "#FFD300"
    HOVER = "#FFE344"
    BG_DARK = "#121212"

    def __init__(self, parent: GhePensAIGUI) -> None:
        super().__init__(parent)
        self._parent_gui = parent
        self.title("✎ Editor Testo Ufficiale & Ri-Allineamento Istantaneo — GhePensAI")
        self.geometry("720x580")
        self.minsize(540, 440)
        self.resizable(True, True)

        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _build_ui(self) -> None:
        self.configure(fg_color=self.BG_DARK)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            self,
            text="✎  Testo Ufficiale & Ri-Allineamento Istantaneo (<1s)",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color=self.ACCENT,
        ).grid(row=0, column=0, padx=20, pady=(16, 4), sticky="w")

        ctk.CTkLabel(
            self,
            text=(
                "Incolla il testo ufficiale (anche in formato .LRC) o correggi eventuali parole.\n"
                "Se hai già elaborato il brano, gli accordi verranno riposizionati sulle sillabe in meno di 1 secondo."
            ),
            font=ctk.CTkFont(size=11),
            text_color="#AAAAAA",
            justify="left",
        ).grid(row=1, column=0, padx=20, pady=(0, 10), sticky="w")

        self.lyrics_textbox = ctk.CTkTextbox(
            self,
            fg_color="#0D0D0D",
            border_width=1,
            border_color="#2B2B2B",
            font=ctk.CTkFont(family=self._parent_gui.font_mono, size=12),
            text_color="#FFFFFF",
        )
        self.lyrics_textbox.grid(row=2, column=0, padx=20, pady=(0, 12), sticky="nsew")

        initial_text = self._parent_gui.custom_lyrics_override or ""
        if not initial_text and self._parent_gui._last_transcript is not None:
            initial_text = self._parent_gui._last_transcript.raw_text
        if initial_text:
            self.lyrics_textbox.insert("1.0", initial_text)

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.grid(row=3, column=0, padx=20, pady=(0, 16), sticky="ew")
        btn_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            btn_row,
            text="🗑 Ripristina Auto",
            width=150,
            height=40,
            fg_color="#3A1A1A",
            hover_color="#5C2020",
            text_color="#FF6B6B",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_clear,
        ).grid(row=0, column=0, padx=(0, 10))

        has_last_run = self._parent_gui._last_transcript is not None
        apply_label = (
            "⚡  Ri-Allinea Subito (<1s)"
            if has_last_run
            else "✓  Usa questo Testo all'Avvio"
        )
        ctk.CTkButton(
            btn_row,
            text=apply_label,
            height=40,
            fg_color=self.ACCENT,
            hover_color=self.HOVER,
            text_color="#000000",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_apply,
        ).grid(row=0, column=1, sticky="ew")

    def _on_clear(self) -> None:
        self.lyrics_textbox.delete("1.0", "end")
        self._parent_gui.realign_custom_lyrics_now("")
        self.destroy()

    def _on_apply(self) -> None:
        text = self.lyrics_textbox.get("1.0", "end").strip()
        self.destroy()
        self._parent_gui.realign_custom_lyrics_now(text)


# =============================================================================
# SetlistWindow — Finestra Modale per il Compiler del Setlist
# =============================================================================


class SetlistWindow(ctk.CTkToplevel):
    """Finestra modale per la compilazione di un Setlist PDF multiplo con indice cliccabile."""

    ACCENT = "#FFD300"
    HOVER = "#FFE344"
    BG_DARK = "#121212"
    BG_MID = "#1E1E1E"

    def __init__(self, parent: ctk.CTk) -> None:
        super().__init__(parent)
        self.title("📚 Setlist Compiler — GhePensAI")
        self.geometry("640x580")
        self.minsize(560, 480)
        self.resizable(True, True)

        self.transient(parent)
        self.grab_set()

        self._pdf_paths: list[Path] = []
        self._check_vars: list[tk.BooleanVar] = []
        self._is_compiling = False
        self._compile_thread: Optional[threading.Thread] = None

        self._build_ui()

    def _build_ui(self) -> None:
        self.configure(fg_color=self.BG_DARK)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            self,
            text="📚  Setlist Compiler",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.ACCENT,
        ).grid(row=0, column=0, padx=20, pady=(16, 4), sticky="w")

        ctk.CTkLabel(
            self,
            text="Aggiungi e ordina i PDF delle canzoni per creare un unico libro con indice cliccabile.",
            font=ctk.CTkFont(size=11, slant="italic"),
            text_color="#888888",
        ).grid(row=1, column=0, padx=20, pady=(0, 8), sticky="w")

        toolbar = ctk.CTkFrame(self, fg_color=self.BG_MID, corner_radius=8)
        toolbar.grid(row=2, column=0, padx=20, pady=(0, 8), sticky="nsew")
        toolbar.grid_columnconfigure(0, weight=1)
        toolbar.grid_rowconfigure(1, weight=1)

        btn_bar = ctk.CTkFrame(toolbar, fg_color="transparent")
        btn_bar.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="ew")

        ctk.CTkButton(
            btn_bar,
            text="➕ Aggiungi PDF",
            width=140,
            height=32,
            fg_color=self.ACCENT,
            hover_color=self.HOVER,
            text_color="#000000",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._add_pdfs,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_bar,
            text="▲ Su",
            width=64,
            height=32,
            fg_color="#2B2B2B",
            hover_color="#3E3E3E",
            font=ctk.CTkFont(size=11),
            command=self._move_up,
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            btn_bar,
            text="▼ Giù",
            width=64,
            height=32,
            fg_color="#2B2B2B",
            hover_color="#3E3E3E",
            font=ctk.CTkFont(size=11),
            command=self._move_down,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_bar,
            text="🗑 Rimuovi selezionati",
            width=150,
            height=32,
            fg_color="#3A1A1A",
            hover_color="#5C2020",
            text_color="#FF6B6B",
            font=ctk.CTkFont(size=11),
            command=self._remove_selected,
        ).pack(side="right")

        self._list_frame = ctk.CTkScrollableFrame(
            toolbar,
            fg_color="#0D0D0D",
            corner_radius=6,
            label_text="Canzoni nel Setlist (spunta per selezionare / riordinare)",
            label_font=ctk.CTkFont(size=10, weight="bold"),
            label_text_color="#888888",
        )
        self._list_frame.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="nsew")
        self._list_frame.grid_columnconfigure(0, weight=1)

        title_row = ctk.CTkFrame(self, fg_color="transparent")
        title_row.grid(row=3, column=0, padx=20, pady=(0, 6), sticky="ew")
        title_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            title_row,
            text="Titolo Setlist:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#CCCCCC",
        ).grid(row=0, column=0, padx=(0, 10))

        self._title_entry = ctk.CTkEntry(
            title_row,
            placeholder_text="Es. Concerto Estate 2026",
            fg_color=self.BG_MID,
            border_color="#3E3E3E",
        )
        self._title_entry.insert(0, "Setlist")
        self._title_entry.grid(row=0, column=1, sticky="ew")

        self._status_lbl = ctk.CTkLabel(
            self,
            text="Nessun PDF aggiunto.",
            font=ctk.CTkFont(size=10, slant="italic"),
            text_color="#666666",
        )
        self._status_lbl.grid(row=4, column=0, padx=20, pady=(0, 4), sticky="w")

        self._progress_bar = ctk.CTkProgressBar(
            self, progress_color=self.ACCENT, height=8
        )
        self._progress_bar.set(0.0)
        self._progress_bar.grid(row=5, column=0, padx=20, pady=(0, 8), sticky="ew")
        self._progress_bar.grid_remove()

        self._compile_btn = ctk.CTkButton(
            self,
            text="🎸  Compila Setlist",
            height=46,
            fg_color=self.ACCENT,
            hover_color=self.HOVER,
            text_color="#000000",
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._start_compile,
        )
        self._compile_btn.grid(row=6, column=0, padx=20, pady=(0, 16), sticky="ew")

        self._refresh_list()

    def _refresh_list(self) -> None:
        for w in self._list_frame.winfo_children():
            w.destroy()
        self._check_vars.clear()

        if not self._pdf_paths:
            ctk.CTkLabel(
                self._list_frame,
                text="Usa '➕ Aggiungi PDF' per caricare i PDF delle canzoni.",
                font=ctk.CTkFont(size=11, slant="italic"),
                text_color="#444444",
            ).grid(row=0, column=0, pady=20)
            self._status_lbl.configure(text="Nessun PDF aggiunto.")
            return

        for idx, path in enumerate(self._pdf_paths):
            var = tk.BooleanVar(value=False)
            self._check_vars.append(var)
            row_frame = ctk.CTkFrame(
                self._list_frame,
                fg_color="#1A1A1A" if idx % 2 == 0 else "#141414",
                corner_radius=4,
            )
            row_frame.grid(row=idx, column=0, pady=2, sticky="ew")
            row_frame.grid_columnconfigure(1, weight=1)

            cb = ctk.CTkCheckBox(
                row_frame,
                text="",
                variable=var,
                width=24,
                checkbox_width=18,
                checkbox_height=18,
                fg_color=self.ACCENT,
                hover_color=self.HOVER,
                checkmark_color="#000000",
            )
            cb.grid(row=0, column=0, padx=(8, 4), pady=6)

            ctk.CTkLabel(
                row_frame,
                text=f"{idx + 1:02d}.  {path.stem.replace('_', ' ').title()}",
                font=ctk.CTkFont(size=11),
                text_color="#E0E0E0",
                anchor="w",
            ).grid(row=0, column=1, padx=(0, 8), pady=6, sticky="ew")

            ctk.CTkLabel(
                row_frame,
                text=path.name,
                font=ctk.CTkFont(size=9),
                text_color="#555555",
                anchor="e",
            ).grid(row=0, column=2, padx=(0, 10), pady=6)

        n = len(self._pdf_paths)
        self._status_lbl.configure(
            text=f"{n} {'canzone' if n == 1 else 'canzoni'} nel setlist."
        )

    def _add_pdfs(self) -> None:
        files = filedialog.askopenfilenames(
            title="Seleziona i PDF delle canzoni",
            filetypes=[("PDF Files", "*.pdf")],
            parent=self,
        )
        added = 0
        for f in files:
            p = Path(f)
            if p not in self._pdf_paths:
                self._pdf_paths.append(p)
                added += 1
        if added:
            self._refresh_list()

    def _get_selected_indices(self) -> list[int]:
        return [i for i, v in enumerate(self._check_vars) if v.get()]

    def _move_up(self) -> None:
        sel = self._get_selected_indices()
        if not sel or sel[0] == 0:
            return
        for i in sel:
            self._pdf_paths[i - 1], self._pdf_paths[i] = (
                self._pdf_paths[i],
                self._pdf_paths[i - 1],
            )
        new_sel = {i - 1 for i in sel}
        self._refresh_list()
        for i in new_sel:
            if 0 <= i < len(self._check_vars):
                self._check_vars[i].set(True)

    def _move_down(self) -> None:
        sel = self._get_selected_indices()
        if not sel or sel[-1] >= len(self._pdf_paths) - 1:
            return
        for i in reversed(sel):
            self._pdf_paths[i], self._pdf_paths[i + 1] = (
                self._pdf_paths[i + 1],
                self._pdf_paths[i],
            )
        new_sel = {i + 1 for i in sel}
        self._refresh_list()
        for i in new_sel:
            if 0 <= i < len(self._check_vars):
                self._check_vars[i].set(True)

    def _remove_selected(self) -> None:
        sel = set(self._get_selected_indices())
        if not sel:
            return
        self._pdf_paths = [p for i, p in enumerate(self._pdf_paths) if i not in sel]
        self._refresh_list()

    def _start_compile(self) -> None:
        if self._is_compiling:
            return
        if not self._pdf_paths:
            messagebox.showwarning(
                "Nessun PDF",
                "Aggiungi almeno un file PDF prima di compilare.",
                parent=self,
            )
            return

        out_path = filedialog.asksaveasfilename(
            title="Salva Setlist come...",
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            initialfile="setlist.pdf",
            parent=self,
        )
        if not out_path:
            return

        self._is_compiling = True
        self._compile_btn.configure(state="disabled", text="Compilazione in corso...")
        self._progress_bar.grid()
        self._progress_bar.configure(mode="indeterminate")
        self._progress_bar.start()
        self._status_lbl.configure(text="Unione PDF in corso...")

        _paths = list(self._pdf_paths)
        _title = self._title_entry.get().strip() or "Setlist"
        _out = Path(out_path)

        self._compile_thread = threading.Thread(
            target=self._compile_worker,
            args=(_paths, _out, _title),
            daemon=True,
        )
        self._compile_thread.start()

    def _compile_worker(
        self, pdf_paths: list[Path], output_path: Path, setlist_title: str
    ) -> None:
        try:
            from ghepensai.aggregator.setlist_compiler import SetlistCompiler
            SetlistCompiler().compile(
                pdf_paths=pdf_paths,
                output_path=output_path,
                setlist_title=setlist_title,
            )
            self.after(0, lambda: self._on_compile_success(output_path))
        except Exception as exc:
            self.after(0, lambda: self._on_compile_error(exc))

    def _on_compile_success(self, output_path: Path) -> None:
        self._is_compiling = False
        self._progress_bar.stop()
        self._progress_bar.grid_remove()
        self._compile_btn.configure(state="normal", text="🎸  Compila Setlist")
        self._status_lbl.configure(
            text=f"✓ Setlist salvata: {output_path.name}",
            text_color=self.ACCENT,
        )

        if messagebox.askyesno(
            "Setlist Creata!",
            f"Setlist compilata con successo!\n\n{output_path.name}\n\nAprire il file ora?",
            parent=self,
        ):
            from ghepensai.utils import open_file_in_default_app
            open_file_in_default_app(output_path)

    def _on_compile_error(self, exc: Exception) -> None:
        self._is_compiling = False
        self._progress_bar.stop()
        self._progress_bar.grid_remove()
        self._compile_btn.configure(state="normal", text="🎸  Compila Setlist")
        self._status_lbl.configure(text="✗ Compilazione fallita.", text_color="#FF6B6B")
        messagebox.showerror(
            "Errore Compilazione",
            f"Impossibile compilare il setlist:\n{exc}",
            parent=self,
        )


def launch_gui() -> None:
    """Entry point pubblico per avviare la GUI desktop di GhePensAI."""
    app = GhePensAIGUI()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
