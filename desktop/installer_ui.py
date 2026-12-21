"""Interfaccia disponibile anche prima di installare il motore grafico di Studio."""

import math
import time
import tkinter as tk
from tkinter import font

BASE = "#101011"
PANEL = "#19191b"
ACCENT = "#ffd300"
TEXT = "#fafafa"
MUTED = "#a5a5ae"


class Installer:
    def __init__(self, window, logo, retry):
        self.window = window
        self.retry = retry
        self.started = time.monotonic()
        self.failed = False
        window.title("GhePensAI Studio")
        window.resizable(False, False)
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.configure(bg=BASE)
        window.iconphoto(True, logo)
        self.logo = logo.subsample(5)
        canvas = self.canvas = tk.Canvas(
            window, width=620, height=332, bg=BASE, highlightthickness=0
        )
        canvas.pack()
        families = set(font.families(window))
        self.family = next(
            (
                name
                for name in ("Manrope", "Inter", "Segoe UI", "Helvetica Neue", "Noto Sans")
                if name in families
            ),
            font.nametofont("TkDefaultFont").actual("family"),
        )
        canvas.create_image(32, 29, image=self.logo, anchor="nw")
        brand = self.text(98, 54, "GhePensAI", 23, bold=True)
        self.text(canvas.bbox(brand)[2] + 4, 54, "Studio", 23, ACCENT)
        self.wave = [
            canvas.create_line(0, 0, 0, 0, width=4, capstyle="round", fill=ACCENT)
            for _ in range(13)
        ]
        self.box(30, 106, 590, 248, 20, "#303033")
        self.box(31, 107, 589, 247, 19, PANEL)
        self.title = self.text(55, 142, "Preparazione di Studio", 20, bold=True)
        self.clock = self.text(565, 142, "00:00", 14, MUTED, anchor="e")
        self.detail = self.text(55, 181, "Controllo dei componenti…", 14, MUTED)
        self.detail_font = font.Font(font=canvas.itemcget(self.detail, "font"))
        canvas.create_line(59, 218, 561, 218, fill="#353539", width=6, capstyle="round")
        self.bar = canvas.create_line(59, 218, 168, 218, fill=ACCENT, width=6, capstyle="round")
        self.note = self.text(32, 290, "", 14, MUTED)
        self.actions = tk.Frame(canvas, bg=BASE)
        for label, fn, bg, fg in (
            ("Chiudi", window.destroy, "#303033", TEXT),
            ("Riprova", self.restart, ACCENT, "#090909"),
        ):
            tk.Button(
                self.actions,
                text=label,
                command=fn,
                bg=bg,
                fg=fg,
                activebackground=fg,
                activeforeground=bg,
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                padx=18,
                pady=8,
                font=(self.family, -14, "bold"),
                cursor="hand2",
            ).pack(side="left", padx=5)
        self.status("Preparazione di Studio")
        self.animate()

    def box(self, x, y, right, bottom, r, color):
        self.canvas.create_polygon(
            x + r,
            y,
            right - r,
            y,
            right,
            y,
            right,
            y + r,
            right,
            bottom - r,
            right,
            bottom,
            right - r,
            bottom,
            x + r,
            bottom,
            x,
            bottom,
            x,
            bottom - r,
            x,
            y + r,
            x,
            y,
            outline="",
            smooth=True,
            fill=color,
        )

    def text(self, x, y, value, size, color=TEXT, bold=False, anchor="w"):
        return self.canvas.create_text(
            x,
            y,
            text=value,
            anchor=anchor,
            fill=color,
            font=(self.family, -size, "bold" if bold else "normal"),
        )

    def status(self, heading, detail="Controllo dei componenti…"):
        while self.detail_font.measure(detail) > 508:
            detail = detail[:-2] + "…"
        self.canvas.itemconfigure(self.title, text=heading)
        self.canvas.itemconfigure(self.detail, text=detail)
        note = "Al primo avvio resta connesso a Internet.\nIl download delle librerie audio e AI può richiedere diversi GB."
        if heading == "Apertura di Studio":
            note = "La finestra di Studio si aprirà automaticamente."
        self.canvas.itemconfigure(self.note, text=note)

    def animate(self):
        if not self.failed and self.window.state() == "normal":
            elapsed = time.monotonic() - self.started
            minutes, seconds = divmod(int(elapsed), 60)
            self.canvas.itemconfigure(self.clock, text=f"{minutes:02}:{seconds:02}")
            left = 59 + 196 * (1 - math.cos(elapsed * 2.4))
            self.canvas.coords(self.bar, left, 218, left + 110, 218)
            for i, line in enumerate(self.wave):
                height = 2 + (16 - abs(i - 6) * 2) * (0.62 + 0.38 * math.sin(elapsed * 4 + i * 1.6))
                x = 490 + 8 * i
                self.canvas.coords(line, x, 54 - height, x, 54 + height)
        self.window.after(40, self.animate)

    def error(self, exc):
        self.failed = True
        self.window.deiconify()
        self.status("Impossibile aprire Studio", str(exc))
        self.canvas.itemconfigure(self.bar, state="hidden")
        self.canvas.itemconfigure(self.note, text="Apri cartella dei log", fill=ACCENT)
        self.canvas.tag_bind(
            self.note, "<Button-1>", lambda _: self.window.event_generate("<<OpenLogs>>")
        )
        self.actions.place(relx=1, x=-25, y=290, anchor="e")

    def restart(self):
        self.actions.place_forget()
        self.canvas.tag_unbind(self.note, "<Button-1>")
        self.canvas.itemconfigure(self.note, fill=MUTED)
        self.canvas.itemconfigure(self.bar, state="normal")
        self.started = time.monotonic()
        self.failed = False
        self.status("Preparazione di Studio")
        self.retry()

    def close(self):
        if self.failed:
            self.window.destroy()
        else:
            self.window.iconify()
