"""
GhePensAI — Fase 4: PDF Renderer
=================================
Responsabilità:
  - Generare un canzoniere in formato PDF impaginato A4 standard (verticale).
  - Utilizzare fpdf2 per la generazione del PDF.
  - Preservare l'allineamento degli accordi rispetto al testo usando un font
    monospazio (Courier).
  - Applicare lo stile geometrico del progetto ed ottimizzare la leggibilità
    per la band (accordi in evidenza, sezioni chiaramente demarcate).
  - Gestire i page-break in modo intelligente per evitare che una strofa o
    un ritornello vengano troncati a metà.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fpdf import FPDF

from ghepensai.models import AlignedLine, SongSection, SongSheet

logger = logging.getLogger(__name__)


def _pdf_safe(text: str) -> str:
    """Normalizza caratteri tipografici non-Latin1 per il font Courier integrato di fpdf2."""
    if not text:
        return ""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00d7": "x",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class SongPDF(FPDF):
    """
    Sottoclasse FPDF personalizzata per personalizzare header/footer e metadati.
    """

    def header(self) -> None:
        # L'intestazione della prima pagina viene gestita esplicitamente in PDFRenderer.
        # Per le pagine successive stampiamo una linea minimalista.
        if self.page_no() > 1:
            self.set_font("Courier", "I", 8)
            self.set_text_color(128, 128, 128)
            self.cell(0, 5, "GhePensAI - Canzoniere per Band", align="R", ln=True)
            self.set_draw_color(220, 220, 220)
            self.set_line_width(0.2)
            self.line(self.l_margin, self.get_y(), 210 - self.r_margin, self.get_y())
            self.ln(2)

    def footer(self) -> None:
        # Piè di pagina con numero di pagina
        self.set_y(-15)
        self.set_font("Courier", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Pagina {self.page_no()}/{{nb}}", align="C")


class PDFRenderer:
    """
    Generatore di file PDF impaginati in formato A4 per band musicali.
    """

    def __init__(self, margin_mm: float = 20.0) -> None:
        self.margin_mm = margin_mm

    def render(self, song_sheet: SongSheet, output_path: Path) -> None:
        """
        Esporta il SongSheet in formato PDF A4.
        """
        logger.info("Avvio rendering PDF in %s", output_path)

        # Inizializza FPDF (A4 = 210 x 297 mm, orientamento Portrait)
        pdf = SongPDF(orientation="P", unit="mm", format="A4")
        pdf.set_margins(self.margin_mm, self.margin_mm, self.margin_mm)
        pdf.set_auto_page_break(auto=True, margin=self.margin_mm)
        pdf.alias_nb_pages()

        # Aggiunge la prima pagina
        pdf.add_page()

        # ── INTESTAZIONE PRINCIPALE ──────────────────────────────────────────
        pdf.set_font("Courier", "B", 18)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 10, _pdf_safe(song_sheet.title.upper()), new_x="LMARGIN", new_y="NEXT", align="L")

        # Linea geometrica gialla stile website
        pdf.set_draw_color(255, 204, 0)  # Giallo #FFCC00
        pdf.set_line_width(0.8)
        pdf.line(self.margin_mm, pdf.get_y(), 210 - self.margin_mm, pdf.get_y())
        pdf.ln(3)

        # Blocco metadati del brano
        pdf.set_font("Courier", "", 9)
        pdf.set_text_color(100, 100, 100)
        dur_min = int(song_sheet.duration_seconds // 60)
        dur_sec = int(song_sheet.duration_seconds % 60)
        meta_str = (
            f"BPM: {song_sheet.bpm:.0f}   |   "
            f"TONALITA': {song_sheet.estimated_key or '?'}   |   "
            f"DURATA: {dur_min}:{dur_sec:02d}   |   "
            f"LINGUA: {song_sheet.language.upper()}"
        )
        pdf.cell(0, 5, meta_str, new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(6)

        # ── SEZIONI DEL CANZONIERE ───────────────────────────────────────────
        font_size = 10
        line_height = 5.0
        spacing_after_line = 1.5

        page_height = 297.0
        printable_height = page_height - (self.margin_mm * 2)

        for section in song_sheet.sections:
            # Calcola l'altezza stimata della sezione intera per gestire i page-break
            section_height = self._estimate_section_height(
                section, line_height, spacing_after_line
            )
            space_left = page_height - self.margin_mm - pdf.get_y()

            # Se la sezione entra in una pagina vuota ma supera lo spazio rimasto,
            # inseriamo un'interruzione di pagina preventiva per tenerla unita.
            if section_height <= printable_height and section_height > space_left:
                pdf.add_page()

            # Titolo Sezione (es: ## STROFA A)
            pdf.set_font("Courier", "B", 12)
            pdf.set_text_color(220, 140, 0)  # Colore arancione scuro/giallo d'accento
            clean_sec_label = section.label.replace(" __INSTRUMENTAL_ZONE__", "").replace("__INSTRUMENTAL_ZONE__", "").rstrip()
            import re
            clean_sec_label = re.sub(r"\s*\[\s*[x×]\s*\d+\s*\]", "", clean_sec_label).strip()
            pdf.cell(0, 8, _pdf_safe(f"## {clean_sec_label.upper()}"), new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("Courier", "", font_size)
            pdf.set_text_color(0, 0, 0)

            for line in section.lines:
                clean_text = _pdf_safe(line.clean_line_text)
                # Controllo se è un blocco puramente strumentale/annotazione
                if clean_text.startswith("["):
                    # Se ci sono accordi sopra lo strumentale (es. assoli o code strumentali),
                    # vai a capo ogni 8 accordi per non tagliarli mai fuori pagina
                    if line.chords_above:
                        pdf.set_font("Courier", "B", font_size)
                        pdf.set_text_color(180, 20, 20)
                        chords_per_row = 8
                        for c_idx in range(0, len(line.chords_above), chords_per_row):
                            chunk = line.chords_above[c_idx : c_idx + chords_per_row]
                            chord_row = _pdf_safe("   ".join(chunk))
                            pdf.cell(0, line_height, chord_row, new_x="LMARGIN", new_y="NEXT")

                    pdf.set_font("Courier", "I", 10)
                    pdf.set_text_color(100, 100, 100)
                    pdf.cell(0, line_height, clean_text, new_x="LMARGIN", new_y="NEXT")
                    pdf.set_font("Courier", "", font_size)
                    pdf.set_text_color(0, 0, 0)
                    pdf.ln(spacing_after_line)
                else:
                    # Linea di testo con accordi
                    if line.chords_above:
                        # Accordi in Courier Bold e Rosso scuro per massima leggibilità
                        pdf.set_font("Courier", "B", font_size)
                        pdf.set_text_color(180, 20, 20)
                        for row in line.render_chord_line().splitlines():
                            pdf.cell(0, line_height, _pdf_safe(row), new_x="LMARGIN", new_y="NEXT")

                        pdf.set_font("Courier", "", font_size)
                        pdf.set_text_color(0, 0, 0)

                    pdf.cell(0, line_height, clean_text, new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(spacing_after_line)

            pdf.ln(4.0)

        # Esporta il PDF
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.output(str(output_path))
        logger.info("PDF salvato correttamente in %s", output_path)

    def _estimate_section_height(
        self, section: SongSection, line_height: float, spacing_after_line: float
    ) -> float:
        """
        Stima l'altezza complessiva in mm per stampare questa sezione.
        """
        height = 8.0  # Altezza del titolo sezione
        for line in section.lines:
            height += line_height + spacing_after_line
            if line.chords_above:
                if line.clean_line_text.startswith("["):
                    n_rows = max(1, (len(line.chords_above) + 7) // 8)
                    height += line_height * n_rows
                else:
                    height += line_height * len(line.render_chord_line().splitlines())
        return height
