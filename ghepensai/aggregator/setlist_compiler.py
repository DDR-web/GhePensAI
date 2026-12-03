"""
GhePensAI — Setlist Compiler
==============================
Responsabilità:
  - Unire N file PDF individuali di canzoni (prodotti da PDFRenderer) in un
    unico documento PDF di setlist con una pagina iniziale di Indice (TOC).
  - La pagina TOC elenca i titoli delle canzoni e il numero di pagina
    corrispondente all'interno del documento finale unito.
  - Stile coerente con SongPDF: font Courier, linea geometrica gialla
    (#FFCC00), header/footer GhePensAI, branding invariato.

Dipendenze:
  - fpdf2: generazione della pagina TOC iniziale come PDF temporaneo.
  - pypdf (>=4.0): merge fisico dei PDF (PdfWriter + PdfReader).

Uso tipico:
    compiler = SetlistCompiler()
    result   = compiler.compile(
        pdf_paths=[Path("canzone1.pdf"), Path("canzone2.pdf")],
        output_path=Path("setlist_2026.pdf"),
    )
"""

from __future__ import annotations

import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from fpdf import FPDF

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classe TOC PDF (prima pagina del documento unito)
# ---------------------------------------------------------------------------


class _TocPDF(FPDF):
    """PDF FPDF per la sola pagina di Indice del Setlist."""

    def header(self) -> None:
        pass

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Courier", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, "GhePensAI - Setlist Compiler", align="C")


# ---------------------------------------------------------------------------
# SetlistCompiler
# ---------------------------------------------------------------------------


class SetlistCompiler:
    """
    Compila più PDF di canzoni in un unico documento Setlist con TOC iniziale.

    Attributi:
        margin_mm: Margine in millimetri (default: 20mm, coerente con PDFRenderer).
    """

    def __init__(self, margin_mm: float = 20.0) -> None:
        self.margin_mm = margin_mm

    # -- Metodo pubblico principale -----------------------------------------------

    def compile(
        self,
        pdf_paths: list[Path],
        output_path: Path,
        setlist_title: str = "Setlist",
        artist_name: Optional[str] = None,
    ) -> Path:
        """
        Unisce i PDF forniti in un unico file Setlist con pagina TOC iniziale.

        La struttura del documento finale e':
          [Pagina 1] Indice (generato da fpdf2)
          [Pagina 2..n] Canzoni (copiate dai PDF sorgente tramite pypdf)

        Args:
            pdf_paths:     Lista ordinata di Path ai file PDF delle canzoni.
            output_path:   Percorso di output del PDF finale compilato.
            setlist_title: Titolo del setlist (es. "Concerto Milano 2026").
            artist_name:   Nome del gruppo/artista (opzionale).

        Returns:
            Path assoluto del file di output generato.

        Raises:
            ValueError:        Se pdf_paths e' vuota.
            FileNotFoundError: Se uno o piu' file nella lista non esistono.
        """
        # -- Validazione input -------------------------------------------------------
        if not pdf_paths:
            raise ValueError(
                "SetlistCompiler.compile() richiede almeno un file PDF in ingresso."
            )

        for p in pdf_paths:
            if not Path(p).exists():
                raise FileNotFoundError(
                    f"File PDF non trovato: {p}\n"
                    "Assicurati che tutte le canzoni siano state elaborate prima di compilare il setlist."
                )

        logger.info(
            "SetlistCompiler -- compilazione %d canzoni -> %s",
            len(pdf_paths),
            output_path,
        )

        # -- Raccolta metadati per il TOC -------------------------------------------
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "pypdf non e' installato. Installa con: pip install pypdf"
            ) from exc

        song_page_map: list[tuple[str, int]] = []
        current_page = 2   # pagina 1 = TOC

        for p in pdf_paths:
            reader = PdfReader(str(p))
            title  = self._extract_title(p, reader)
            song_page_map.append((title, current_page))
            current_page += len(reader.pages)

        logger.debug("TOC: %s", song_page_map)

        # -- Generazione pagina TOC con fpdf2 ---------------------------------------
        toc_pdf_path = self._generate_toc_page(
            song_page_map=song_page_map,
            setlist_title=setlist_title,
            artist_name=artist_name,
        )

        # -- Merge fisico: TOC + canzoni --------------------------------------------
        try:
            from pypdf import PdfWriter
        except ImportError as exc:
            raise ImportError(
                "pypdf non e' installato. Installa con: pip install pypdf"
            ) from exc

        writer = PdfWriter()

        # 1. Aggiungi le pagine del TOC
        toc_reader = PdfReader(str(toc_pdf_path))
        for page in toc_reader.pages:
            writer.add_page(page)

        # 2. Aggiungi le pagine di ogni canzone nell'ordine dato
        for p in pdf_paths:
            song_reader = PdfReader(str(p))
            for page in song_reader.pages:
                writer.add_page(page)

        # 3. Scrittura output
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(output_path), "wb") as fout:
            writer.write(fout)

        # Pulizia file temporaneo TOC
        toc_pdf_path.unlink(missing_ok=True)

        total_pages = sum(len(PdfReader(str(p)).pages) for p in pdf_paths) + 1
        logger.info(
            "Setlist compilata: %d pagine totali -> %s",
            total_pages,
            output_path,
        )
        return output_path.resolve()

    # -- Helpers privati ------------------------------------------------------------

    def _generate_toc_page(
        self,
        song_page_map: list[tuple[str, int]],
        setlist_title: str,
        artist_name: Optional[str],
    ) -> Path:
        """
        Genera una pagina PDF contenente l'Indice del Setlist (TOC).

        Returns:
            Path al file PDF temporaneo del TOC (da eliminare dopo il merge).
        """
        pdf = _TocPDF(orientation="P", unit="mm", format="A4")
        pdf.set_margins(self.margin_mm, self.margin_mm, self.margin_mm)
        pdf.set_auto_page_break(auto=True, margin=self.margin_mm)
        pdf.add_page()

        # -- TITOLO SETLIST ---------------------------------------------------------
        pdf.set_font("Courier", "B", 22)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 12, setlist_title.upper(), new_x="LMARGIN", new_y="NEXT", align="L")

        # Linea geometrica gialla (identica a PDFRenderer)
        pdf.set_draw_color(255, 204, 0)
        pdf.set_line_width(0.8)
        pdf.line(self.margin_mm, pdf.get_y(), 210 - self.margin_mm, pdf.get_y())
        pdf.ln(4)

        # Sottotitolo con artista e data
        pdf.set_font("Courier", "", 10)
        pdf.set_text_color(100, 100, 100)
        meta_parts: list[str] = []
        if artist_name:
            meta_parts.append(artist_name)
        meta_parts.append(datetime.now().strftime("%d/%m/%Y"))
        meta_parts.append(f"{len(song_page_map)} canzoni")
        pdf.cell(0, 6, "   |   ".join(meta_parts), new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(8)

        # -- INTESTAZIONE TABELLA INDICE --------------------------------------------
        pdf.set_font("Courier", "B", 11)
        pdf.set_text_color(220, 140, 0)
        pdf.cell(0, 7, "INDICE", new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.2)
        pdf.line(self.margin_mm, pdf.get_y(), 210 - self.margin_mm, pdf.get_y())
        pdf.ln(4)

        # -- VOCI DELL'INDICE -------------------------------------------------------
        pdf.set_font("Courier", "", 11)
        pdf.set_text_color(0, 0, 0)

        for idx, (title, page_num) in enumerate(song_page_map, start=1):
            row_bg = (248, 248, 248) if idx % 2 == 0 else (255, 255, 255)
            pdf.set_fill_color(*row_bg)
            pdf.rect(
                self.margin_mm, pdf.get_y(),
                210 - self.margin_mm * 2, 7,
                style="F",
            )

            # Numero canzone
            pdf.set_font("Courier", "B", 11)
            pdf.set_text_color(150, 150, 150)
            pdf.cell(12, 7, f"{idx:02d}.", align="L")

            # Titolo canzone (troncato se necessario)
            display_title = title[:55] + "..." if len(title) > 55 else title
            pdf.set_font("Courier", "", 11)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(148, 7, display_title, align="L")

            # Numero di pagina a destra
            pdf.set_text_color(180, 180, 180)
            pdf.set_font("Courier", "", 9)
            pdf.cell(0, 7, f"pag. {page_num}", align="R", new_x="LMARGIN", new_y="NEXT")

        pdf.ln(6)

        # -- FOOTER BRANDING --------------------------------------------------------
        pdf.set_font("Courier", "I", 9)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(
            0, 6,
            "Generato da GhePensAI Setlist Compiler",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )

        # Salva TOC in file temporaneo
        tmp = tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False, prefix="ghepensai_toc_"
        )
        tmp.close()
        toc_path = Path(tmp.name)
        pdf.output(str(toc_path))
        logger.debug("Pagina TOC generata in %s", toc_path)
        return toc_path

    @staticmethod
    def _extract_title(pdf_path: Path, reader) -> str:
        """
        Estrae il titolo della canzone dal PDF.

        Strategia: usa prima i metadati PDF (campo /Title), poi il nome del file
        normalizzato (underscore → spazi, title-case).
        """
        try:
            meta = reader.metadata
            if meta and meta.title:
                return str(meta.title).strip()
        except Exception:
            pass

        stem = pdf_path.stem
        return stem.replace("_", " ").replace("-", " ").strip().title()
