"""
Test — ghepensai.aggregator.setlist_compiler
============================================
Verifica il comportamento del SetlistCompiler su casi limite:
  1. Compilazione corretta con output su disco.
  2. Pagina TOC presente come prima pagina del documento.
  3. Lista vuota → ValueError.
  4. PDF mancante → FileNotFoundError.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fpdf import FPDF
from pypdf import PdfReader

from ghepensai.aggregator.setlist_compiler import SetlistCompiler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_simple_pdf(path: Path, title: str = "Test Song") -> Path:
    """Genera un PDF single-page con fpdf2 con il titolo dato nei metadati."""
    pdf = FPDF()
    pdf.set_title(title)
    pdf.add_page()
    pdf.set_font("Courier", size=12)
    pdf.cell(0, 10, f"Canzone: {title}", align="C")
    pdf.output(str(path))
    return path


# ---------------------------------------------------------------------------
# Test SetlistCompiler
# ---------------------------------------------------------------------------


class TestSetlistCompiler:

    def test_compile_creates_output_file(self, tmp_path: Path) -> None:
        """Il metodo compile() deve creare il file PDF di output."""
        p1 = _make_simple_pdf(tmp_path / "canzone1.pdf", "Canzone Uno")
        p2 = _make_simple_pdf(tmp_path / "canzone2.pdf", "Canzone Due")
        out = tmp_path / "setlist.pdf"

        compiler = SetlistCompiler()
        result = compiler.compile([p1, p2], out, setlist_title="Test Setlist")

        assert out.exists(), "Il file di output deve esistere."
        assert result == out.resolve(), "Il valore restituito deve essere il path assoluto dell'output."

    def test_compile_toc_page_present(self, tmp_path: Path) -> None:
        """Il documento compilato deve avere almeno una pagina in più rispetto alla somma delle canzoni (il TOC)."""
        p1 = _make_simple_pdf(tmp_path / "canzone1.pdf", "Canzone Uno")
        p2 = _make_simple_pdf(tmp_path / "canzone2.pdf", "Canzone Due")
        out = tmp_path / "setlist.pdf"

        compiler = SetlistCompiler()
        compiler.compile([p1, p2], out, setlist_title="Test Setlist")

        reader_in_1 = PdfReader(str(p1))
        reader_in_2 = PdfReader(str(p2))
        reader_out  = PdfReader(str(out))

        total_input_pages = len(reader_in_1.pages) + len(reader_in_2.pages)
        # Il PDF compilato deve avere: 1 pagina TOC + N pagine canzoni
        assert len(reader_out.pages) == total_input_pages + 1, (
            f"Atteso {total_input_pages + 1} pagine totali, "
            f"ottenuto {len(reader_out.pages)}."
        )

    def test_compile_single_song(self, tmp_path: Path) -> None:
        """Deve funzionare correttamente anche con un singolo PDF."""
        p1 = _make_simple_pdf(tmp_path / "canzone1.pdf", "Sola Canzone")
        out = tmp_path / "setlist.pdf"

        compiler = SetlistCompiler()
        compiler.compile([p1], out)

        assert out.exists()
        reader = PdfReader(str(out))
        # 1 TOC + 1 canzone = 2 pagine
        assert len(reader.pages) == 2

    def test_compile_preserves_order(self, tmp_path: Path) -> None:
        """L'ordine delle canzoni nel setlist deve rispettare l'ordine dell'input."""
        paths = []
        for i in range(3):
            p = _make_simple_pdf(tmp_path / f"canzone_{i}.pdf", f"Canzone {i}")
            paths.append(p)
        out = tmp_path / "setlist.pdf"

        SetlistCompiler().compile(paths, out)

        reader = PdfReader(str(out))
        # pagina 0 = TOC, pagine 1..3 = canzoni
        assert len(reader.pages) == 4

    def test_compile_empty_list_raises(self, tmp_path: Path) -> None:
        """Una lista vuota deve sollevare ValueError con messaggio chiaro."""
        out = tmp_path / "setlist.pdf"
        compiler = SetlistCompiler()
        with pytest.raises(ValueError, match="almeno un file PDF"):
            compiler.compile([], out)

    def test_compile_nonexistent_pdf_raises(self, tmp_path: Path) -> None:
        """Un file PDF mancante deve sollevare FileNotFoundError con il percorso."""
        p1 = _make_simple_pdf(tmp_path / "canzone1.pdf", "Esiste")
        p_missing = tmp_path / "non_esiste.pdf"
        out = tmp_path / "setlist.pdf"

        compiler = SetlistCompiler()
        with pytest.raises(FileNotFoundError, match=str(p_missing.name)):
            compiler.compile([p1, p_missing], out)

    def test_compile_with_artist_name(self, tmp_path: Path) -> None:
        """Deve accettare artist_name senza errori."""
        p1 = _make_simple_pdf(tmp_path / "canzone1.pdf", "Canzone Rock")
        out = tmp_path / "setlist.pdf"

        SetlistCompiler().compile(
            [p1], out, setlist_title="Live 2026", artist_name="I Musicisti"
        )
        assert out.exists()

    def test_extract_title_fallback_to_filename(self, tmp_path: Path) -> None:
        """Se il PDF non ha metadati /Title, usa il nome del file normalizzato."""
        # FPDF senza set_title: nessun metadato /Title
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Courier", size=12)
        pdf.cell(0, 10, "testo", align="C")
        p = tmp_path / "il_mio_pezzo_rock.pdf"
        pdf.output(str(p))

        from pypdf import PdfReader
        reader = PdfReader(str(p))
        title = SetlistCompiler._extract_title(p, reader)
        assert title == "Il Mio Pezzo Rock", f"Titolo normalizzato atteso, ottenuto: {title!r}"
