"""
GhePensAI — Fase 4: Markdown Renderer
=======================================
Responsabilità:
  - Convertire un SongSheet in un documento Markdown leggibile ed elegante,
    seguendo la convenzione dei canzonieri musicali italiani (chord chart).
  - Posizionare gli accordi esattamente sopra la sillaba corrispondente
    tramite il metodo AlignedLine.render_chord_line() definito in models.py.
  - Gestire le sezioni strumentali con formattazione dedicata.
  - Aggiungere i tag di ripetizione [× N] per le sezioni ripetute.
  - Produrre anche un output plain-text (senza Markdown) per uso in altri
    sistemi (es. invio all'LLM refiner, CLI verbose).

Formato di output:
  # 🎵 Titolo Brano
  **BPM:** 128 | **Tonalità:** Am | **Durata:** 3:42

  ---

  ## Intro
  *(0:00 – 0:16)*

  Am       G        F        E
  [Strumentale]

  ---

  ## Strofa A
  *(0:16 – 0:48)*

  Am              G
  Oggi cammino per strade vuote

  F                    E
  il vento porta via le tue parole

  ---

  ## Ritornello
  *(0:48 – 1:20)*

  F          G          Am
  E tu non ci sei più, non ci sei più

  [× 2]

  ---
  *Generato da GhePensAI — 2026-07-09*
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from ghepensai.models import AlignedLine, SongSection, SongSheet

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configurazione renderer
# ---------------------------------------------------------------------------


@dataclass
class RendererConfig:
    """
    Parametri di configurazione per MarkdownRenderer.

    Attributes:
        show_repeat_tags:  Se True, aggiunge [× N] per sezioni ripetute (N≥2).
        show_timestamps:   Se True, mostra *(M:SS – M:SS)* sotto ogni titolo sezione.
        show_chord_lines:  Se True, stampa la riga accordi sopra il testo.
                           False utile per generare testo-solo.
        section_separator: Separatore tra sezioni. Default "---".
        instrumental_marker: Marker per sezioni senza voce rilevata da Whisper.
        empty_chord_rows:  Se False, salta le righe accordi vuote (linee senza accordi).
        footer_text:       Testo del footer finale (None = usa default).
    """
    show_repeat_tags:     bool          = True
    show_timestamps:      bool          = True
    show_chord_lines:     bool          = True
    section_separator:    str           = "---"
    instrumental_marker:  str           = "[Strumentale]"
    empty_chord_rows:     bool          = False
    footer_text:          Optional[str] = None


# ---------------------------------------------------------------------------
# MarkdownRenderer
# ---------------------------------------------------------------------------


class MarkdownRenderer:
    """
    Converte un SongSheet in Markdown o plain-text per il canzoniere.

    La classe è stateless: ogni chiamata a render() è indipendente.

    Uso tipico:
        renderer  = MarkdownRenderer()
        markdown  = renderer.render(song_sheet)
        Path("output/canzoniere.md").write_text(markdown, encoding="utf-8")
    """

    def __init__(self, cfg: Optional[RendererConfig] = None) -> None:
        self.cfg = cfg or RendererConfig()

    # ── Metodo pubblico principale ─────────────────────────────────────────

    def render(self, song_sheet: SongSheet) -> str:
        """
        Produce il Markdown completo del canzoniere.

        Args:
            song_sheet: SongSheet output di StructureDetector.

        Returns:
            Stringa Markdown UTF-8 pronta per essere salvata su disco.
        """
        lines: list[str] = []

        # ── Intestazione documento ────────────────────────────────────────
        lines.extend(self._render_header(song_sheet))

        # ── Sezioni ───────────────────────────────────────────────────────
        seen_section_labels: dict[str, int] = {}   # label → prima occorrenza index
        rendered_sections: list[str] = []

        for section in song_sheet.sections:
            section_md = self._render_section(section, seen_section_labels)
            rendered_sections.append(section_md)

        lines.append("")
        for section_md in rendered_sections:
            lines.append(self.cfg.section_separator)
            lines.append("")
            lines.append(section_md)

        # ── Footer ─────────────────────────────────────────────────────────
        lines.append(self.cfg.section_separator)
        lines.append("")
        lines.append(self._render_footer(song_sheet))

        result = "\n".join(lines)
        logger.info(
            "✓ Markdown renderizzato: %d sezioni  %d caratteri",
            len(song_sheet.sections),
            len(result),
        )
        return result

    def save(
        self,
        song_sheet: SongSheet,
        output_path: str | Path,
        encoding: str = "utf-8",
    ) -> Path:
        """
        Renderizza e salva il canzoniere su file.

        Args:
            song_sheet:   SongSheet da renderizzare.
            output_path:  Percorso del file di destinazione.
            encoding:     Encoding del file (default UTF-8).

        Returns:
            Path assoluto del file salvato.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        markdown = self.render(song_sheet)
        output_path.write_text(markdown, encoding=encoding)
        logger.info("Canzoniere salvato: %s (%d byte)", output_path, len(markdown.encode()))
        return output_path.resolve()

    # ── Sezioni di rendering ──────────────────────────────────────────────

    def _render_header(self, song_sheet: SongSheet) -> list[str]:
        """
        Produce l'intestazione del documento con titolo e metadati.

        Formato:
            # 🎵 Titolo Brano
            **BPM:** 128 | **Tonalità:** Am | **Durata:** 3:42
        """
        lines = [
            f"# 🎵 {song_sheet.title}",
        ]

        # Riga metadati
        meta_parts = [f"**BPM:** {song_sheet.bpm:.0f}"]
        if song_sheet.estimated_key:
            meta_parts.append(f"**Tonalità:** {song_sheet.estimated_key}")
        meta_parts.append(f"**Durata:** {self._format_time(song_sheet.duration_seconds)}")
        if song_sheet.language and song_sheet.language != "it":
            meta_parts.append(f"**Lingua:** {song_sheet.language.upper()}")

        lines.append(" | ".join(meta_parts))
        return lines

    def _render_section(
        self,
        section: SongSection,
        seen_labels: dict[str, int],
    ) -> str:
        """
        Renderizza una singola sezione del brano.

        Gestisce:
          - Intestazione sezione con timestamp.
          - Linee accordo-testo interleaved.
          - Sezioni strumentali (label "[Strumentale]" / "[Assolo]").
          - Tag [× N] per sezioni ripetute (se show_repeat_tags=True).

        Args:
            section:     SongSection da renderizzare.
            seen_labels: Dizionario delle sezioni già viste (mutato in-place).

        Returns:
            Stringa Markdown della singola sezione (senza il separatore "---").
        """
        lines: list[str] = []

        # ── Titolo sezione ────────────────────────────────────────────────
        clean_label = section.label.replace(" __INSTRUMENTAL_ZONE__", "").replace("__INSTRUMENTAL_ZONE__", "").rstrip()
        import re
        clean_label = re.sub(r"\s*\[\s*[x×]\s*\d+\s*\]", "", clean_label).strip()
        lines.append(f"## {clean_label}")

        if self.cfg.show_timestamps:
            t_start = self._format_time(section.start_time)
            t_end   = self._format_time(section.end_time)
            lines.append(f"*({t_start} – {t_end})*")

        lines.append("")

        # ── Linee della sezione ───────────────────────────────────────────
        for aligned_line in section.lines:
            line_md = self._render_aligned_line(aligned_line)
            lines.extend(line_md)
            lines.append("")   # riga vuota tra linee per leggibilità

        # ── Tag di ripetizione ────────────────────────────────────────────
        if self.cfg.show_repeat_tags and section.repeat_count >= 2:
            # Aggiungi il tag solo alla prima occorrenza di questa label
            first_occurrence = seen_labels.get(clean_label) is None
            if first_occurrence:
                seen_labels[clean_label] = 1
                lines.append(f"[× {section.repeat_count}]")
                lines.append("")

        return "\n".join(lines)

    def _render_aligned_line(self, aligned_line: AlignedLine) -> list[str]:
        """
        Produce le righe Markdown per una singola AlignedLine:
          [riga accordi opzionale]
          riga testo

        Per le linee strumentali (es. "[Strumentale]", "[Assolo]"):
          Am       G        F
          [Strumentale]

        Returns:
            Lista di stringhe (0, 1 o 2 elementi a seconda degli accordi presenti).
        """
        result: list[str] = []

        # ── Riga accordi ──────────────────────────────────────────────────
        if self.cfg.show_chord_lines:
            if aligned_line.clean_line_text.startswith("[") and len(aligned_line.chords_above) > 8:
                for c_idx in range(0, len(aligned_line.chords_above), 8):
                    result.append("   ".join(aligned_line.chords_above[c_idx : c_idx + 8]))
            else:
                chord_line = aligned_line.render_chord_line()
                if chord_line or self.cfg.empty_chord_rows:
                    result.extend(chord_line.splitlines() or [""])

        # ── Riga testo ────────────────────────────────────────────────────
        result.append(aligned_line.clean_line_text)
        return result

    # ── Footer ────────────────────────────────────────────────────────────

    def _render_footer(self, song_sheet: SongSheet) -> str:
        """
        Produce il footer del documento con timestamp di generazione.

        Usa song_sheet.generated_at se disponibile, altrimenti la data corrente.
        """
        if self.cfg.footer_text:
            return f"*{self.cfg.footer_text}*"

        if song_sheet.generated_at:
            try:
                date_str = song_sheet.generated_at[:10]
            except (IndexError, TypeError):
                date_str = datetime.now().strftime("%Y-%m-%d")
        else:
            date_str = datetime.now().strftime("%Y-%m-%d")

        return f"*Generato da GhePensAI — {date_str}*"

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _format_time(seconds: float) -> str:
        """
        Formatta i secondi nel formato M:SS del canzoniere.

        Examples:
            0   → "0:00"
            90  → "1:30"
            222 → "3:42"
        """
        if seconds < 0:
            seconds = 0.0
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}:{s:02d}"


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def render_markdown(
    song_sheet:        SongSheet,
    output_path:       Optional[str | Path] = None,
    show_repeat_tags:  bool = True,
    show_timestamps:   bool = True,
) -> str:
    """
    Entry point semplificato per il rendering Markdown.

    Args:
        song_sheet:       SongSheet da StructureDetector.
        output_path:      Se fornito, salva il file in quella posizione.
        show_repeat_tags: Aggiunge tag [× N] per sezioni ripetute.
        show_timestamps:  Mostra timestamp *(M:SS – M:SS)* per ogni sezione.

    Returns:
        Stringa Markdown del canzoniere completo.
    """
    cfg      = RendererConfig(show_repeat_tags=show_repeat_tags, show_timestamps=show_timestamps)
    renderer = MarkdownRenderer(cfg)

    if output_path:
        renderer.save(song_sheet, output_path)

    return renderer.render(song_sheet)
