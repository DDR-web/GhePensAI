"""
GhePensAI Studio v3.0 — ChordPro (.cho) Renderer
================================================
Esporta un `SongSheet` nel formato standard aperto **ChordPro** (`.cho`),
compatibile con app da palco, tablet e software per band (OnSong, MobileSheets,
SongBook, ChordPro CLI).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ghepensai.models import AlignedLine, SongSection, SongSheet


class ChordProRenderer:
    """Converte un `SongSheet` in formato standard ChordPro (`.cho`)."""

    def render(self, song_sheet: SongSheet) -> str:
        out: list[str] = [
            f"{{title: {song_sheet.title}}}",
            f"{{tempo: {song_sheet.bpm:.0f}}}",
        ]
        if song_sheet.estimated_key:
            out.append(f"{{key: {song_sheet.estimated_key}}}")
        if song_sheet.language:
            out.append(f"{{meta: language {song_sheet.language.upper()}}}")
        out.append("")

        for section in song_sheet.sections:
            out.extend(self._render_section(section))
            out.append("")

        return "\n".join(out).rstrip() + "\n"

    def save(self, song_sheet: SongSheet, output_path: str | Path) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.render(song_sheet), encoding="utf-8")
        return p.resolve()

    def _render_section(self, section: SongSection) -> list[str]:
        clean_label = (
            section.label.replace(" __INSTRUMENTAL_ZONE__", "")
            .replace("__INSTRUMENTAL_ZONE__", "")
            .strip()
        )
        clean_label = re.sub(r"\s*\[\s*[x×]\s*\d+\s*\]", "", clean_label).strip()
        low = clean_label.lower()

        is_chorus = "ritornello" in low or "chorus" in low
        is_bridge = "ponte" in low or "bridge" in low
        is_verse = "strofa" in low or "verse" in low

        lines: list[str] = []
        if is_chorus:
            lines.append(f"{{start_of_chorus: {clean_label}}}")
        elif is_bridge:
            lines.append(f"{{start_of_bridge: {clean_label}}}")
        elif is_verse:
            lines.append(f"{{start_of_verse: {clean_label}}}")
        else:
            lines.append(f"{{comment: {clean_label}}}")

        for aligned_line in section.lines:
            lines.append(self._render_inline_line(aligned_line))

        if is_chorus:
            lines.append("{end_of_chorus}")
        elif is_bridge:
            lines.append("{end_of_bridge}")
        elif is_verse:
            lines.append("{end_of_verse}")

        return lines

    @staticmethod
    def _render_inline_line(line: AlignedLine) -> str:
        text = line.clean_line_text
        if not line.chords_above:
            return text

        # Per righe puramente strumentali stampa la progressione tra parentesi quadre
        if text.startswith("["):
            chords_seq = " ".join(f"[{c}]" for c in line.chords_above)
            return f"{chords_seq}  {{comment: {text.strip('[]')}}}"

        pairs = sorted(
            zip(line.chord_positions, line.chords_above),
            key=lambda x: x[0],
        )

        result_parts: list[str] = []
        cursor = 0
        for pos, chord in pairs:
            safe_pos = max(cursor, min(pos, len(text)))
            if safe_pos > cursor:
                result_parts.append(text[cursor:safe_pos])
            result_parts.append(f"[{chord}]")
            cursor = safe_pos
        if cursor < len(text):
            result_parts.append(text[cursor:])
        return "".join(result_parts)


def render_chordpro(
    song_sheet: SongSheet,
    output_path: Optional[str | Path] = None,
) -> str:
    renderer = ChordProRenderer()
    if output_path is not None:
        renderer.save(song_sheet, output_path)
    return renderer.render(song_sheet)
