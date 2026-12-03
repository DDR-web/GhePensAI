"""
Test — LLMRefiner Dual-Layer Anti-Hallucination Guardrail
===========================================================
Strategia di test:
  - Tutti i test usano oggetti sintetici (nessun modello ML, nessuna rete).
  - LLMRefiner._call_lm_studio() viene sostituita con unittest.mock.patch.
  - I test verificano il comportamento del Layer 1 (prompt/lingua) e del
    Layer 2 (guardrail word-count sezione-per-sezione) in isolamento.

Copertura:
  _section_blocks():
    TC-SB-1  Documento con due sezioni -> dizionario con 2 entry
    TC-SB-2  Documento senza intestazioni ## -> dizionario vuoto
    TC-SB-3  Intestazione con tag [x 2] -> etichetta senza il tag

  _count_lyric_words():
    TC-CW-1  Riga testo normale -> parole contate correttamente
    TC-CW-2  Riga accordi puri (Am G F) -> 0 parole
    TC-CW-3  Tag strutturale [Strumentale] -> 0 parole
    TC-CW-4  Intestazione ## -> 0 parole
    TC-CW-5  Timestamp *(0:00 - 1:30)* -> 0 parole
    TC-CW-6  Riga mista testo + accordi -> solo parole di testo

  _apply_word_count_guardrail():
    TC-WG-1  Sezione normale (no hallucination) -> blocco LLM mantenuto
    TC-WG-2  Sezione allucinata (2x + 10 soglia superata) -> blocco
             sostituito chirurgicamente col draft originale
    TC-WG-3  Sezione strumentale vuota con hallucination -> blocco ripristinato
    TC-WG-4  Documento senza sezioni (testo piatto) -> ritorna refined invariato

  _validate_section_structure():
    TC-VS-1  Tutte le sezioni presenti -> refined mantenuto
    TC-VS-2  Sezione mancante nel refined -> fallback completo al draft

  refine() integrazione:
    TC-RI-1  LLM restituisce hallucination su Assolo -> Assolo ripristinato
    TC-RI-2  LLM cancella una sezione -> fallback completo al draft
    TC-RI-3  LLM restituisce [LANGUAGE: EN] -> language aggiornato e rimosso
    TC-RI-4  LLM risposta vuota -> draft originale restituito
    TC-RI-5  llm_enabled=False -> draft originale restituito immediatamente
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from ghepensai.aggregator.structure import LLMRefiner, StructureConfig
from ghepensai.models import SongSection, SongSheet


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_refiner(enabled: bool = True) -> LLMRefiner:
    cfg = StructureConfig(llm_enabled=enabled)
    return LLMRefiner(cfg)


def _make_sheet(*labels: str) -> SongSheet:
    sections = [
        SongSection(label=lbl, start_time=float(i * 10), end_time=float(i * 10 + 10), lines=[])
        for i, lbl in enumerate(labels)
    ]
    return SongSheet(
        title="Test Song",
        bpm=120.0,
        duration_seconds=float(len(labels) * 10),
        language="it",
        sections=sections,
    )


# ---------------------------------------------------------------------------
# TC-SB: _section_blocks()
# ---------------------------------------------------------------------------


class TestSectionBlocks:

    def test_tc_sb_1_two_sections(self):
        text = "## Intro\nriga intro\n\n## Strofa A\nriga strofa"
        blocks = LLMRefiner._section_blocks(text)
        assert "intro" in blocks
        assert "strofa a" in blocks
        assert len(blocks) == 2

    def test_tc_sb_2_no_headers(self):
        text = "riga senza header\naltra riga"
        blocks = LLMRefiner._section_blocks(text)
        assert blocks == {}

    def test_tc_sb_3_header_with_repeat_tag(self):
        text = "## Ritornello [x 2]\ntesto"
        blocks = LLMRefiner._section_blocks(text)
        assert "ritornello" in blocks
        assert "ritornello [x 2]" not in blocks

    def test_tc_sb_4_content_grouped_under_section(self):
        text = "## Strofa A\nriga 1\nriga 2\nriga 3\n\n## Ritornello\nriga ritornello"
        blocks = LLMRefiner._section_blocks(text)
        assert "riga 1" in blocks["strofa a"]
        assert "riga 2" in blocks["strofa a"]
        assert "riga ritornello" in blocks["ritornello"]


# ---------------------------------------------------------------------------
# TC-CW: _count_lyric_words()
# ---------------------------------------------------------------------------


class TestCountLyricWords:

    def test_tc_cw_1_normal_lyric_line(self):
        block = "## Strofa A\nOggi cammino per strade vuote"
        assert LLMRefiner._count_lyric_words(block) == 5

    def test_tc_cw_2_chord_line_only(self):
        block = "## Strofa A\nAm G F"
        assert LLMRefiner._count_lyric_words(block) == 0

    def test_tc_cw_3_structural_tag(self):
        block = "## Assolo\nF#m D Bm\n[Assolo]"
        assert LLMRefiner._count_lyric_words(block) == 0

    def test_tc_cw_4_header_line(self):
        block = "## Strofa A"
        assert LLMRefiner._count_lyric_words(block) == 0

    def test_tc_cw_5_timestamp_line(self):
        block = "## Intro\n*(0:00 - 0:30)*"
        assert LLMRefiner._count_lyric_words(block) == 0

    def test_tc_cw_6_mixed_lyric_and_chords(self):
        block = "## Strofa A\nAm              G\nOggi cammino per strade vuote"
        assert LLMRefiner._count_lyric_words(block) == 5

    def test_tc_cw_7_empty_instrumental_section(self):
        block = "## Assolo\nF#m   D   Bm\n[Assolo]"
        assert LLMRefiner._count_lyric_words(block) == 0

    def test_tc_cw_8_repeat_tag_not_counted(self):
        block = "## Ritornello\nE tu non ci sei\n[x 2]"
        count = LLMRefiner._count_lyric_words(block)
        assert count == 4  # "E" matches chord pattern -> escluso; "tu non ci sei" = 4 parole


# ---------------------------------------------------------------------------
# TC-WG: _apply_word_count_guardrail()
# ---------------------------------------------------------------------------


class TestWordCountGuardrail:

    def test_tc_wg_1_normal_section_kept(self):
        draft = "## Strofa A\nOggi cammino per strade vuote"
        refined = "## Strofa A\nOggi cammino per strade vuote."
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert result == refined

    def test_tc_wg_2_hallucinated_section_replaced(self):
        draft = "## Strofa A\nOggi cammino"  # 2 parole -> soglia = 2*2+10 = 14
        hallucinated_text = " ".join(["parola"] * 25)
        refined = f"## Strofa A\n{hallucinated_text}"
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert "Oggi cammino" in result

    def test_tc_wg_3_instrumental_with_hallucination_replaced(self):
        draft = "## Strofa A\nOggi cammino\n\n## Assolo\nAm G\n[Assolo]"
        hallucinated_assolo = "## Assolo\nE tu non ci sei piu non ci sei piu ancora e ancora"
        refined = "## Strofa A\nOggi cammino\n\n" + hallucinated_assolo
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert "[Assolo]" in result
        assert "E tu non ci sei" not in result

    def test_tc_wg_4_no_sections_returns_refined(self):
        draft = "testo piatto senza header"
        refined = "testo piatto senza header raffinato"
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert result == refined

    def test_tc_wg_5_at_threshold_boundary_not_patched(self):
        # draft: 2 parole -> soglia = 14; refined con esattamente 14 parole: non supera
        draft = "## Strofa A\nDue parole"
        fourteen_words = " ".join(["w"] * 14)
        refined = f"## Strofa A\n{fourteen_words}"
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert result == refined  # 14 > 14 e False

    def test_tc_wg_6_above_threshold_by_one_triggers_patch(self):
        draft = "## Strofa A\nDue parole"  # 2 parole -> soglia = 14
        fifteen_words = " ".join(["w"] * 15)
        refined = f"## Strofa A\n{fifteen_words}"
        refiner = _make_refiner()
        result = refiner._apply_word_count_guardrail(draft, refined)
        assert "Due parole" in result


# ---------------------------------------------------------------------------
# TC-VS: _validate_section_structure()
# ---------------------------------------------------------------------------


class TestValidateSectionStructure:

    def test_tc_vs_1_all_sections_present(self):
        sheet = _make_sheet("Intro", "Strofa A", "Assolo")
        draft = "## Intro\n...\n\n## Strofa A\n...\n\n## Assolo\n..."
        refined = "## Intro\n...\n\n## Strofa A\n...\n\n## Assolo\n..."
        refiner = _make_refiner()
        result = refiner._validate_section_structure(draft, refined, sheet)
        assert result == refined

    def test_tc_vs_2_missing_section_triggers_fallback(self):
        sheet = _make_sheet("Intro", "Strofa A", "Assolo")
        draft = "## Intro\n...\n\n## Strofa A\n...\n\n## Assolo\n..."
        refined = "## Intro\n...\n\n## Strofa A\n..."
        refiner = _make_refiner()
        result = refiner._validate_section_structure(draft, refined, sheet)
        assert result == draft
        assert "## Assolo" in result

    def test_tc_vs_3_case_insensitive_matching(self):
        sheet = _make_sheet("Assolo")
        draft = "## Assolo\n..."
        refined = "## ASSOLO\n..."
        refiner = _make_refiner()
        result = refiner._validate_section_structure(draft, refined, sheet)
        assert result == refined  # match case-insensitive -> refined mantenuto


# ---------------------------------------------------------------------------
# TC-RI: refine() integrazione end-to-end
# ---------------------------------------------------------------------------


class TestRefineIntegration:

    def test_tc_ri_1_hallucination_on_assolo_surgically_fixed(self):
        sheet = _make_sheet("Strofa A", "Assolo")
        draft = (
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino per strade vuote\n\n"
            "## Assolo\n*(4:31 - 5:00)*\nAm G F\n[Assolo]"
        )
        hallucinated_text = " ".join(["lyric"] * 25)
        llm_output = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino per strade vuote.\n\n"
            f"## Assolo\n*(4:31 - 5:00)*\n{hallucinated_text}"
        )
        refiner = _make_refiner()
        with patch.object(LLMRefiner, "_call_lm_studio", return_value=llm_output):
            result = refiner.refine(draft, song_sheet=sheet)
        assert "[Assolo]" in result
        assert "lyric lyric lyric" not in result
        assert "strade vuote." in result
        assert "[LANGUAGE:" not in result

    def test_tc_ri_2_missing_section_triggers_full_fallback(self):
        sheet = _make_sheet("Strofa A", "Assolo")
        draft = (
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino\n\n"
            "## Assolo\n*(4:31 - 5:00)*\nAm G F\n[Assolo]"
        )
        llm_output = "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino"
        refiner = _make_refiner()
        with patch.object(LLMRefiner, "_call_lm_studio", return_value=llm_output):
            result = refiner.refine(draft, song_sheet=sheet)
        expected = (
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino.\n\n"
            "## Assolo\n*(4:31 - 5:00)*\nAm G F\n[Assolo]"
        )
        assert result == expected
        assert "## Assolo" in result

    def test_tc_ri_3_language_directive_applied_and_removed(self):
        sheet = _make_sheet("Strofa A")
        draft = "## Strofa A\n*(0:00 - 0:30)*\nToday I walk"
        llm_output = "[LANGUAGE: EN]\n## Strofa A\n*(0:00 - 0:30)*\nToday I walk"
        refiner = _make_refiner()
        with patch.object(LLMRefiner, "_call_lm_studio", return_value=llm_output):
            result = refiner.refine(draft, song_sheet=sheet)
        assert sheet.language == "en"
        assert "[LANGUAGE:" not in result
        assert "Today I walk" in result

    def test_tc_ri_4_empty_llm_response_returns_draft(self):
        sheet = _make_sheet("Strofa A")
        draft = "## Strofa A\nOggi cammino"
        refiner = _make_refiner()
        with patch.object(LLMRefiner, "_call_lm_studio", return_value="   "):
            result = refiner.refine(draft, song_sheet=sheet)
        assert result == draft

    def test_tc_ri_5_llm_disabled_returns_draft_immediately(self):
        refiner = _make_refiner(enabled=False)
        draft = "## Strofa A\nOggi cammino"
        result = refiner.refine(draft)
        assert result == draft

    def test_tc_ri_6_llm_exception_returns_draft(self):
        sheet = _make_sheet("Strofa A")
        draft = "## Strofa A\nOggi cammino"
        refiner = _make_refiner()
        with patch.object(
            LLMRefiner, "_call_lm_studio",
            side_effect=ConnectionError("LM Studio non raggiungibile"),
        ):
            result = refiner.refine(draft, song_sheet=sheet)
        assert result == draft

    def test_tc_ri_7_clean_llm_output_fully_preserved(self):
        sheet = _make_sheet("Strofa A", "Ritornello")
        draft = (
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino per strade vuote\n\n"
            "## Ritornello\n*(0:30 - 1:00)*\nE tu non ci sei"
        )
        llm_output = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n*(0:00 - 0:30)*\nOggi cammino per le strade vuote\n\n"
            "## Ritornello\n*(0:30 - 1:00)*\nE tu non ci sei ancora"
        )
        refiner = _make_refiner()
        with patch.object(LLMRefiner, "_call_lm_studio", return_value=llm_output):
            result = refiner.refine(draft, song_sheet=sheet)
        assert "per strade vuote." in result
        assert "E tu non ci sei." in result
        assert "per le strade vuote" not in result
        assert "ancora" not in result
        assert "[LANGUAGE:" not in result
