"""
Test — ghepensai.aggregator (aligner, structure, renderer)
============================================================
Strategia:
  - Tutti i test usano oggetti Pydantic costruiti a mano (sintetici).
    Nessun file audio, nessun modello ML, nessuna chiamata a Ollama.
  - I mock di Ollama sono gestiti con unittest.mock.patch per isolare
    LLMRefiner.refine() dal network.
  - I test coprono:
      · Allineatore (aligner.py):
          EC-1 gap strumentale breve → nessuna linea aggiunta
          EC-1 gap strumentale lungo → linea [Strumentale]
          EC-1 gap ≥ assolo_threshold → linea [Assolo]
          EC-2 accordo sub-parola → posizione frazionata
          EC-3 trascrizione vuota → unica linea strumentale
          Accordo prima delle parole → posizione 0
          Deduplicazione posizioni troppo vicine
          Linea a singola parola con accordo multiplo

      · Structure Detector (structure.py):
          SSM diagonale = 1.0
          Jaccard corretto su fingerprint noti
          Cluster di chunk identici → stessa sezione
          Chunk con fingerprint vuoto vs non vuoto → sim = 0
          Label "Ritornello" per cluster più ripetuto
          Label "Intro" per primo chunk senza lyrics
          Label "Ponte" per cluster isolato nel mezzo
          SongSheet con sections ordinate

      · LLMRefiner:
          llm_enabled=False → restituisce bozza invariata
          Ollama mock risposta OK → restituisce raffinato
          Ollama mock risposta vuota → restituisce bozza originale
          Ollama lancia eccezione → fail-safe, bozza originale

      · Renderer (renderer.py):
          Titolo nel header
          BPM nel header
          Tonalità nel header
          Durata formato M:SS
          Sezioni con intestazione ##
          Timestamp *(M:SS – M:SS)* presenti
          Tag [× 2] per ritornello ripetuto
          Nessun tag [× 1] per sezioni non ripetute
          Riga accordi sopra testo
          Sezioni strumentali con label [Strumentale]
          Footer con data
          save() crea il file correttamente
          Renderer con show_repeat_tags=False → nessun tag
          Renderer con show_timestamps=False → no timestamp
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ghepensai.aggregator.aligner import (
    AlignerConfig,
    ChordTextAligner,
    _LineSegment,
    align_chords_to_text,
)
from ghepensai.aggregator.renderer import (
    MarkdownRenderer,
    RendererConfig,
    render_markdown,
)
from ghepensai.aggregator.pdf_renderer import PDFRenderer
from ghepensai.aggregator.structure import (
    LLMRefiner,
    StructureConfig,
    StructureDetector,
    detect_structure,
)
from ghepensai.models import (
    AlignedLine,
    ChordEvent,
    ChordTimeline,
    SongSection,
    SongSheet,
    Transcript,
    WordEvent,
)


# ===========================================================================
# Helpers / Builders
# ===========================================================================


def make_word(text: str, start: float, end: float, prob: float = 0.95) -> WordEvent:
    return WordEvent(start_time=start, end_time=end, text=text, probability=prob)


def make_chord(label: str, start: float, end: float, conf: float = 0.85) -> ChordEvent:
    return ChordEvent(start_time=start, end_time=end, chord_label=label, confidence=conf)


def make_chord_timeline(
    events: list[ChordEvent],
    bpm: float = 120.0,
    key: str = "Am",
) -> ChordTimeline:
    return ChordTimeline(bpm=bpm, estimated_key=key, events=events)


def make_transcript(words: list[WordEvent]) -> Transcript:
    raw_text = " ".join(w.text for w in words)
    return Transcript(language="it", language_probability=0.98, words=words, raw_text=raw_text)


def make_aligned_line(
    text: str,
    start: float,
    end: float,
    chords: list[str] | None = None,
    positions: list[int] | None = None,
) -> AlignedLine:
    return AlignedLine(
        line_text=text,
        start_time=start,
        end_time=end,
        chords_above=chords or [],
        chord_positions=positions or [],
    )


def make_song_sheet(
    sections: list[SongSection],
    bpm: float = 120.0,
    key: str = "Am",
    title: str = "Test Song",
    duration: float = 180.0,
) -> SongSheet:
    return SongSheet(
        title=title,
        bpm=bpm,
        estimated_key=key,
        duration_seconds=duration,
        sections=sections,
        generated_at="2026-07-09T12:00:00",
    )


def make_section(
    label: str,
    lines: list[AlignedLine],
    start: float = 0.0,
    end: float = 30.0,
    repeat_count: int = 1,
) -> SongSection:
    return SongSection(
        label=label,
        start_time=start,
        end_time=end,
        lines=lines,
        repeat_count=repeat_count,
    )


# ===========================================================================
# TEST: ChordTextAligner — Word Grouping
# ===========================================================================


class TestWordGrouping:

    def _make_aligner(self, gap: float = 0.8, max_chars: int = 60) -> ChordTextAligner:
        return ChordTextAligner(AlignerConfig(gap_threshold=gap, max_chars_per_line=max_chars))

    def test_single_word_creates_one_line(self):
        words = [make_word("ciao", 1.0, 1.5)]
        aligner = self._make_aligner()
        groups = aligner._group_words(words)
        assert len(groups) == 1
        assert groups[0].text == "ciao"

    def test_words_within_gap_threshold_in_same_line(self):
        words = [
            make_word("oggi", 0.0, 0.5),
            make_word("piove", 0.6, 1.0),   # gap = 0.1s < 0.8 threshold
        ]
        groups = ChordTextAligner()._group_words(words)
        assert len(groups) == 1
        assert "oggi" in groups[0].text
        assert "piove" in groups[0].text

    def test_large_gap_creates_two_lines(self):
        words = [
            make_word("oggi", 0.0, 0.5),
            make_word("domani", 3.0, 3.5),   # gap = 2.5s >> 0.8
        ]
        groups = ChordTextAligner()._group_words(words)
        assert len(groups) == 2

    def test_max_chars_splits_long_line(self):
        words = [
            make_word("a" * 30, 0.0, 1.0),
            make_word("b" * 30, 1.1, 2.0),   # gap < threshold ma troppo lungo
        ]
        aligner = ChordTextAligner(AlignerConfig(max_chars_per_line=40))
        groups = aligner._group_words(words)
        assert len(groups) >= 2

    def test_empty_words_returns_empty(self):
        groups = ChordTextAligner()._group_words([])
        assert groups == []

    def test_line_start_end_times_correct(self):
        words = [
            make_word("a", 1.0, 1.5),
            make_word("b", 1.6, 2.0),
        ]
        groups = ChordTextAligner()._group_words(words)
        assert groups[0].start_time == pytest.approx(1.0)
        assert groups[0].end_time   == pytest.approx(2.0)


# ===========================================================================
# TEST: ChordTextAligner — Edge Case 1 (Sezioni Strumentali)
# ===========================================================================


class TestInstrumentalGaps:

    def _simple_timeline(self, song_end: float = 20.0) -> ChordTimeline:
        return make_chord_timeline([
            make_chord("Am", 0.0, 4.0),
            make_chord("G",  4.0, 8.0),
            make_chord("F",  8.0, 12.0),
            make_chord("E",  12.0, song_end),
        ])

    def test_short_gap_not_labeled_instrumental(self):
        """Un gap < min_instrumental_gap non deve generare una linea strumentale."""
        words = [
            make_word("ciao", 1.0, 1.5),
            make_word("mondo", 2.0, 2.5),   # gap = 0.5s < 2.0
        ]
        transcript = make_transcript(words)
        # song_end=2.5: usiamo una timeline ad-hoc corta per non violare end_time > start_time
        timeline   = make_chord_timeline([
            make_chord("Am", 0.0, 1.5),
            make_chord("G",  1.5, 2.5),
        ])

        cfg     = AlignerConfig(min_instrumental_gap=2.0)
        aligned = ChordTextAligner(cfg).align(timeline, transcript)

        instr_lines = [l for l in aligned if l.line_text.startswith("[")]
        assert len(instr_lines) == 0

    def test_long_gap_inserts_strumentale(self):
        """EC-1: Un gap prolungato deve generare una linea [Strumentale]."""
        words = [
            make_word("verso", 1.0, 2.0),
            make_word("finale", 10.0, 11.0),   # gap = 8s (ma < assolo_threshold=8)
        ]
        transcript = make_transcript(words)
        timeline   = self._simple_timeline(song_end=15.0)

        cfg     = AlignerConfig(min_instrumental_gap=2.0, assolo_threshold=8.0)
        aligned = ChordTextAligner(cfg).align(timeline, transcript)

        instr_labels = [l.line_text for l in aligned if l.line_text.startswith("[")]
        assert any("[Strumentale]" in lbl or "[Assolo]" in lbl for lbl in instr_labels), (
            f"Attesa almeno una linea strumentale, trovate: {instr_labels}"
        )

    def test_very_long_gap_labeled_assolo(self):
        """EC-1: Gap ≥ assolo_threshold deve ricevere label [Assolo]."""
        words = [
            make_word("inizio", 0.5, 1.0),
            make_word("fine",   15.0, 15.5),   # gap = 14s ≥ 8s
        ]
        transcript = make_transcript(words)
        timeline   = make_chord_timeline([
            make_chord("Am", 0.0, 1.0),
            make_chord("G",  1.0, 15.0),
            make_chord("F",  15.0, 20.0),
        ])

        cfg     = AlignerConfig(min_instrumental_gap=2.0, assolo_threshold=8.0)
        aligned = ChordTextAligner(cfg).align(timeline, transcript)

        assolo_lines = [l for l in aligned if "[Assolo]" in l.line_text]
        assert len(assolo_lines) >= 1, (
            f"Atteso [Assolo], trovate linee: {[l.line_text for l in aligned]}"
        )

    def test_ec3_empty_transcript_all_instrumental(self):
        """EC-3: Trascrizione vuota → unica linea [Strumentale] per l'intero brano."""
        transcript = make_transcript([])
        timeline   = self._simple_timeline()

        aligned = ChordTextAligner().align(timeline, transcript)

        assert len(aligned) == 1
        assert "[Strumentale]" in aligned[0].line_text

    def test_no_chords_in_gap_no_instrumental_line(self):
        """Se il gap non ha accordi, non deve essere aggiunta una linea strumentale."""
        words = [
            make_word("a", 0.5, 1.0),
            make_word("b", 10.0, 10.5),   # gap lungo, ma nessun accordo nel gap
        ]
        transcript = make_transcript(words)
        timeline   = make_chord_timeline([
            make_chord("Am", 0.0, 1.0),   # finisce a 1.0, non entra nel gap [1.0, 10.0]
            make_chord("G",  10.0, 11.0), # inizia a 10.0, non entra nel gap [1.0, 10.0]
        ])

        cfg     = AlignerConfig(min_instrumental_gap=2.0)
        aligned = ChordTextAligner(cfg).align(timeline, transcript)

        instr_labels = [l.line_text for l in aligned if l.line_text.startswith("[")]
        assert len(instr_labels) == 0


# ===========================================================================
# TEST: ChordTextAligner — Edge Case 2 (Accordi sub-parola)
# ===========================================================================


class TestSubWordChordPosition:

    def test_chord_at_start_of_word_maps_to_word_offset(self):
        """Un accordo che inizia esattamente con la parola → posizione = offset parola."""
        words = [
            make_word("hello", 0.0, 1.0),
            make_word("world", 1.5, 2.5),
        ]
        transcript = make_transcript(words)
        timeline   = make_chord_timeline([
            make_chord("Am", 0.0, 2.5),
            make_chord("G",  1.5, 2.5),   # inizia esattamente con "world"
        ])

        aligned = ChordTextAligner().align(timeline, transcript)
        assert len(aligned) > 0
        first_line = aligned[0]
        if first_line.chords_above:
            assert first_line.chord_positions[0] == 0   # Am inizia a colonna 0

    def test_chord_in_middle_of_word_uses_fractional_offset(self):
        """EC-2: Accordo al 50% di una parola di 10 char → posizione ≈ 5."""
        aligner = ChordTextAligner(AlignerConfig(min_overlap_ratio=0.0))

        word = make_word("0123456789", 0.0, 2.0)   # 10 char, 2 secondi
        seg  = _LineSegment(
            words=[word],
            start_time=0.0,
            end_time=2.0,
        )
        chord = make_chord("Em", start=1.0, end=2.0)   # inizia al 50% della parola

        pos = aligner._chord_to_char_position(chord, seg)
        # rel = (1.0 - 0.0) / (2.0 - 0.0) = 0.5 → 0.5 * 10 = 5
        assert pos == 5, f"Atteso 5, trovato {pos}"

    def test_chord_before_all_words_maps_to_zero(self):
        """Accordo che inizia prima della prima parola → posizione 0."""
        aligner = ChordTextAligner()
        word = make_word("ciao", 1.0, 2.0)
        seg  = _LineSegment(words=[word], start_time=1.0, end_time=2.0)
        chord = make_chord("Am", start=0.0, end=1.0)   # t_chord=0 < word.start=1

        pos = aligner._chord_to_char_position(chord, seg)
        assert pos == 0

    def test_chord_after_all_words_maps_to_last_position(self):
        """Accordo dopo tutte le parole → posizione finale (non negativa)."""
        aligner = ChordTextAligner()
        word = make_word("ok", 0.0, 1.0)
        seg  = _LineSegment(words=[word], start_time=0.0, end_time=2.0)
        chord = make_chord("G", start=1.5, end=2.0)   # dopo la parola

        pos = aligner._chord_to_char_position(chord, seg)
        assert pos >= 0

    def test_multiple_chords_in_one_word_different_positions(self):
        """EC-2: Due accordi nella stessa parola lunga → posizioni diverse."""
        aligner = ChordTextAligner(AlignerConfig(min_overlap_ratio=0.0))
        word = make_word("A" * 12, 0.0, 3.0)   # 12 char, 3s
        seg  = _LineSegment(words=[word], start_time=0.0, end_time=3.0)

        chord1 = make_chord("Am", start=0.0, end=1.0)   # 0% → pos 0
        chord2 = make_chord("G",  start=2.0, end=3.0)   # 67% → pos 8

        pos1 = aligner._chord_to_char_position(chord1, seg)
        pos2 = aligner._chord_to_char_position(chord2, seg)

        assert pos2 > pos1, f"Atteso pos2 > pos1, trovato {pos1}, {pos2}"

    def test_instrumental_segment_chord_position_proportional(self):
        """Per segmenti strumentali, gli accordi sono distribuiti proporzionalmente."""
        aligner = ChordTextAligner()
        seg = _LineSegment(
            words=[],
            start_time=0.0,
            end_time=4.0,
            is_instrumental=True,
            instrumental_label="[Strumentale]",
        )
        chord = make_chord("Am", start=2.0, end=3.0)   # al 50% → metà label
        pos   = aligner._chord_to_char_position(chord, seg)
        # [Strumentale] = 14 char; 50% → pos ≈ 7
        label_len = len("[Strumentale]")
        expected  = int(0.5 * label_len)
        assert abs(pos - expected) <= 2, f"Atteso ~{expected}, trovato {pos}"


# ===========================================================================
# TEST: ChordTextAligner — Deduplicazione posizioni
# ===========================================================================


class TestDeduplicatePositions:

    def test_distinct_positions_unchanged(self):
        aligner = ChordTextAligner()
        pairs   = [(0, "Am"), (10, "G"), (20, "F")]
        result  = aligner._deduplicate_positions(pairs)
        assert [p for p, _ in result] == [0, 10, 20]

    def test_overlapping_positions_shifted(self):
        """Se Am(pos=0) e G(pos=1) si sovrappongono, G deve essere spostato."""
        aligner = ChordTextAligner(AlignerConfig(chord_min_spacing_chars=3))
        pairs   = [(0, "Am"), (1, "G")]   # distanza 1 < len("Am")+3 = 5
        result  = aligner._deduplicate_positions(pairs)
        # Am a 0 (len=2), G spostato a 0+2+3 = 5 minimo
        positions = [p for p, _ in result]
        assert positions[1] > positions[0] + len("Am"), (
            f"G deve essere dopo Am: {positions}"
        )

    def test_empty_pairs_returns_empty(self):
        result = ChordTextAligner()._deduplicate_positions([])
        assert result == []

    def test_single_pair_unchanged(self):
        result = ChordTextAligner()._deduplicate_positions([(5, "Em")])
        assert result == [(5, "Em")]

    def test_order_preserved_after_dedup(self):
        """I label devono restare nell'ordine originale (per posizione crescente)."""
        pairs  = [(0, "Am"), (15, "G"), (25, "F")]
        result = ChordTextAligner()._deduplicate_positions(pairs)
        labels = [l for _, l in result]
        assert labels == ["Am", "G", "F"]


# ===========================================================================
# TEST: StructureDetector — SSM
# ===========================================================================


class TestSSM:

    def test_diagonal_is_all_ones(self):
        fingerprints = [
            frozenset(["Am", "G"]),
            frozenset(["F", "E"]),
            frozenset(["Am", "G"]),
        ]
        ssm = StructureDetector._compute_ssm(fingerprints)
        np.testing.assert_allclose(np.diag(ssm), np.ones(3))

    def test_identical_fingerprints_similarity_one(self):
        fp = [frozenset(["Am", "G", "F"]), frozenset(["Am", "G", "F"])]
        ssm = StructureDetector._compute_ssm(fp)
        assert ssm[0, 1] == pytest.approx(1.0)

    def test_disjoint_fingerprints_similarity_zero(self):
        fp = [frozenset(["Am"]), frozenset(["G"])]
        ssm = StructureDetector._compute_ssm(fp)
        assert ssm[0, 1] == pytest.approx(0.0)

    def test_partial_overlap_correct_jaccard(self):
        # |{A,B} ∩ {B,C}| / |{A,B} ∪ {B,C}| = 1/3 ≈ 0.333
        fp  = [frozenset(["A", "B"]), frozenset(["B", "C"])]
        ssm = StructureDetector._compute_ssm(fp)
        assert ssm[0, 1] == pytest.approx(1 / 3, abs=0.01)

    def test_ssm_is_symmetric(self):
        fp = [frozenset(["Am"]), frozenset(["G"]), frozenset(["Am", "G"])]
        ssm = StructureDetector._compute_ssm(fp)
        np.testing.assert_allclose(ssm, ssm.T)

    def test_two_empty_fingerprints_similarity_one(self):
        """Due sezioni senza accordi rilevati devono essere considerate identiche."""
        fp = [frozenset(), frozenset()]
        ssm = StructureDetector._compute_ssm(fp)
        assert ssm[0, 1] == pytest.approx(1.0)

    def test_empty_vs_nonempty_similarity_zero(self):
        fp = [frozenset(), frozenset(["Am"])]
        ssm = StructureDetector._compute_ssm(fp)
        assert ssm[0, 1] == pytest.approx(0.0)


# ===========================================================================
# TEST: StructureDetector — Fingerprint
# ===========================================================================


class TestFingerprint:

    def test_extracts_unique_chords(self):
        lines = [
            make_aligned_line("testo", 0, 1, chords=["Am", "G", "Am"]),
        ]
        fp = StructureDetector._compute_fingerprint(lines)
        assert fp == frozenset(["Am", "G"])

    def test_ignores_empty_chord_label(self):
        lines = [
            make_aligned_line("testo", 0, 1, chords=["Am", "", "G"]),
        ]
        fp = StructureDetector._compute_fingerprint(lines)
        assert "" not in fp

    def test_ignores_no_chord_label(self):
        lines = [
            make_aligned_line("testo", 0, 1, chords=["N", "Am"]),
        ]
        fp = StructureDetector._compute_fingerprint(lines)
        assert "N" not in fp

    def test_ignores_instrumental_labels(self):
        lines = [
            make_aligned_line("[Strumentale]", 0, 1, chords=["[Strumentale]"]),
        ]
        fp = StructureDetector._compute_fingerprint(lines)
        assert all(not c.startswith("[") for c in fp)

    def test_empty_lines_returns_empty_frozenset(self):
        lines = [make_aligned_line("silenzio", 0, 1, chords=[])]
        fp = StructureDetector._compute_fingerprint(lines)
        assert fp == frozenset()





class TestStructureClustering:

    def _make_repeated_lines(
        self,
        chords_a: list[str],
        chords_b: list[str],
        n_reps_a: int = 2,
        n_reps_b: int = 2,
    ) -> list[AlignedLine]:
        """Crea linee con pattern A ripetuto n_reps_a volte, poi B n_reps_b volte."""
        lines = []
        t = 0.0
        for rep in range(n_reps_a + n_reps_b):
            chords = chords_a if rep < n_reps_a else chords_b
            lines.append(make_aligned_line(f"testo {rep}", t, t + 4.0, chords=chords))
            t += 4.0
        return lines

    def test_identical_groups_get_same_cluster(self):
        detector = StructureDetector(StructureConfig(group_size=1, similarity_threshold=0.9))
        fp = [frozenset(["Am", "G"]), frozenset(["Am", "G"]), frozenset(["F", "E"])]
        ssm = StructureDetector._compute_ssm(fp)
        clusters = detector._cluster_groups(ssm)
        assert clusters[0] == clusters[1]
        assert clusters[0] != clusters[2]

    def test_different_groups_different_clusters(self):
        detector = StructureDetector(StructureConfig(similarity_threshold=0.9))
        fp = [frozenset(["Am"]), frozenset(["G"]), frozenset(["F"])]
        ssm = StructureDetector._compute_ssm(fp)
        clusters = detector._cluster_groups(ssm)
        assert clusters[0] != clusters[1]
        assert clusters[1] != clusters[2]

    def test_most_repeated_cluster_labeled_ritornello(self):
        """Il cluster più frequente deve ricevere label 'Ritornello'."""
        # 3 chunk Am/G + 1 chunk F/E → Am/G è il ritornello
        fp_cho = frozenset(["Am", "G"])
        fp_str = frozenset(["F", "E"])

        detector = StructureDetector(StructureConfig(
            group_size=1,
            similarity_threshold=0.9,
            min_repeats_for_chorus=2,
        ))
        cluster_ids = [0, 0, 0, 1]   # 0 = chorus (3×), 1 = verse (1×)

        # Crea gruppi di linee sintetici
        groups = [
            [make_aligned_line("testo", t, t + 4, chords=["Am", "G"])]
            for t in [0, 4, 8]
        ] + [[make_aligned_line("testo", 12, 16, chords=["F", "E"])]]

        labels = detector._assign_labels(cluster_ids, groups)
        ritornello_count = labels.count("Ritornello")
        assert ritornello_count >= 3, f"Attesi 3 Ritornello, trovati {ritornello_count}: {labels}"

    def test_first_chunk_no_lyrics_labeled_intro(self):
        """Il primo chunk senza testo cantato (solo [Strumentale]) → 'Intro'."""
        detector = StructureDetector(StructureConfig(
            group_size=1,
            similarity_threshold=0.9,
            min_repeats_for_chorus=2,
        ))
        groups = [
            [make_aligned_line("[Strumentale]", 0, 4)],  # nessun testo cantato
            [make_aligned_line("verso", 4, 8, chords=["Am"])],
            [make_aligned_line("verso 2", 8, 12, chords=["Am"])],
        ]
        cluster_ids = [2, 1, 1]   # cluster 2 unico (intro), cluster 1 ripetuto

        labels = detector._assign_labels(cluster_ids, groups)
        assert labels[0] == "Intro", f"Atteso 'Intro', trovato '{labels[0]}'"

    def test_isolated_middle_cluster_labeled_ponte(self):
        """Un cluster singolo nel mezzo del brano → 'Ponte'."""
        detector = StructureDetector(StructureConfig(
            group_size=1,
            similarity_threshold=0.9,
            min_repeats_for_chorus=2,
        ))
        groups = [
            [make_aligned_line("strofa", 0, 4, chords=["Am"])],
            [make_aligned_line("ponte", 4, 8, chords=["Bb"])],   # unico
            [make_aligned_line("strofa", 8, 12, chords=["Am"])],
        ]
        cluster_ids = [0, 1, 0]   # 1 è isolato nel mezzo

        labels = detector._assign_labels(cluster_ids, groups)
        assert labels[1] == "Ponte", f"Atteso 'Ponte', trovato '{labels[1]}'"

    def test_detect_returns_song_sheet(self):
        """detect() deve restituire un SongSheet valido."""
        lines = [
            make_aligned_line("verso uno", 0, 4, chords=["Am", "G"]),
            make_aligned_line("verso due", 4, 8, chords=["F", "E"]),
            make_aligned_line("ritornello", 8, 12, chords=["Am", "G"]),
        ]
        timeline = make_chord_timeline([make_chord("Am", 0, 12)], bpm=120.0, key="Am")
        cfg      = StructureConfig(group_size=2, similarity_threshold=0.5)
        detector = StructureDetector(cfg)
        sheet    = detector.detect(
            aligned_lines=lines,
            chord_timeline=timeline,
            bpm=120.0,
            duration_seconds=12.0,
        )
        assert isinstance(sheet, SongSheet)
        assert sheet.bpm == pytest.approx(120.0)
        assert len(sheet.sections) > 0

    def test_detect_empty_lines_returns_empty_sections(self):
        """detect() senza AlignedLine → SongSheet con sections vuote."""
        timeline = make_chord_timeline([make_chord("Am", 0, 5)], bpm=90.0)
        sheet = StructureDetector().detect(
            aligned_lines=[],
            chord_timeline=timeline,
            bpm=90.0,
            duration_seconds=5.0,
        )
        assert sheet.sections == []


# ===========================================================================
# TEST: LLMRefiner
# ===========================================================================


class TestLLMRefiner:

    def test_disabled_returns_draft_unchanged(self):
        cfg     = StructureConfig(llm_enabled=False)
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere\n\n## Strofa A\n\ntesto"
        result  = refiner.refine(draft)
        assert result == draft

    def test_enabled_returns_refined_on_success(self):
        """Con LM Studio mockato che restituisce testo valido → usa il raffinato."""
        cfg     = StructureConfig(llm_enabled=True, llm_model="qwen/qwen3-9b")
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere"
        refined = "# Canzoniere Raffinato"

        with patch("ghepensai.aggregator.structure.LLMRefiner._call_lm_studio", return_value=refined):
            result = refiner.refine(draft)

        assert result == refined

    def test_enabled_empty_response_returns_draft(self):
        """Se LM Studio restituisce stringa vuota → fail-safe alla bozza."""
        cfg     = StructureConfig(llm_enabled=True)
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere"

        with patch("ghepensai.aggregator.structure.LLMRefiner._call_lm_studio", return_value="   "):
            result = refiner.refine(draft)

        assert result == draft

    def test_enabled_exception_returns_draft(self):
        """Se LM Studio lancia eccezione → fail-safe alla bozza originale."""
        cfg     = StructureConfig(llm_enabled=True)
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere"

        with patch(
            "ghepensai.aggregator.structure.LLMRefiner._call_lm_studio",
            side_effect=ConnectionError("LM Studio non raggiungibile"),
        ):
            result = refiner.refine(draft)

        assert result == draft

    def test_call_lm_studio_raises_without_package(self):
        """Se il package openai non è installato → RuntimeError."""
        cfg     = StructureConfig(llm_enabled=True)
        refiner = LLMRefiner(cfg)

        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises((RuntimeError, ImportError, TypeError)):
                refiner._call_lm_studio("draft")

    def test_language_verification_and_correction(self):
        """Verifica che la direttiva [LANGUAGE: XX] corregga song_sheet.language e venga rimossa dal testo."""
        cfg     = StructureConfig(llm_enabled=True)
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere\nLyrics"
        refined = "[LANGUAGE: EN]\n# Canzoniere\nLyrics"

        song_sheet = SongSheet(
            title="Test",
            bpm=120.0,
            duration_seconds=10.0,
            language="it"
        )

        with patch("ghepensai.aggregator.structure.LLMRefiner._call_lm_studio", return_value=refined):
            result = refiner.refine(draft, song_sheet=song_sheet)

        assert song_sheet.language == "en"
        assert "[LANGUAGE: EN]" not in result
        assert "Lyrics" in result

    def test_structural_validation_failure_fallback(self):
        """Verifica che se l'LLM scarta una sezione per errore (es. Assolo), refine() esegua il fallback al draft originale."""
        cfg     = StructureConfig(llm_enabled=True)
        refiner = LLMRefiner(cfg)
        draft   = "# Canzoniere\n\n## Intro\nLyrics\n\n## Assolo\nChords"
        refined = "# Canzoniere\n\n## Intro\nLyrics"

        song_sheet = SongSheet(
            title="Test",
            bpm=120.0,
            duration_seconds=10.0,
            language="it",
            sections=[
                SongSection(label="Intro", start_time=0.0, end_time=5.0, lines=[]),
                SongSection(label="Assolo", start_time=5.0, end_time=10.0, lines=[])
            ]
        )

        with patch("ghepensai.aggregator.structure.LLMRefiner._call_lm_studio", return_value=refined):
            result = refiner.refine(draft, song_sheet=song_sheet)

        assert result == "# Canzoniere\n\n## Intro\nLyrics.\n\n## Assolo\nChords."
        assert "## Assolo" in result




# ===========================================================================
# TEST: MarkdownRenderer
# ===========================================================================


def _simple_song_sheet() -> SongSheet:
    """SongSheet sintetico con Intro + Strofa + Ritornello per i test."""
    intro_line = make_aligned_line("[Strumentale]", 0, 8, chords=["Am", "G"], positions=[0, 9])
    strofa_line = make_aligned_line(
        "Oggi cammino per strade vuote",
        8, 16,
        chords=["Am", "G"],
        positions=[0, 5],
    )
    ritornello_line = make_aligned_line(
        "E tu non ci sei più",
        16, 24,
        chords=["F", "G", "Am"],
        positions=[0, 5, 12],
    )

    return make_song_sheet(
        sections=[
            make_section("Intro",       [intro_line],      0,  8,  repeat_count=1),
            make_section("Strofa A",    [strofa_line],     8,  16, repeat_count=2),
            make_section("Ritornello",  [ritornello_line], 16, 24, repeat_count=2),
        ],
        bpm=128.0,
        key="Am",
        title="Test Song",
        duration=180.0,
    )


class TestMarkdownRenderer:

    def _render(self, song_sheet: SongSheet | None = None, **cfg_kwargs) -> str:
        sheet = song_sheet or _simple_song_sheet()
        cfg   = RendererConfig(**cfg_kwargs)
        return MarkdownRenderer(cfg).render(sheet)

    def test_title_in_output(self):
        md = self._render()
        assert "Test Song" in md

    def test_bpm_in_header(self):
        md = self._render()
        assert "128" in md

    def test_key_in_header(self):
        md = self._render()
        assert "Am" in md

    def test_duration_formatted_correctly(self):
        """180s = 3:00."""
        md = self._render()
        assert "3:00" in md

    def test_section_headers_present(self):
        md = self._render()
        assert "## Intro" in md
        assert "## Strofa A" in md
        assert "## Ritornello" in md

    def test_timestamps_present_by_default(self):
        md = self._render()
        assert "0:00" in md   # Intro start
        assert "0:08" in md   # Intro end

    def test_timestamps_absent_when_disabled(self):
        md = self._render(show_timestamps=False)
        # I timestamp sono nel formato *(M:SS – M:SS)* con italics Markdown
        assert "*(0:00" not in md

    def test_chord_line_above_text(self):
        md = self._render()
        lines = md.splitlines()
        # Trova "Oggi cammino" e verifica che la riga precedente contenga "Am"
        for i, line in enumerate(lines):
            if "Oggi cammino" in line and i > 0:
                chord_line = lines[i - 1]
                assert "Am" in chord_line, (
                    f"Riga accordi attesa sopra il testo, trovata: '{chord_line}'"
                )
                break
        else:
            pytest.fail("Riga 'Oggi cammino' non trovata nel Markdown")

    def test_repeat_tag_for_repeated_section(self):
        """Una sezione con repeat_count=2 deve avere il tag [× 2]."""
        md = self._render(show_repeat_tags=True)
        assert "[× 2]" in md

    def test_no_repeat_tag_for_unique_section(self):
        """La sezione Intro (repeat_count=1) non deve avere tag di ripetizione."""
        sheet = _simple_song_sheet()
        # L'Intro ha repeat_count=1 → nessun tag
        md    = self._render(sheet, show_repeat_tags=True)
        # Verifica che il tag [× 1] non esista mai
        assert "[× 1]" not in md

    def test_no_repeat_tags_when_disabled(self):
        md = self._render(show_repeat_tags=False)
        assert "[×" not in md

    def test_section_separator_present(self):
        md = self._render()
        assert "---" in md

    def test_instrumental_line_present(self):
        md = self._render()
        assert "[Strumentale]" in md

    def test_footer_present(self):
        md = self._render()
        assert "GhePensAI" in md

    def test_custom_footer(self):
        md = self._render(footer_text="Footer personalizzato")
        assert "Footer personalizzato" in md

    def test_format_time_zero(self):
        assert MarkdownRenderer._format_time(0.0) == "0:00"

    def test_format_time_90_seconds(self):
        assert MarkdownRenderer._format_time(90.0) == "1:30"

    def test_format_time_222_seconds(self):
        assert MarkdownRenderer._format_time(222.0) == "3:42"

    def test_format_time_negative_clipped_to_zero(self):
        assert MarkdownRenderer._format_time(-5.0) == "0:00"

    def test_save_creates_file(self, tmp_path: Path):
        """save() deve creare il file nel percorso indicato."""
        sheet     = _simple_song_sheet()
        out_path  = tmp_path / "canzoniere.md"
        renderer  = MarkdownRenderer()
        saved     = renderer.save(sheet, out_path)

        assert saved.exists()
        content = saved.read_text(encoding="utf-8")
        assert "Test Song" in content

    def test_save_creates_parent_directories(self, tmp_path: Path):
        """save() deve creare le directory mancanti."""
        sheet    = _simple_song_sheet()
        out_path = tmp_path / "output" / "deep" / "canzoniere.md"
        MarkdownRenderer().save(sheet, out_path)
        assert out_path.exists()

    def test_render_markdown_convenience_returns_string(self):
        sheet  = _simple_song_sheet()
        result = render_markdown(sheet)
        assert isinstance(result, str)
        assert len(result) > 50

    def test_render_markdown_convenience_saves_file(self, tmp_path: Path):
        sheet    = _simple_song_sheet()
        out_path = tmp_path / "output.md"
        render_markdown(sheet, output_path=out_path)
        assert out_path.exists()


# ===========================================================================
# TEST: align_chords_to_text (convenience function)
# ===========================================================================


class TestAlignChordsToTextConvenience:

    def test_returns_list_of_aligned_lines(self):
        words = [
            make_word("ciao", 1.0, 1.5),
            make_word("mondo", 1.6, 2.0),
        ]
        transcript = make_transcript(words)
        timeline   = make_chord_timeline([make_chord("Am", 0.0, 3.0)])
        result     = align_chords_to_text(timeline, transcript)
        assert isinstance(result, list)
        assert all(isinstance(l, AlignedLine) for l in result)

    def test_all_lines_have_valid_timestamps(self):
        words = [make_word("a", 0.5, 1.0), make_word("b", 1.1, 1.5)]
        result = align_chords_to_text(
            make_chord_timeline([make_chord("G", 0, 2)]),
            make_transcript(words),
        )
        for line in result:
            assert line.end_time > line.start_time


# ===========================================================================
# TEST: detect_structure (convenience function)
# ===========================================================================


class TestDetectStructureConvenience:

    def test_returns_song_sheet(self):
        lines    = [make_aligned_line("verso", 0, 4, chords=["Am"])]
        timeline = make_chord_timeline([make_chord("Am", 0, 4)], bpm=100.0)
        sheet    = detect_structure(lines, timeline, duration_seconds=4.0)
        assert isinstance(sheet, SongSheet)
        assert sheet.bpm == pytest.approx(100.0)


class TestBeatGridQuantization:

    def test_snap_to_beat_within_window(self):
        """Verifica che l'accordo venga agganciato al beat più vicino entro la finestra di tolleranza."""
        aligner = ChordTextAligner(AlignerConfig(beat_quantize=True, beat_snap_ms=0.150))
        word = make_word("parola", 0.8, 1.8)
        seg = _LineSegment(words=[word], start_time=0.8, end_time=1.8)
        chord = make_chord("Am", start=0.92, end=2.0)
        beat_times = [0.0, 1.0, 2.0]

        snapped = aligner._snap_to_grid(0.92, beat_times, 0.150)
        assert snapped == pytest.approx(1.0)

        pos_snapped = aligner._chord_to_char_position(chord, seg, beat_times=beat_times)

        aligner_no_snap = ChordTextAligner(AlignerConfig(beat_quantize=False))
        pos_no_snap = aligner_no_snap._chord_to_char_position(chord, seg, beat_times=beat_times)

        assert pos_snapped != pos_no_snap


class TestSnapOutsideWindow:

    def test_no_snap_outside_window(self):
        """Verifica che l'accordo NON venga agganciato al beat se fuori dalla finestra di tolleranza."""
        aligner = ChordTextAligner(AlignerConfig(beat_quantize=True, beat_snap_ms=0.150))
        beat_times = [0.0, 1.0, 2.0]

        snapped = aligner._snap_to_grid(0.82, beat_times, 0.150)
        assert snapped == pytest.approx(0.82)


class TestPDFRenderer:

    def test_pdf_rendering_creates_file(self, tmp_path):
        """Verifica che il renderer PDF generi correttamente un file non vuoto su disco."""
        from ghepensai.aggregator.pdf_renderer import PDFRenderer

        line1 = AlignedLine(
            line_text="Questo e' un test del PDF",
            start_time=1.0,
            end_time=3.0,
            chords_above=["C", "G"],
            chord_positions=[0, 10]
        )
        line2 = AlignedLine(
            line_text="[Assolo di chitarra]",
            start_time=3.1,
            end_time=6.0,
            chords_above=["Am"],
            chord_positions=[0]
        )
        section = SongSection(
            label="Strofa A",
            start_time=1.0,
            end_time=6.0,
            lines=[line1, line2],
            repeat_count=2
        )
        song_sheet = SongSheet(
            title="Brano di Prova",
            bpm=120.0,
            estimated_key="C",
            language="it",
            duration_seconds=10.0,
            sections=[section]
        )

        pdf_path = tmp_path / "brano_di_prova.pdf"
        renderer = PDFRenderer()
        renderer.render(song_sheet, pdf_path)

        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0


# ===========================================================================
# TEST: LLMRefiner — Doppio Passaggio e Punteggiatura (v1.6.0)
# ===========================================================================


class TestDoublePassStructuralMapping:
    """Verifica il comportamento del Passaggio 1 (snapping delle linee su mappa temporale macro)."""

    def test_parse_structural_map_correctly(self):
        """Verifica che la mappa temporale in formato MM:SS - MM:SS -> [LABEL] venga parsed correttamente."""
        map_text = (
            "00:00 - 00:15 -> [INTRO]\n"
            "00:15 - 00:45 -> STROFA\n"
            "00:45 - 01:15 -> [RITORNELLO]"
        )
        zones = LLMRefiner._parse_structural_map(map_text)
        assert len(zones) == 3
        assert zones[0] == {"start": 0.0, "end": 15.0, "label": "INTRO"}
        assert zones[1] == {"start": 15.0, "end": 45.0, "label": "STROFA"}
        assert zones[2] == {"start": 45.0, "end": 75.0, "label": "RITORNELLO"}

    def test_snap_lines_to_zones(self):
        """Verifica che le AlignedLine vengano snappate correttamente in base al loro center_time."""
        line1 = make_aligned_line("Intro line", 2.0, 6.0)     # center = 4.0
        line2 = make_aligned_line("Strofa line 1", 16.0, 22.0) # center = 19.0
        line3 = make_aligned_line("Strofa line 2", 30.0, 36.0) # center = 33.0
        line4 = make_aligned_line("Chorus line", 50.0, 56.0)   # center = 53.0
        
        all_lines = [line1, line2, line3, line4]
        zones = [
            {"start": 0.0, "end": 15.0, "label": "INTRO"},
            {"start": 15.0, "end": 45.0, "label": "STROFA"},
            {"start": 45.0, "end": 75.0, "label": "RITORNELLO"}
        ]
        
        snapped = LLMRefiner._snap_lines_to_zones(all_lines, zones)
        assert len(snapped) == 3
        
        # Zone 1 (INTRO)
        z1, lines_z1 = snapped[0]
        assert z1["label"] == "INTRO"
        assert len(lines_z1) == 1
        assert lines_z1[0].line_text == "Intro line"
        
        # Zone 2 (STROFA)
        z2, lines_z2 = snapped[1]
        assert z2["label"] == "STROFA"
        assert len(lines_z2) == 2
        assert lines_z2[0].line_text == "Strofa line 1"
        assert lines_z2[1].line_text == "Strofa line 2"
        
        # Zone 3 (RITORNELLO)
        z3, lines_z3 = snapped[2]
        assert z3["label"] == "RITORNELLO"
        assert len(lines_z3) == 1
        assert lines_z3[0].line_text == "Chorus line"
        assert len(snapped[0][1]) == 1  # INTRO
        assert len(snapped[1][1]) == 2  # STROFA (line 2 + line 3)
        assert len(snapped[2][1]) == 1  # RITORNELLO


class TestStrictPunctuationGuardrail:
    def test_format_single_lyric_line(self):
        refiner = LLMRefiner()
        assert refiner._format_single_lyric_line("oggi piove") == "Oggi piove."
        assert refiner._format_single_lyric_line("Oggi piove?") == "Oggi piove?"
        assert refiner._format_single_lyric_line("  oggi piove! ") == "  Oggi piove! "
        assert refiner._format_single_lyric_line("[Strumentale]") == "[Strumentale]"

    def test_enforce_strict_punctuation_and_geometry_no_changes(self):
        draft = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n"
            "*(0:00 - 0:30)*\n\n"
            "Am\n"
            "oggi cammino per strade vuote\n"
        )
        refined = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n"
            "*(0:00 - 0:30)*\n\n"
            "Am\n"
            "Oggi cammino per strade vuote.\n"
        )
        refiner = LLMRefiner(StructureConfig(llm_enabled=True))
        output = refiner._enforce_strict_punctuation_and_geometry(draft, refined)
        assert "Oggi cammino per strade vuote." in output

    def test_enforce_strict_punctuation_and_geometry_reverts_internal_modifications(self):
        draft = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n"
            "*(0:00 - 0:30)*\n\n"
            "Am\n"
            "oggi cammino per strade vuote\n"
        )
        refined = (
            "[LANGUAGE: IT]\n"
            "## Strofa A\n"
            "*(0:00 - 0:30)*\n\n"
            "Am\n"
            "Oggi corro per strade vuote.\n"  # corro invece di cammino
        )
        refiner = LLMRefiner(StructureConfig(llm_enabled=True))
        output = refiner._enforce_strict_punctuation_and_geometry(draft, refined)
        assert "Oggi cammino per strade vuote." in output


# ===========================================================================
# v1.6.6 Bug Fix Tests
# ===========================================================================


class TestHardGapForcedNewline:
    """
    BUG 3 — Word-to-Chord Metric Drift & Line-Crushing (v1.6.6).

    Verifica che un silenzio > max_line_gap_seconds (2.5s) tra due parole
    forzi sempre un newline strutturale, anche se il gap è < 60 char.
    Prima della fix: le parole venivano compresse in una sola lunga linea.
    """

    def test_forced_newline_on_temporal_gap(self):
        """
        Gap di 3.0s tra 'hello' e 'world' (> 2.5s max_line_gap_seconds):
        deve produrre due _LineSegment distinti.
        """
        cfg = AlignerConfig(
            gap_threshold=0.8,
            max_chars_per_line=60,
            max_line_gap_seconds=2.5,
        )
        aligner = ChordTextAligner(cfg)

        words = [
            make_word("hello", 0.0, 0.5),
            make_word("world", 3.5, 4.0),   # gap = 3.0s > 2.5 hard-break
        ]
        lines = aligner._group_words(words)

        assert len(lines) == 2, (
            f"Attese 2 linee (hard-break su gap 3.0s > 2.5s), ottenute {len(lines)}"
        )
        assert lines[0].text == "hello"
        assert lines[1].text == "world"

    def test_no_split_below_hard_gap_threshold(self):
        """
        Gap di 1.5s tra parole (> gap_threshold 0.8 ma < max_line_gap_seconds 2.5):
        deve produrre DUE linee perché gap_threshold è già sufficiente.
        """
        cfg = AlignerConfig(
            gap_threshold=0.8,
            max_chars_per_line=60,
            max_line_gap_seconds=2.5,
        )
        aligner = ChordTextAligner(cfg)

        words = [
            make_word("hello", 0.0, 0.5),
            make_word("world", 2.0, 2.5),   # gap = 1.5s > gap_threshold=0.8
        ]
        lines = aligner._group_words(words)
        assert len(lines) == 2

    def test_no_split_gap_below_both_thresholds(self):
        """
        Gap di 0.3s (< gap_threshold 0.8 E < max_line_gap_seconds 2.5):
        le parole devono rimanere nella stessa linea.
        """
        cfg = AlignerConfig(
            gap_threshold=0.8,
            max_chars_per_line=60,
            max_line_gap_seconds=2.5,
        )
        aligner = ChordTextAligner(cfg)

        words = [
            make_word("hello", 0.0, 0.5),
            make_word("world", 0.8, 1.3),   # gap = 0.3s < 0.8
        ]
        lines = aligner._group_words(words)
        assert len(lines) == 1
        assert lines[0].text == "hello world"


class TestEOFOutroGuard:
    """
    BUG 2 — EOF Lyric Hallucination Loop (v1.6.6).

    Verifica che quando la chord timeline continua significativamente oltre
    l'ultimo verso Whisper, venga inserito un blocco [Instrumental / Outro]
    esplicito (EC-4) invece di lasciare spazio vuoto che l'LLM potrebbe riempire.
    """

    def _make_timeline_beyond_words(self, word_end: float, song_end: float) -> ChordTimeline:
        """Crea una chord timeline che si estende fino a song_end."""
        return ChordTimeline(
            bpm=120.0,
            key="Am",
            events=[
                make_chord("Am", 0.0, word_end + 1.0),
                make_chord("G",  word_end + 1.0, song_end),
            ],
        )

    def test_eof_outro_inserted_when_chord_continues(self):
        """
        L'ultimo verso termina a t=10s, la chord timeline a t=20s (gap=10s).
        gap >= min_instrumental_gap=2.0 e ci sono accordi nel gap:
        deve essere inserito un blocco [Instrumental / Outro] o [Assolo].
        """
        words = [
            make_word("verse", 5.0, 10.0),
        ]
        timeline = self._make_timeline_beyond_words(word_end=10.0, song_end=20.0)

        cfg = AlignerConfig(min_instrumental_gap=2.0, assolo_threshold=8.0)
        aligner = ChordTextAligner(cfg)
        word_lines = aligner._group_words(words)
        segments = aligner._insert_instrumental_gaps(word_lines, timeline)

        instrumental_segs = [s for s in segments if s.is_instrumental]
        assert len(instrumental_segs) >= 1, (
            "Atteso almeno 1 blocco strumentale per l'outro gap da 10s"
        )
        outro_labels = {s.instrumental_label for s in instrumental_segs}
        assert any(
            "[Assolo]" in lbl or "Outro" in lbl or "Strumentale" in lbl
            for lbl in outro_labels
        ), f"Label inattesa per l'outro: {outro_labels}"

    def test_eof_outro_not_inserted_when_gap_too_short(self):
        """
        Gap finale di 1.0s < min_instrumental_gap=2.0:
        NON deve essere inserito alcun blocco strumentale per l'outro.
        """
        words = [make_word("verse", 0.0, 9.0)]
        timeline = ChordTimeline(
            bpm=120.0,
            key="C",
            events=[make_chord("C", 0.0, 10.0)],  # gap finale = 1.0s
        )
        cfg = AlignerConfig(min_instrumental_gap=2.0)
        aligner = ChordTextAligner(cfg)
        word_lines = aligner._group_words(words)
        segments = aligner._insert_instrumental_gaps(word_lines, timeline)

        instrumental_segs = [s for s in segments if s.is_instrumental]
        assert len(instrumental_segs) == 0, (
            f"Nessun outro strumentale atteso per gap 1s < 2s, trovati: {instrumental_segs}"
        )

    def test_whisper_short_stream_does_not_loop_lyrics(self):
        """
        Test regressione per il BUG 2 originale: Whisper termina a t=30s su
        un brano di 60s. La pipeline NON deve produrre parole duplicate oltre
        t=30s; deve invece inserire un blocco [Instrumental / Outro].
        """
        words = [
            make_word("californication", 2.0, 3.0),
            make_word("dreaming",        5.0, 6.0),
            make_word("of",              8.0, 9.0),
        ]
        timeline = ChordTimeline(
            bpm=98.0,
            key="Am",
            events=[
                make_chord("Am", 0.0, 15.0),
                make_chord("F",  15.0, 30.0),
                make_chord("C",  30.0, 45.0),
                make_chord("G",  45.0, 60.0),
            ],
        )
        cfg = AlignerConfig(min_instrumental_gap=2.0)
        aligner = ChordTextAligner(cfg)
        word_lines = aligner._group_words(words)
        segments = aligner._insert_instrumental_gaps(word_lines, timeline)

        vocal_beyond_30 = [
            s for s in segments
            if not s.is_instrumental and s.start_time > 9.0
        ]
        assert len(vocal_beyond_30) == 0, (
            f"BUG 2 regressione: trovati segmenti vocali oltre il limite Whisper: {vocal_beyond_30}"
        )

        instrumental_after_30 = [
            s for s in segments
            if s.is_instrumental and s.start_time >= 9.0
        ]
        assert len(instrumental_after_30) >= 1, (
            "Atteso almeno 1 blocco strumentale nella coda strumentale post-Whisper"
        )


class TestHeaderRepetitionGuardrail:
    """
    BUG 1 — LLM Structural Labelling & Repetition Obsession (v1.6.6).

    Verifica che il guardrail Python _apply_header_repetition_guardrail
    rilevi run di ≥ 3 header identici con bassa divergenza lirica
    e le ripristini dal draft originale.
    """

    def _make_refiner(self) -> LLMRefiner:
        return LLMRefiner(StructureConfig(llm_enabled=True))

    def test_no_action_on_distinct_sections(self):
        """
        Sezioni diverse (Intro, Strofa, Ritornello): nessuna modifica.
        """
        draft = refined = (
            "## Intro\n*(0:00 - 0:10)*\n\nAm\nIntro music.\n\n"
            "## Strofa A\n*(0:10 - 0:30)*\n\nG\nSome verse here.\n\n"
            "## Ritornello\n*(0:30 - 0:50)*\n\nF C\nChorus text.\n"
        )
        result = self._make_refiner()._apply_header_repetition_guardrail(draft, refined)
        assert result.strip() == refined.strip(), "Nessuna modifica attesa su sezioni distinte"

    def test_run_of_2_identical_headers_not_patched(self):
        """
        Solo 2 sezioni consecutive identiche: sotto la soglia di 3, nessuna patch.
        """
        draft = refined = (
            "## Ritornello\n*(0:00 - 0:30)*\n\nAm G\nChorus A.\n\n"
            "## Ritornello\n*(0:30 - 1:00)*\n\nAm G\nChorus B.\n"
        )
        result = self._make_refiner()._apply_header_repetition_guardrail(draft, refined)
        # Sotto la soglia → nessuna patch (output identico al refined)
        assert result.count("## ritornello") == refined.lower().count("## ritornello") or \
               result.count("## Ritornello") == refined.count("## Ritornello")

    def test_run_of_3_identical_headers_with_same_lyrics_patched(self):
        """
        3 header ## RITORNELLO consecutivi con testo quasi identico
        (jaccard > 0.60 o word count variation < 15%): i blocchi devono essere sostituiti
        con il blocco draft corrispondente.
        """
        draft = (
            "## Strofa A\n*(0:10 - 0:30)*\n\nAm G\nVerse A text here.\n\n"
            "## Strofa B\n*(0:30 - 0:50)*\n\nAm G\nVerse B text here.\n\n"
            "## Ritornello\n*(0:50 - 1:10)*\n\nAm G\nChorus text here.\n"
        )
        refined = (
            "## Ritornello\n*(0:10 - 0:30)*\n\nAm G\nChorus original text here.\n\n"
            "## Ritornello\n*(0:30 - 0:50)*\n\nAm G\nChorus original text here.\n\n"
            "## Ritornello\n*(0:50 - 1:10)*\n\nAm G\nChorus original text here.\n"
        )
        result = self._make_refiner()._apply_header_repetition_guardrail(draft, refined)

        section_count = result.count("## Ritornello") + result.count("## ritornello")
        assert section_count < 3, "Il guardrail deve aver eliminato la triplicazione dell'header Ritornello"
        assert "Strofa A" in result or "Verse A" in result, "La topologia draft sequenziale deve essere ripristinata"

    def test_run_of_3_identical_headers_force_overridden(self):
        """
        3 header ## Strofa consecutivi identici (run_len >= 3):
        il guardrail DEVE intervenire e ripristinare la topologia sequenziale dal draft.
        """
        draft = (
            "## Strofa A\n*(0:00 - 0:20)*\n\nAm\nVerse one lyrics about mountains.\n\n"
            "## Strofa B\n*(0:20 - 0:40)*\n\nG\nVerse two completely different rivers and deep valleys.\n\n"
            "## Strofa C\n*(0:40 - 1:00)*\n\nF\nVerse three absolutely distinct ocean with vast blue stormy waters.\n"
        )
        refined = (
            "## Strofa A\n*(0:00 - 0:20)*\n\nAm\nVerse one lyrics about mountains.\n\n"
            "## Strofa A [x2]\n*(0:20 - 0:40)*\n\nG\nVerse two completely different rivers and deep valleys.\n\n"
            "## Strofa A\n*(0:40 - 1:00)*\n\nF\nVerse three absolutely distinct ocean with vast blue stormy waters.\n"
        )
        result = self._make_refiner()._apply_header_repetition_guardrail(draft, refined)
        assert "Strofa B" in result or "Verse two" in result, "La topologia draft sequenziale (Strofa B) deve essere ripristinata"
        assert "[x2]" not in result, "I tag moltiplicatori allucinati sulle righe ## devono essere rimossi"


class TestRenderSanitization:
    """
    Verifica che il token interno __INSTRUMENTAL_ZONE__ non trapeli mai
    negli output finali Markdown e PDF.
    """

    def test_aligned_line_clean_line_text_and_chord_geometry(self):
        line = AlignedLine(
            line_text="[Assolo] __INSTRUMENTAL_ZONE__",
            start_time=0.0,
            end_time=10.0,
            chords_above=["Am", "G"],
            chord_positions=[0, 5],
        )
        assert line.clean_line_text == "[Assolo]"
        chord_line = line.render_chord_line()
        assert "Am" in chord_line and "G" in chord_line

    def test_markdown_renderer_strips_instrumental_zone_token(self):
        sheet = SongSheet(
            title="Test Song",
            bpm=120.0,
            duration_seconds=60.0,
            sections=[
                SongSection(
                    label="Outro __INSTRUMENTAL_ZONE__",
                    start_time=50.0,
                    end_time=60.0,
                    lines=[
                        AlignedLine(
                            line_text="[Instrumental / Outro] __INSTRUMENTAL_ZONE__",
                            start_time=50.0,
                            end_time=60.0,
                            chords_above=["Am"],
                            chord_positions=[0],
                        )
                    ],
                )
            ],
        )
        md = MarkdownRenderer().render(sheet)
        assert "__INSTRUMENTAL_ZONE__" not in md
        assert "[Instrumental / Outro]" in md
        assert "## Outro" in md

    def test_pdf_renderer_strips_instrumental_zone_token(self, tmp_path):
        sheet = SongSheet(
            title="PDF Test",
            bpm=100.0,
            duration_seconds=40.0,
            sections=[
                SongSection(
                    label="Assolo __INSTRUMENTAL_ZONE__",
                    start_time=20.0,
                    end_time=40.0,
                    lines=[
                        AlignedLine(
                            line_text="[Assolo] __INSTRUMENTAL_ZONE__",
                            start_time=20.0,
                            end_time=40.0,
                            chords_above=["G"],
                            chord_positions=[0],
                        )
                    ],
                )
            ],
        )
        out_pdf = tmp_path / "test_output.pdf"
        PDFRenderer().render(sheet, out_pdf)
        assert out_pdf.exists()
        assert out_pdf.stat().st_size > 0


class TestMacroStructuralSectionRecognition:
    """
    Test per la versione v1.6.7:
    - _compute_repetition_hints: identifica stanze identiche e le contrassegna come LIKELY_CHORUS.
    - _validate_macro_map: forza l'override a RITORNELLO su zone mislabeled dall'LLM.
    """

    def test_repetition_hints_identifies_repeated_chorus(self):
        # Stanza 1 (Strofa - unica)
        l1 = AlignedLine(line_text="It's a long road heading west", start_time=10.0, end_time=14.0)
        l2 = AlignedLine(line_text="Through the hills and sunny crest", start_time=14.5, end_time=18.0)

        # Stanza 2 (Ritornello - 1a volta) -> gap 2.5s > 1.8s
        l3 = AlignedLine(line_text="Dream of Californication all day long", start_time=20.5, end_time=24.0)
        l4 = AlignedLine(line_text="Singing out this famous summer song", start_time=24.5, end_time=28.0)

        # Stanza 3 (Strofa 2 - unica) -> gap 2.0s
        l5 = AlignedLine(line_text="Walking down the avenue in light", start_time=30.0, end_time=34.0)
        l6 = AlignedLine(line_text="Starring at the stars in neon night", start_time=34.5, end_time=38.0)

        # Stanza 4 (Ritornello - 2a volta) -> gap 2.0s (testo quasi identico a Stanza 2)
        l7 = AlignedLine(line_text="Dream of Californication all day long", start_time=40.0, end_time=44.0)
        l8 = AlignedLine(line_text="Singing out this famous summer song", start_time=44.5, end_time=48.0)

        aligned_lines = [l1, l2, l3, l4, l5, l6, l7, l8]
        stanzas, hints_text = LLMRefiner._compute_repetition_hints(aligned_lines)

        assert len(stanzas) == 4
        # Stanza 2 (index 1) e Stanza 4 (index 3) devono essere LIKELY_CHORUS
        assert stanzas[1]["tag"] == "LIKELY_CHORUS"
        assert stanzas[3]["tag"] == "LIKELY_CHORUS"
        assert stanzas[0]["tag"] == "LIKELY_VERSE"
        assert stanzas[2]["tag"] == "LIKELY_VERSE"
        assert "matches" in hints_text and "LIKELY_CHORUS" in hints_text

    def test_macro_map_validator_overrides_mislabeled_chorus(self):
        hints = [
            {"start": 10.0, "end": 18.0, "tag": "LIKELY_VERSE"},
            {"start": 20.5, "end": 28.0, "tag": "LIKELY_CHORUS"},
            {"start": 30.0, "end": 38.0, "tag": "LIKELY_VERSE"},
            {"start": 40.0, "end": 48.0, "tag": "LIKELY_CHORUS"},
        ]

        # LLM errato che ha etichettato la seconda occorrenza come STROFA 3 invece di RITORNELLO
        zones = [
            {"start": 0.0, "end": 20.0, "label": "STROFA 1"},
            {"start": 20.0, "end": 29.0, "label": "RITORNELLO"},
            {"start": 29.0, "end": 39.0, "label": "STROFA 2"},
            {"start": 39.0, "end": 49.0, "label": "STROFA 3"},
        ]

        validated_zones = LLMRefiner._validate_macro_map(zones, hints)

        assert validated_zones[3]["label"] == "RITORNELLO", (
            "Il validatore Python deve forzare l'override a RITORNELLO per la seconda occorrenza del ritornello"
        )

    def test_sanitize_trailing_lyric_loops_collapses_duplicates(self):
        text = (
            "## Strofa A\n*(0:00 - 0:30)*\n\nAm\nSome verse text here.\n\n"
            "## Ritornello\n*(0:30 - 1:00)*\n\nC G\nChorus text here.\n\n"
            "## Ritornello\n*(1:00 - 1:30)*\n\nAm\nFirstborn unicorns.\n\n"
            "## Strofa C\n*(1:30 - 2:00)*\n\nAm\nFirstborn unicorns.\n"
        )
        cleaned = LLMRefiner._sanitize_trailing_lyric_loops(text)
        assert cleaned.count("Firstborn unicorns") == 1, (
            "La ripetizione finale di 'Firstborn unicorns' deve essere deduplicata in un unico blocco"
        )



