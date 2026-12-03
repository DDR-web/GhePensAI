"""
Unit tests per l'aggiornamento GhePensAI v2.0.0:
- HardwareBackendManager (ROCm / CUDA / MPS / DirectML / CPU)
- BTCChordRecognizer (170+ accordi: 7, maj7, m7, sus4, slash chords + switch full/simplified)
- LyricsFetcher + LRC Parser + ri-allineamento istantaneo (<1s)
- Filtro anti-allucinazione n-gram loop di Whisper
- Lead-In Downbeat Chord Anchoring nell'Aligner (correzione anticipo metrico accordi)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ghepensai.hardware import AcceleratorType, HardwareBackendManager, HardwareProfile
from ghepensai.models import ChordEvent, ChordTimeline, Transcript, WordEvent
from ghepensai.chord_detector.chroma import ChromaResult
from ghepensai.chord_detector.btc_recognizer import (
    BTCChordRecognizer,
    BTCRecognizerConfig,
    simplify_chord_label,
    CHORD_QUALITY_SPECS,
)
from ghepensai.transcriber.lyrics_fetcher import (
    parse_lrc_content,
    align_synced_lrc_with_asr_words,
)
from ghepensai.transcriber.qwen_asr_adapter import realign_transcript_with_custom_lyrics
from ghepensai.transcriber.whisper_adapter import WhisperTranscriber
from ghepensai.aggregator.aligner import ChordTextAligner


# ===========================================================================
# 1. HardwareBackendManager Tests
# ===========================================================================


class TestHardwareBackendManager:
    def test_detect_returns_valid_profile(self):
        profile = HardwareBackendManager.detect_profile()
        assert isinstance(profile, HardwareProfile)
        assert isinstance(profile.accelerator, AcceleratorType)
        assert profile.physical_cores >= 1
        assert profile.recommended_cpu_threads >= 1
        assert len(profile.short_badge) > 0

    def test_profile_short_badge_formats(self):
        rocm_p = HardwareProfile(
            accelerator=AcceleratorType.ROCM,
            torch_device=torch.device("cuda"),
            device_name="AMD Radeon RX 7800 XT",
            vram_gb=16.0,
            physical_cores=8,
            logical_cores=16,
            supports_complex_fft=True,
            supports_fp16=True,
            supports_bf16=True,
        )
        assert "ROCm" in rocm_p.short_badge
        assert "7800 XT" in rocm_p.short_badge
        assert "16GB" in rocm_p.short_badge


# ===========================================================================
# 2. BTCChordRecognizer & Vocabulary Tests
# ===========================================================================


class TestBTCChordRecognizer:
    def _make_synthetic_chroma(
        self,
        pitch_classes: list[int],
        n_frames: int = 80,
        bass_pc: int | None = None,
    ) -> ChromaResult:
        chroma = np.full((12, n_frames), 0.02, dtype=np.float32)
        for pc in pitch_classes:
            chroma[pc % 12, :] = 1.0
        norms = np.linalg.norm(chroma, axis=0, keepdims=True)
        chroma = chroma / norms

        bass_chroma = None
        if bass_pc is not None:
            bass_chroma = np.full((12, n_frames), 0.01, dtype=np.float32)
            bass_chroma[bass_pc % 12, :] = 1.0
            bass_chroma = bass_chroma / np.linalg.norm(bass_chroma, axis=0, keepdims=True)

        frame_times = np.linspace(0.0, 4.0, n_frames)
        return ChromaResult(
            chroma=chroma,
            frame_times=frame_times,
            sample_rate=22050,
            hop_length=512,
            mix_strategy="synthetic",
            source_description="test",
            bass_chroma=bass_chroma,
        )

    def test_extended_vocabulary_size(self):
        rec = BTCChordRecognizer()
        # 12 roots * 10 qualities = 120 templates (+ slash chords dynamically evaluated)
        assert len(CHORD_QUALITY_SPECS) == 10
        assert len(rec.chord_labels) == 120

    def test_recognizes_maj7_and_simplifies(self):
        # Fmaj7 = F (5), A (9), C (0), E (4)
        cr = self._make_synthetic_chroma([5, 9, 0, 4], n_frames=100)
        tl_full = BTCChordRecognizer(BTCRecognizerConfig(vocab_mode="full", key_prior_weight=0.0)).recognize(
            cr, bpm=120.0
        )
        assert len(tl_full.events) >= 1
        assert tl_full.events[0].chord_label == "Fmaj7"

        tl_simp = BTCChordRecognizer(BTCRecognizerConfig(vocab_mode="simplified", key_prior_weight=0.0)).recognize(
            cr, bpm=120.0
        )
        assert tl_simp.events[0].chord_label == "F"

    def test_recognizes_slash_chord_with_bass_chroma(self):
        # C major triad (C=0, E=4, G=7) with G (7) in the bass -> C/G
        cr = self._make_synthetic_chroma([0, 4, 7], n_frames=100, bass_pc=7)
        tl = BTCChordRecognizer(BTCRecognizerConfig(vocab_mode="full", key_prior_weight=0.0)).recognize(
            cr, bpm=120.0
        )
        assert len(tl.events) >= 1
        assert tl.events[0].chord_label == "C/G"

    def test_simplify_chord_label_rules(self):
        assert simplify_chord_label("Am7", "simplified") == "Am"
        assert simplify_chord_label("Fmaj7", "simplified") == "F"
        assert simplify_chord_label("G7", "simplified") == "G"
        assert simplify_chord_label("Dsus4", "simplified") == "D"
        assert simplify_chord_label("C/G", "simplified") == "C"
        assert simplify_chord_label("Bm7/F#", "simplified") == "Bm"
        assert simplify_chord_label("Am7", "full") == "Am7"
        assert simplify_chord_label("C/G", "full") == "C/G"


# ===========================================================================
# 3. LyricsFetcher, LRC Alignment & Instant Re-Alignment Tests
# ===========================================================================


class TestLyricsHybridAndRealignment:
    def test_parse_lrc_content(self):
        lrc_text = (
            "[ti:Californication]\n"
            "[ar:Red Hot Chili Peppers]\n"
            "[00:25.50] Psychic spies from China\n"
            "[00:28.80] Try to steal your mind's elation\n"
        )
        lines = parse_lrc_content(lrc_text)
        assert len(lines) == 2
        assert lines[0].start_time == pytest.approx(25.50)
        assert lines[0].text == "Psychic spies from China"
        assert lines[0].end_time == pytest.approx(28.75)

    def test_align_synced_lrc_replaces_garbled_asr_words_keeping_timestamps(self):
        lrc_text = (
            "[00:10.00] Psychic spies from China\n"
            "[00:14.00] Try to steal your mind's elation\n"
        )
        lrc_lines = parse_lrc_content(lrc_text)
        # Simulated ASR words with misheard words ("Sidekick", "flies", "relation")
        asr_words = [
            WordEvent(text="Sidekick", start_time=10.1, end_time=10.6, probability=0.6),
            WordEvent(text="flies", start_time=10.7, end_time=11.2, probability=0.5),
            WordEvent(text="from", start_time=11.3, end_time=11.6, probability=0.9),
            WordEvent(text="China", start_time=11.7, end_time=12.4, probability=0.9),
            WordEvent(text="Try", start_time=14.1, end_time=14.4, probability=0.9),
            WordEvent(text="to", start_time=14.5, end_time=14.7, probability=0.9),
            WordEvent(text="steal", start_time=14.8, end_time=15.2, probability=0.9),
            WordEvent(text="your", start_time=15.3, end_time=15.6, probability=0.9),
            WordEvent(text="minds", start_time=15.7, end_time=16.1, probability=0.8),
            WordEvent(text="relation", start_time=16.2, end_time=17.0, probability=0.5),
        ]
        aligned = align_synced_lrc_with_asr_words(lrc_lines, asr_words, total_duration=20.0)
        words_str = [w.text for w in aligned]
        assert words_str == [
            "Psychic", "spies", "from", "China",
            "Try", "to", "steal", "your", "mind's", "elation"
        ]
        # Acoustic timestamps must be preserved from the vocal track
        assert aligned[0].start_time == pytest.approx(10.1)
        assert aligned[3].end_time == pytest.approx(12.4)
        assert aligned[-1].end_time == pytest.approx(17.0)

    def test_instant_realign_with_custom_lyrics(self):
        orig_transcript = Transcript(
            words=[
                WordEvent(text="Pay", start_time=1.0, end_time=1.3, probability=0.7),
                WordEvent(text="your", start_time=1.3, end_time=1.6, probability=0.8),
                WordEvent(text="surgeon", start_time=1.6, end_time=2.1, probability=0.8),
                WordEvent(text="very", start_time=2.1, end_time=2.4, probability=0.9),
                WordEvent(text="well", start_time=2.4, end_time=2.9, probability=0.9),
            ],
            raw_text="Pay your surgeon very well",
            language="en",
            language_probability=0.99,
            lyrics_source="asr",
        )
        updated = realign_transcript_with_custom_lyrics(
            orig_transcript,
            "Pay your surgeon very well to break the spell of aging",
        )
        assert updated.lyrics_source == "manual"
        assert "break the spell of aging" in updated.raw_text
        assert len(updated.words) == 11
        assert updated.words[0].start_time == pytest.approx(1.0)


# ===========================================================================
# 4. Anti-Hallucination N-gram Loop Filter Tests
# ===========================================================================


class TestWhisperHallucinationFilter:
    def test_filters_repetitive_ngram_hallucination_loop(self):
        words: list[WordEvent] = []
        t = 100.0
        # 8 repetitions of "dream of Californication" (3-gram repeated 8 times)
        for _ in range(8):
            for w in ("dream", "of", "Californication"):
                words.append(WordEvent(text=w, start_time=t, end_time=t + 0.3, probability=0.8))
                t += 0.35

        filtered, removed = WhisperTranscriber._filter_hallucination_loops(
            words, max_consecutive_repeats=2
        )
        # Should keep at most 2 repetitions (6 words) instead of 24
        assert len(filtered) == 6
        assert removed == 18
        assert [w.text for w in filtered] == [
            "dream", "of", "Californication",
            "dream", "of", "Californication",
        ]


# ===========================================================================
# 5. Lead-in Downbeat Chord Anchoring Tests
# ===========================================================================


class TestLeadInDownbeatChordAnchoring:
    def test_chord_played_on_downbeat_before_vocal_entry_anchors_at_first_word(self):
        """
        Verifica il caso classico di Californication:
        L'accordo Am inizia sul battere (t=24.8s) e il cantante entra a t=25.4s
        con "Psychic spies from China", mentre F entra a t=26.8s su "China".
        Am deve ancorarsi su "Psychic" (char_offset=0) e F su "China".
        """
        tl = ChordTimeline(
            events=[
                ChordEvent(start_time=24.8, end_time=26.8, chord_label="Am", confidence=0.9),
                ChordEvent(start_time=26.8, end_time=28.8, chord_label="F", confidence=0.9),
            ],
            bpm=96.0,
            estimated_key="Am",
        )
        tr = Transcript(
            words=[
                WordEvent(text="Psychic", start_time=25.4, end_time=25.9, probability=0.95),
                WordEvent(text="spies", start_time=25.9, end_time=26.4, probability=0.95),
                WordEvent(text="from", start_time=26.4, end_time=26.75, probability=0.95),
                WordEvent(text="China", start_time=26.8, end_time=27.5, probability=0.95),
            ],
            raw_text="Psychic spies from China",
            language="en",
            language_probability=0.99,
        )

        lines = ChordTextAligner().align(tl, tr)
        sung_lines = [l for l in lines if not l.line_text.startswith("[")]
        assert len(sung_lines) == 1
        line = sung_lines[0]
        assert line.line_text == "Psychic spies from China"
        chords = list(zip(line.chords_above, line.chord_positions))
        assert chords[0] == ("Am", 0)
        assert chords[1][0] == "F"
        assert line.line_text[chords[1][1]:].startswith("China")
