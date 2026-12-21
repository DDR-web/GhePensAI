"""
GhePensAI Studio v3.0 — Comprehensive Unit & FastAPI Integration Tests (Fase 1)
===============================================================================
Verifica tutti i componenti introdotti in Fase 1:
  1. Auto-Tier Hardware Profiles (`STUDIO` vs `PORTABLE`)
  2. Music Theory Engine (`C-D-E <-> Do-Re-Mi`, Transposer, Smart Capo, `transform_song_sheet`)
  3. Neural BTC Wrapper (`harte_to_songbook`, Beat-Synchronized Viterbi, Top-3 Candidates)
  4. Multilingual Auto-Detection Fix & Offline-by-Default Policy (`transcribe_hybrid`)
  5. StructureDetector Refrain Boundary Guard (fix "Firstborn unicorn" split)
  6. ChordPro (.cho) Renderer & Interactive `apply_chord_edit`
  7. FastAPI Studio Backend (`TestClient`: `/api/system/info`, `/api/models`,
     `PATCH /chord`, `/realign-lyrics`, `/export/{pdf,md,cho}`, `/setlist/compile`,
     e HTTP Range `206 Partial Content` sullo streaming audio!)
"""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from ghepensai import config
from ghepensai.aggregator.aligner import ChordTextAligner, apply_chord_edit
from ghepensai.aggregator.chordpro_renderer import ChordProRenderer
from ghepensai.aggregator.structure import StructureConfig, StructureDetector
from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer, harte_to_songbook
from ghepensai.chord_detector.theory import (
    convert_chord_notation,
    suggest_capo,
    transform_song_sheet,
    transpose_chord,
)
from ghepensai.hardware import AcceleratorType, HardwareProfile, PerformanceTier
from ghepensai.model_manager import ModelManager
from ghepensai.models import (
    AlignedChord,
    AlignedLine,
    ChordCandidate,
    ChordEvent,
    ChordTimeline,
    SeparatedTracks,
    SongProject,
    SongSection,
    SongSheet,
    Transcript,
    WordEvent,
)
from ghepensai.server.app import create_app
from ghepensai.server.store import ProjectStore
from ghepensai.transcriber.qwen_asr_adapter import (
    detect_language_from_text,
    transcribe_hybrid,
)


def _make_wav_file(path: Path, duration_s: float = 2.0, sr: int = 16000) -> Path:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    samples = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _build_sample_project(tmp_path: Path, project_id: str = "proj_test_01") -> SongProject:
    orig_wav = _make_wav_file(tmp_path / "song.wav", duration_s=4.0)
    voc_wav = _make_wav_file(tmp_path / "vocals.wav", duration_s=4.0)
    inst_wav = _make_wav_file(tmp_path / "instrumental.wav", duration_s=4.0)

    cands = [
        ChordCandidate(chord_label="F", confidence=0.68),
        ChordCandidate(chord_label="Dm7", confidence=0.21),
        ChordCandidate(chord_label="Fmaj7", confidence=0.09),
    ]
    tl = ChordTimeline(
        bpm=96.0,
        estimated_key="Am",
        events=[
            ChordEvent(start_time=0.0, end_time=2.0, chord_label="Am", confidence=0.92, candidates=[
                ChordCandidate(chord_label="Am", confidence=0.92),
                ChordCandidate(chord_label="C", confidence=0.06),
            ]),
            ChordEvent(start_time=2.0, end_time=4.0, chord_label="F", confidence=0.68, candidates=cands),
        ],
        beat_times=[0.0, 0.625, 1.25, 1.875, 2.5, 3.125, 3.75],
        downbeat_times=[0.0, 2.5],
    )
    tr = Transcript(
        language="en",
        language_probability=0.99,
        raw_text="Psychic spies from China",
        lyrics_source="qwen3_asr",
        words=[
            WordEvent(start_time=0.1, end_time=0.8, text="Psychic", probability=0.98),
            WordEvent(start_time=0.9, end_time=1.4, text="spies", probability=0.98),
            WordEvent(start_time=1.5, end_time=1.9, text="from", probability=0.98),
            WordEvent(start_time=2.0, end_time=3.2, text="China", probability=0.98),
        ],
    )
    lines = ChordTextAligner().align(tl, tr, beat_times=tl.beat_times)
    sheet = SongSheet(
        title="Californication Test",
        bpm=96.0,
        estimated_key="Am",
        language="en",
        duration_seconds=4.0,
        source_audio=str(orig_wav),
        sections=[
            SongSection(label="Strofa A", start_time=0.0, end_time=4.0, lines=lines, repeat_count=1)
        ],
    )
    return SongProject(
        project_id=project_id,
        title="Californication Test",
        created_at="2026-12-03T17:00:00",
        tier_used="studio",
        separated_tracks=SeparatedTracks(
            vocals_path=str(voc_wav),
            accompaniment_path=str(inst_wav),
            sample_rate=16000,
            duration_seconds=4.0,
            source_path=str(orig_wav),
        ),
        chord_timeline=tl,
        transcript=tr,
        song_sheet=sheet,
    )


# ===========================================================================
# 1. Hardware Auto-Tier Tests
# ===========================================================================


class TestAutoTier:
    def test_rocm_16gb_selects_studio_tier(self):
        p = HardwareProfile(
            accelerator=AcceleratorType.ROCM,
            torch_device=torch.device("cuda"),
            device_name="AMD Radeon RX 7800 XT",
            vram_gb=16.0,
            physical_cores=6,
            logical_cores=12,
            supports_complex_fft=True,
            supports_fp16=True,
            supports_bf16=True,
        )
        assert p.tier == PerformanceTier.STUDIO

    def test_cpu_and_low_vram_select_portable_tier(self):
        cpu_p = HardwareProfile(
            accelerator=AcceleratorType.CPU,
            torch_device=torch.device("cpu"),
            device_name="Laptop CPU",
            vram_gb=0.0,
            physical_cores=4,
            logical_cores=8,
            supports_complex_fft=True,
            supports_fp16=False,
            supports_bf16=False,
        )
        assert cpu_p.tier == PerformanceTier.PORTABLE

        low_gpu = HardwareProfile(
            accelerator=AcceleratorType.CUDA,
            torch_device=torch.device("cuda"),
            device_name="GTX 1650",
            vram_gb=4.0,
            physical_cores=4,
            logical_cores=8,
            supports_complex_fft=True,
            supports_fp16=True,
            supports_bf16=False,
        )
        assert low_gpu.tier == PerformanceTier.PORTABLE


# ===========================================================================
# 2. Music Theory Engine Tests
# ===========================================================================


class TestMusicTheory:
    def test_bidirectional_notation_conversion(self):
        assert convert_chord_notation("Am7", "it") == "Lam7"
        assert convert_chord_notation("Fmaj7", "it") == "Fa7+"
        assert convert_chord_notation("Bm7/F#", "it") == "Sim7/Fa#"
        assert convert_chord_notation("Bb", "it") == "Sib"
        assert convert_chord_notation("Sol/Si", "en") == "G/B"
        assert convert_chord_notation("Fa7+", "en") == "Fmaj7"
        assert convert_chord_notation("Lam", "en") == "Am"

    def test_transpose_chord_and_slash(self):
        assert transpose_chord("Am", 2) == "Bm"
        assert transpose_chord("C/G", 2) == "D/A"
        assert transpose_chord("F", -1) == "E"
        assert transpose_chord("Lam", 2) == "Sim"

    def test_smart_capo_suggests_open_shapes(self):
        # Fm - Db - Ab - Eb (tutti barré!) -> con capotasto al 1° tasto diventano Em - C - G - D!
        res = suggest_capo(["Fm", "Db", "Ab", "Eb"])
        assert res["best_fret"] == 1
        assert res["open_ratio"] == 1.0
        assert res["mapped_chords"]["Fm"] == "Em"
        assert res["mapped_chords"]["Db"] == "C"

    def test_transform_song_sheet_it_transposed(self, tmp_path: Path):
        proj = _build_sample_project(tmp_path)
        sheet_it = transform_song_sheet(proj.song_sheet, semitones=2, notation="it", vocab_mode="full")
        assert sheet_it.estimated_key == "Sim"
        line = sheet_it.sections[0].lines[0]
        assert "Sim" in line.chords_above
        assert "Sol" in line.chords_above


# ===========================================================================
# 3. Neural BTC Wrapper & Top-3 Candidates
# ===========================================================================


class TestNeuralBTC:
    def test_harte_to_songbook_mappings(self):
        assert harte_to_songbook("A:min") == "Am"
        assert harte_to_songbook("C:maj") == "C"
        assert harte_to_songbook("F:maj7") == "Fmaj7"
        assert harte_to_songbook("D:min7") == "Dm7"
        assert harte_to_songbook("B:hdim7") == "Bm7b5"
        assert harte_to_songbook("N") == "N"
        assert harte_to_songbook("X") == "N"

    def test_decode_probabilities_extracts_top3_and_snaps_beats(self):
        idx_map = {0: "A:min", 1: "F:maj", 2: "D:min7", 3: "F:maj7", 4: "N"}
        n_frames = 40
        frame_times = np.arange(n_frames, dtype=np.float32) * 0.1
        probs = np.full((n_frames, 5), 0.01, dtype=np.float32)
        # 0.0 - 2.0s: Am dominante
        probs[:20, 0] = 0.85
        probs[:20, 2] = 0.10
        # 2.0 - 4.0s: F (62%), Dm7 (25%), Fmaj7 (10%)
        probs[20:, 1] = 0.62
        probs[20:, 2] = 0.25
        probs[20:, 3] = 0.10

        rec = NeuralBTCChordRecognizer(device="cpu")
        tl = rec.decode_probabilities(
            frame_probs=probs,
            frame_times=frame_times,
            idx_to_chord=idx_map,
            bpm=120.0,
            beat_times=np.arange(0.0, 4.0, 0.5),
            downbeat_times=np.array([0.0, 2.0]),
            vocab_mode="full",
            snap_tolerance_ms=140,
            enable_slash_chords=False,
        )
        assert len(tl.events) == 2
        assert tl.events[0].chord_label == "Am"
        assert tl.events[1].chord_label == "F"
        cand_labels = [c.chord_label for c in tl.events[1].candidates]
        assert cand_labels[:3] == ["F", "Dm7", "Fmaj7"]


# ===========================================================================
# 4. Multilingual Auto-Detection & Offline Policy
# ===========================================================================


class TestOfflineAndAutoLanguage:
    def test_lrclib_disabled_by_default_in_config(self):
        assert config.LYRICS_LOOKUP_ENABLED is False

    def test_detect_language_from_text(self):
        assert detect_language_from_text("Psychic spies from China try to steal your mind") == "en"
        assert detect_language_from_text("Quando tutto questo non sarà più come prima") == "it"
        assert detect_language_from_text("Cuando todo cambia para siempre con amor") == "es"

    def test_transcribe_hybrid_never_forces_italian_when_auto(self, tmp_path: Path):
        wav = _make_wav_file(tmp_path / "en_vocals.wav")
        captured_kwargs: dict = {}

        def _fake_whisper(*, vocals_path, initial_prompt, language, vad_filter):
            captured_kwargs["language"] = language
            captured_kwargs["initial_prompt"] = initial_prompt
            return Transcript(
                language="en",
                language_probability=0.99,
                words=[WordEvent(start_time=0.1, end_time=0.6, text="Dream", probability=0.95)],
                raw_text="Dream",
                lyrics_source="whisper",
            )

        with patch("ghepensai.transcriber.qwen_asr_adapter.transcribe_vocals", side_effect=_fake_whisper):
            tr = transcribe_hybrid(
                vocals_path=wav,
                language=None,
                engine="whisper",
            )
        assert captured_kwargs["language"] is None
        assert captured_kwargs["initial_prompt"] is None
        assert tr.language == "en"


# ===========================================================================
# 5. Structure Detector Refrain Guard & ChordPro Export
# ===========================================================================


class TestStructureAndChordPro:
    def test_refrain_guard_keeps_recurring_prechorus_out_of_verse(self):
        lines = [
            AlignedLine(line_text="Born and raised by those who praise", start_time=0.0, end_time=3.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Well everybody has been there today", start_time=3.2, end_time=6.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            # Refrain lines (ricorrenti) attaccati temporalmente (<1.8s)
            AlignedLine(line_text="Firstborn unicorn", start_time=6.5, end_time=8.0, chords_above=["Am", "F"], chord_positions=[0, 10]),
            AlignedLine(line_text="Hardcore soft-porn", start_time=8.2, end_time=9.8, chords_above=["Am", "F"], chord_positions=[0, 10]),
            AlignedLine(line_text="Dream of Californication", start_time=10.0, end_time=12.0, chords_above=["C", "G", "Dm", "Am"], chord_positions=[0, 6, 12, 18]),
            # Seconda strofa narrativa
            AlignedLine(line_text="Space may be the final frontier", start_time=16.0, end_time=19.0, chords_above=["Am", "F"], chord_positions=[0, 18]),
            AlignedLine(line_text="Destruction leads to a rough road", start_time=19.2, end_time=22.0, chords_above=["Am", "F"], chord_positions=[0, 18]),
            # Secondo ritornello (stesse righe ricorrenti!)
            AlignedLine(line_text="Firstborn unicorn", start_time=22.5, end_time=24.0, chords_above=["Am", "F"], chord_positions=[0, 10]),
            AlignedLine(line_text="Hardcore soft-porn", start_time=24.2, end_time=25.8, chords_above=["Am", "F"], chord_positions=[0, 10]),
            AlignedLine(line_text="Dream of Californication", start_time=26.0, end_time=28.0, chords_above=["C", "G", "Dm", "Am"], chord_positions=[0, 6, 12, 18]),
        ]
        groups = StructureDetector(StructureConfig())._group_lines(lines)
        # "Firstborn unicorn" NON deve finire nello stesso gruppo di "Born and raised..."
        for grp in groups:
            texts = [l.line_text for l in grp]
            if "Firstborn unicorn" in texts:
                assert "Born and raised by those who praise" not in texts
                assert "Destruction leads to a rough road" not in texts

    def test_continuous_verse_to_chorus_detects_ritornello(self):
        """Anche senza pause >1.8s tra strofa e ritornello (es. pop/rap italiano), rileva Ritornello."""
        lines = [
            AlignedLine(line_text="Cammino da solo per le strade di Milano", start_time=0.0, end_time=3.5, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Con la pioggia che cade piano sul mio viso", start_time=3.8, end_time=7.2, chords_above=["C", "G"], chord_positions=[0, 20]),
            # Ritornello attaccato a soli 0.4s di pausa e con gli stessi accordi!
            AlignedLine(line_text="Ma noi siamo ancora qui sotto questo cielo", start_time=7.6, end_time=11.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Gridiamo forte insieme fino a domattina", start_time=11.3, end_time=14.8, chords_above=["C", "G"], chord_positions=[0, 20]),
            # Seconda strofa (pausa 0.5s)
            AlignedLine(line_text="Ricordo quando eravamo ragazzi in cortile", start_time=15.3, end_time=18.8, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Sognavamo di cambiare tutto quanto il mondo", start_time=19.1, end_time=22.5, chords_above=["C", "G"], chord_positions=[0, 20]),
            # Secondo ritornello (piccola variazione ASR su una parola)
            AlignedLine(line_text="Ma noi siamo ancora qui sotto questo cielo", start_time=22.9, end_time=26.3, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Gridiamo forte insieme fino a mattina", start_time=26.6, end_time=30.0, chords_above=["C", "G"], chord_positions=[0, 20]),
        ]
        tl = ChordTimeline(events=[], bpm=120.0, estimated_key="Am", duration_seconds=30.0)
        sheet = StructureDetector(StructureConfig()).detect(
            aligned_lines=lines,
            chord_timeline=tl,
            bpm=120.0,
            title="Test Pop IT",
            duration_seconds=30.0,
        )
        labels = [s.label for s in sheet.sections]
        assert labels.count("Ritornello") == 2, f"Expected 2 Ritornello sections, got {labels}"
        assert any(lbl.startswith("Strofa") for lbl in labels)

    def test_asr_chunking_and_adaptive_rehearsal_gate(self, tmp_path: Path):
        import soundfile as sf
        from ghepensai.transcriber.qwen_asr_adapter import (
            ASR_CHUNK_THRESHOLD_SEC,
            MAX_ASR_CHUNK_SEC,
            filter_silent_vocal_words,
            find_silence_chunk_boundaries,
        )

        # 1. File da 110s -> deve essere spezzato in 2 chunk con soglia ASR (90s)
        sr = 8000
        dur = 110.0
        sig = np.full(int(sr * dur), 0.1, dtype=np.float32)
        # Inserisci un silenzio netto intorno a 65s
        sig[int(64.0 * sr) : int(66.0 * sr)] = 0.0
        wav_long = tmp_path / "rehearsal_long.wav"
        sf.write(str(wav_long), sig, sr)
        chunks = find_silence_chunk_boundaries(
            wav_long,
            max_chunk_sec=MAX_ASR_CHUNK_SEC,
            threshold_sec=ASR_CHUNK_THRESHOLD_SEC,
        )
        assert len(chunks) == 2
        assert 63.5 <= chunks[0][1] <= 66.5

        # 2. Gate adattivo: preserva cantato piano (-52 dBFS) in registrazione sala prove
        # ma scarta comunque parole fantasma nel silenzio assoluto (-90 dBFS)
        sig_q = np.zeros(int(sr * 4.0), dtype=np.float32)
        # 0-1s: voce forte (-18 dBFS ~ 0.125)
        sig_q[: sr] = 0.125 * np.sin(2 * np.pi * 300 * np.linspace(0, 1, sr, dtype=np.float32))
        # 1-2s: voce piano sala prove (-52 dBFS ~ 0.0025)
        sig_q[sr : 2 * sr] = 0.0025 * np.sin(2 * np.pi * 300 * np.linspace(0, 1, sr, dtype=np.float32))
        # 2-4s: silenzio puro
        wav_q = tmp_path / "rehearsal_quiet.wav"
        sf.write(str(wav_q), sig_q, sr)
        words = [
            WordEvent(start_time=0.1, end_time=0.8, text="Forte"),
            WordEvent(start_time=1.1, end_time=1.8, text="Piano"),
            WordEvent(start_time=2.5, end_time=3.2, text="Fantasma"),
        ]
        kept = [w.text for w in filter_silent_vocal_words(words, wav_q)]
        assert "Forte" in kept
        assert "Piano" in kept
        assert "Fantasma" not in kept

    def test_chordpro_renderer_output(self, tmp_path: Path):
        proj = _build_sample_project(tmp_path)
        cho = ChordProRenderer().render(proj.song_sheet)
        assert "{title: Californication Test}" in cho
        assert "{tempo: 96}" in cho
        assert "{key: Am}" in cho
        assert "[Am]" in cho
        assert "[F]" in cho


# ===========================================================================
# 6. FastAPI Studio Backend Integration Tests
# ===========================================================================


class TestStudioFastAPI:
    def test_system_info_and_models_endpoints(self, tmp_path: Path):
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        client = TestClient(create_app(store=store, model_manager=mm))

        r_sys = client.get("/api/system/info")
        assert r_sys.status_code == 200
        info = r_sys.json()
        assert info["version"] == config.VERSION
        assert info["tier"] in ("studio", "portable")

        r_mod = client.get("/api/models")
        assert r_mod.status_code == 200
        model_ids = {m["id"] for m in r_mod.json()["models"]}
        assert "mel_band_roformer_2stem" in model_ids
        assert "btc_neural_170" in model_ids
        assert "qwen3_asr_1_7b" in model_ids
        assert "qwen3_asr_0_6b" in model_ids
        assert "qwen3_forced_aligner" in model_ids

    def test_project_crud_chord_edit_exports_and_range_206(self, tmp_path: Path):
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        proj = _build_sample_project(tmp_path)
        store.save(proj)

        client = TestClient(create_app(store=store, model_manager=mm))

        # List & Get project (with capo_suggestion)
        r_list = client.get("/api/projects")
        assert r_list.status_code == 200
        assert len(r_list.json()["projects"]) == 1

        r_get = client.get(f"/api/projects/{proj.project_id}")
        assert r_get.status_code == 200
        body = r_get.json()
        assert "capo_suggestion" in body
        chords_detail = body["song_sheet"]["sections"][0]["lines"][0]["chords_detail"]
        assert len(chords_detail) == 2
        second_chord_id = chords_detail[1]["id"]
        assert chords_detail[1]["chord_label"] == "F"
        assert len(chords_detail[1]["candidates"]) == 3

        # PATCH chord (Top-3 swap + shift syllable position)
        r_patch = client.patch(
            f"/api/projects/{proj.project_id}/chord",
            json={"chord_id": second_chord_id, "new_label": "Fmaj7", "new_char_position": 22},
        )
        assert r_patch.status_code == 200
        patched_line = r_patch.json()["song_sheet"]["sections"][0]["lines"][0]
        assert patched_line["chords_above"][1] == "Fmaj7"
        assert patched_line["chord_positions"][1] == 22

        # Export PDF in Italian transposed +2 semitones
        r_pdf = client.get(f"/api/projects/{proj.project_id}/export/pdf?notation=it&semitones=2")
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF")

        # Export ChordPro in Italian
        r_cho = client.get(f"/api/projects/{proj.project_id}/export/cho?notation=it&semitones=0")
        assert r_cho.status_code == 200
        assert "[Lam]" in r_cho.text
        assert "[Fa7+]" in r_cho.text

        # HTTP Range Streaming 206 Partial Content (essenziale per seek nel browser!)
        r_range = client.get(
            f"/api/projects/{proj.project_id}/audio/original",
            headers={"Range": "bytes=0-255"},
        )
        assert r_range.status_code == 206
        assert len(r_range.content) == 256
        assert "content-range" in r_range.headers

        # Setlist PDF Compiler endpoint
        r_set = client.post(
            "/api/setlist/compile",
            json={"project_ids": [proj.project_id], "title": "Concerto Test", "notation": "it"},
        )
        assert r_set.status_code == 200
        assert r_set.content.startswith(b"%PDF")

    def test_neural_btc_sr_target_and_transient_smoothing(self):
        from ghepensai.chord_detector.neural_btc import (
            NeuralBTCChordRecognizer,
            _BTC_FEATURE_CFG,
        )

        assert "sr_target" in _BTC_FEATURE_CFG
        assert "song_hz" not in _BTC_FEATURE_CFG

        events = [
            ChordEvent(start_time=0.0, end_time=3.0, chord_label="Am", confidence=0.92),
            ChordEvent(start_time=3.0, end_time=3.35, chord_label="C#dim", confidence=0.41),
            ChordEvent(start_time=3.35, end_time=6.0, chord_label="F", confidence=0.90),
        ]
        smoothed = NeuralBTCChordRecognizer._smooth_transient_chords(events)
        labels = [e.chord_label for e in smoothed]
        assert "C#dim" not in labels
        assert labels[0] == "Am" and labels[-1] == "F"

    def test_structure_v2_chronological_verses_and_foote_novelty(self):
        lines = [
            AlignedLine(line_text="[Strumentale]", start_time=0.0, end_time=4.0, chords_above=["Am", "F"], chord_positions=[0, 8]),
            AlignedLine(line_text="Walking down the boulevard alone tonight", start_time=4.2, end_time=8.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Watching shadows fading in the neon light", start_time=8.2, end_time=12.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Dream of Californication every night", start_time=14.2, end_time=18.0, chords_above=["C", "G"], chord_positions=[0, 18]),
            AlignedLine(line_text="Dream of Californication burning bright", start_time=18.2, end_time=22.0, chords_above=["Dm", "Am"], chord_positions=[0, 18]),
            AlignedLine(line_text="Second verse is telling a brand new tale", start_time=24.5, end_time=28.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Crossing over oceans on a silver sail", start_time=28.2, end_time=32.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Dream of Californication every night", start_time=34.2, end_time=38.0, chords_above=["C", "G"], chord_positions=[0, 18]),
            AlignedLine(line_text="Dream of Californication burning bright", start_time=38.2, end_time=42.0, chords_above=["Dm", "Am"], chord_positions=[0, 18]),
        ]
        tl = ChordTimeline(events=[], bpm=96.0, estimated_key="Am", duration_seconds=44.0)
        sheet = StructureDetector(StructureConfig()).detect(
            aligned_lines=lines,
            chord_timeline=tl,
            bpm=96.0,
            title="Structure v2 Test",
            duration_seconds=44.0,
        )
        labels = [s.label for s in sheet.sections]
        assert labels[0] == "Intro"
        assert "Strofa 1" in labels and "Strofa 2" in labels
        assert labels.index("Strofa 1") < labels.index("Strofa 2")
        assert labels.count("Ritornello") == 2
        assert labels[1] != "Ponte"

        # Foote novelty on synthetic 2-block embeddings (change at t=20s)
        rng = np.random.default_rng(42)
        ft = np.linspace(0.0, 40.0, 400, dtype=np.float32)
        v1 = np.zeros(16, dtype=np.float32); v1[:8] = 1.0
        v2 = np.zeros(16, dtype=np.float32); v2[8:] = 1.0
        emb = np.vstack([
            np.tile(v1, (200, 1)) + 0.02 * rng.standard_normal((200, 16)),
            np.tile(v2, (200, 1)) + 0.02 * rng.standard_normal((200, 16)),
        ]).astype(np.float32)
        peaks = StructureDetector._compute_novelty_boundaries(emb, ft)
        assert any(18.0 <= p <= 22.0 for p in peaks), f"Expected Foote peak near 20s, got {peaks}"

    def test_qwen3_timestamp_collapse_guard(self, tmp_path: Path):
        import soundfile as sf
        from ghepensai.transcriber.qwen_asr_adapter import Qwen3ASRAdapter

        sr = 8000
        sig = np.zeros(sr * 10, dtype=np.float32)
        # Voce attiva tra 2.0s e 8.0s
        t = np.linspace(0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
        sig[sr * 2 : sr * 8] = 0.25 * np.sin(2 * np.pi * 300 * t)
        wav = tmp_path / "collapse.wav"
        sf.write(str(wav), sig, sr)

        collapsed_words = [
            WordEvent(start_time=100.0, end_time=100.05, text=f"word{i}")
            for i in range(10)
        ]
        fixed = Qwen3ASRAdapter._fix_collapsed_timestamps(collapsed_words, wav, time_offset=100.0)
        assert len(fixed) == 10
        assert fixed[0].start_time >= 101.5
        assert fixed[-1].end_time <= 108.5
        assert fixed[-1].end_time - fixed[0].start_time >= 4.5

    def test_arpeggio_tail_absorber_and_beat_sync_viterbi(self):
        from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer

        # Downbeats every 2.5s (0.0, 2.5, 5.0, 7.5, 10.0)
        downbeats = np.array([0.0, 2.5, 5.0, 7.5, 10.0], dtype=np.float64)
        events = [
            ChordEvent(start_time=0.0, end_time=2.5, chord_label="Am", confidence=0.90),
            # Arpeggio bar: F on downbeat (0.95) + weak passing-note Dm tail (0.42)
            ChordEvent(start_time=2.5, end_time=3.75, chord_label="F", confidence=0.95),
            ChordEvent(start_time=3.75, end_time=5.0, chord_label="Dm", confidence=0.42),
            # Real half-bar turnaround: F (0.94) -> Dm (0.90) must be preserved!
            ChordEvent(start_time=5.0, end_time=6.25, chord_label="F", confidence=0.94),
            ChordEvent(start_time=6.25, end_time=7.5, chord_label="Dm", confidence=0.90),
        ]
        cleaned = NeuralBTCChordRecognizer._smooth_transient_chords(events, downbeat_times=downbeats)
        labels = [e.chord_label for e in cleaned]
        # Fake arpeggio Dm at 3.75s absorbed into F (2.5-5.0s), real Dm at 6.25s preserved!
        assert labels == ["Am", "F", "F", "Dm"]
        assert cleaned[1].end_time == 5.0

    def test_outro_4x_repetitions_preserved_while_10x_loop_trimmed(self):
        from ghepensai.transcriber.whisper_adapter import WhisperTranscriber

        # 4x legitimate outro repetitions ("Dream of Californication" x4) -> keep ALL 4!
        words_4x: list[WordEvent] = []
        t = 300.0
        for _ in range(4):
            for w in ("Dream", "of", "Californication"):
                words_4x.append(WordEvent(start_time=t, end_time=t + 0.5, text=w, probability=0.92))
                t += 0.7
            t += 2.0
        kept4, rem4 = WhisperTranscriber._filter_hallucination_loops(words_4x)
        assert rem4 == 0
        assert len(kept4) == 12

        # 10x extreme hallucination loop -> still trimmed!
        words_10x: list[WordEvent] = []
        t = 100.0
        for _ in range(10):
            for w in ("Dream", "of", "Californication"):
                words_10x.append(WordEvent(start_time=t, end_time=t + 0.3, text=w, probability=0.80))
                t += 0.35
        kept10, rem10 = WhisperTranscriber._filter_hallucination_loops(words_10x)
        assert rem10 > 0
        assert len(kept10) == 12  # kept 4 repetitions (4 * 3 words)

    def test_long_instrumental_chords_wrap_in_markdown_and_pdf(self, tmp_path: Path):
        from ghepensai.aggregator.pdf_renderer import PDFRenderer
        from ghepensai.aggregator.renderer import MarkdownRenderer

        solo_chords = [
            "F#m", "D", "F#m", "D", "Bm", "D", "A", "E",
            "F#m", "D", "F#m", "D", "Bm", "D", "A", "E",
            "F#m", "D",
        ]
        solo_line = AlignedLine(
            line_text="[Assolo] __INSTRUMENTAL_ZONE__",
            start_time=207.0,
            end_time=258.0,
            chords_above=solo_chords,
            chord_positions=[i * 4 for i in range(len(solo_chords))],
        )
        sheet = SongSheet(
            title="Solo Wrap Test",
            bpm=96.0,
            estimated_key="F#m",
            duration_seconds=260.0,
            sections=[SongSection(label="Assolo", start_time=207.0, end_time=258.0, lines=[solo_line])],
        )
        md = MarkdownRenderer().render(sheet)
        chord_rows = [ln for ln in md.splitlines() if ln.startswith("F#m")]
        assert len(chord_rows) == 3, f"Expected 3 wrapped chord rows (8+8+2), got {chord_rows}"

        pdf_out = tmp_path / "solo_wrap.pdf"
        PDFRenderer().render(sheet, pdf_out)
        assert pdf_out.exists() and pdf_out.read_bytes().startswith(b"%PDF")

    def test_client_lifecycle_heartbeat_reload_cancel_and_auto_shutdown(self, tmp_path: Path):
        import threading
        import time

        shutdown_event = threading.Event()
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        app = create_app(
            store=store,
            model_manager=mm,
            auto_shutdown=True,
            shutdown_grace_sec=0.15,
            on_shutdown=shutdown_event.set,
        )
        client = TestClient(app)

        # 1. Due schede aperte -> chiudendo solo tab_a NON chiude il server
        r1 = client.post("/api/system/heartbeat", json={"client_id": "tab_a"})
        assert r1.status_code == 200 and r1.json()["active_clients"] == 1
        r2 = client.post("/api/system/heartbeat", json={"client_id": "tab_b"})
        assert r2.status_code == 200 and r2.json()["active_clients"] == 2

        rc1 = client.post("/api/system/client-close", json={"client_id": "tab_a"})
        assert rc1.status_code == 200
        assert rc1.json()["active_clients"] == 1
        assert rc1.json()["auto_shutdown_scheduled"] is False

        # 2. Chiude tab_b ma simula F5 (reload) con tab_c entro 50ms -> arresto ANNULLATO!
        rc2 = client.post("/api/system/client-close", json={"client_id": "tab_b"})
        assert rc2.status_code == 200 and rc2.json()["auto_shutdown_scheduled"] is True
        time.sleep(0.05)
        r3 = client.post("/api/system/heartbeat", json={"client_id": "tab_c"})
        assert r3.status_code == 200 and r3.json()["active_clients"] == 1
        time.sleep(0.25)
        assert not shutdown_event.is_set(), "F5 reload doveva annullare l'auto-shutdown"

        # 3. Chiude l'ultima scheda (via sendBeacon text payload) -> dopo grace_sec scatta shutdown!
        rc3 = client.post(
            "/api/system/client-close",
            content='{"client_id": "tab_c"}',
            headers={"Content-Type": "text/plain"},
        )
        assert rc3.status_code == 200 and rc3.json()["auto_shutdown_scheduled"] is True
        assert shutdown_event.wait(timeout=2.0), "L'auto-shutdown doveva scattare alla chiusura dell'ultima scheda"

        # 4. Endpoint manuale free-memory
        rf = client.post("/api/system/free-memory")
        assert rf.status_code == 200 and rf.json()["ok"] is True

    def test_spa_index_sets_no_cache_headers(self, tmp_path: Path):
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        client = TestClient(create_app(store=store, model_manager=mm))
        r = client.get("/")
        assert r.status_code == 200
        cc = r.headers.get("cache-control", "").lower()
        assert "no-store" in cc and "no-cache" in cc

    def test_websocket_lifecycle_and_manual_shutdown_endpoint(self, tmp_path: Path):
        import threading

        ws_shutdown_event = threading.Event()
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        app = create_app(
            store=store,
            model_manager=mm,
            auto_shutdown=True,
            shutdown_grace_sec=0.15,
            on_shutdown=ws_shutdown_event.set,
        )
        client = TestClient(app)

        # Connessione WebSocket -> ping/pong -> chiusura socket -> trigger auto-shutdown
        with client.websocket_connect("/api/system/ws/ws_tab_1") as ws:
            ws.send_text("ping")
            assert ws.receive_text() == "pong"
            assert not ws_shutdown_event.is_set()

        assert ws_shutdown_event.wait(timeout=2.0), "La chiusura WebSocket doveva attivare l'auto-shutdown"

        # Endpoint manuale /api/system/shutdown
        manual_event = threading.Event()
        app2 = create_app(
            store=store,
            model_manager=mm,
            auto_shutdown=False,
            on_shutdown=manual_event.set,
        )
        client2 = TestClient(app2)
        rs = client2.post("/api/system/shutdown")
        assert rs.status_code == 200 and rs.json()["shutting_down"] is True
        assert manual_event.wait(timeout=2.0), "POST /api/system/shutdown doveva invocare on_shutdown"


# ===========================================================================
# 9. Bugfix v0.6.2-beta: libcublas fallback, sustained pedals & metal N-gaps
# ===========================================================================


class TestV062Fixes:
    def test_whisper_cuda_cublas_error_on_init_falls_back_to_cpu_int8(self, tmp_path: Path):
        """
        Se WhisperModel(..., device='cuda') fallisce con 'Library libcublas.so.12 is not found',
        WhisperTranscriber deve effettuare il fallback trasparente su CPU int8 senza crashare.
        """
        from types import SimpleNamespace
        from ghepensai.transcriber.whisper_adapter import TranscriptConfig, WhisperTranscriber

        wav_path = tmp_path / "vocals.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

        calls: list[tuple[str, str]] = []

        class FakeWhisperModel:
            def __init__(self, model_size, *, device, compute_type, **kwargs):
                calls.append((device, compute_type))
                if device != "cpu":
                    raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")

            def transcribe(self, audio_path, **kwargs):
                word = SimpleNamespace(start=0.1, end=0.5, word=" Crazy", probability=0.95)
                seg = SimpleNamespace(start=0.1, end=0.5, text=" Crazy", words=[word])
                info = SimpleNamespace(language="en", language_probability=0.99, duration=1.0)
                return iter([seg]), info

        cfg = TranscriptConfig(device="cuda", compute_type="float16", language="en")
        transcriber = WhisperTranscriber(cfg)

        with patch("faster_whisper.WhisperModel", FakeWhisperModel):
            tr = transcriber.transcribe(wav_path)

        assert calls == [("cuda", "float16"), ("cpu", "int8")]
        assert transcriber.cfg.device == "cpu"
        assert transcriber.cfg.compute_type == "int8"
        assert [w.text for w in tr.words] == ["Crazy"]

    def test_whisper_cuda_cublas_error_during_generator_and_hardware_check(self, tmp_path: Path):
        """
        Verifica sia il fallback quando libcublas.so.12 fallisce durante il consumo lazy del
        generator di segmenti, sia che HardwareBackendManager.get_device_for_task('whisper')
        restituisca 'cpu' se _can_load_cublas12() è False anche con GPU CUDA visibile.
        """
        from types import SimpleNamespace
        from ghepensai.hardware import AcceleratorType, HardwareBackendManager, HardwareProfile
        from ghepensai.transcriber.whisper_adapter import TranscriptConfig, WhisperTranscriber

        wav_path = tmp_path / "vocals_gen.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

        calls: list[tuple[str, str]] = []

        class LazyFailWhisperModel:
            def __init__(self, model_size, *, device, compute_type, **kwargs):
                self._device = device
                calls.append((device, compute_type))

            def transcribe(self, audio_path, **kwargs):
                info = SimpleNamespace(language="en", language_probability=0.98, duration=1.0)

                def _gen():
                    if self._device != "cpu":
                        raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
                    word = SimpleNamespace(start=0.2, end=0.6, word=" Train", probability=0.92)
                    yield SimpleNamespace(start=0.2, end=0.6, text=" Train", words=[word])

                return _gen(), info

        cfg = TranscriptConfig(device="cuda", compute_type="float16", language="en")
        transcriber = WhisperTranscriber(cfg)

        with patch("faster_whisper.WhisperModel", LazyFailWhisperModel):
            tr = transcriber.transcribe(wav_path)

        assert calls == [("cuda", "float16"), ("cpu", "int8")]
        assert transcriber.cfg.device == "cpu"
        assert transcriber.cfg.compute_type == "int8"
        assert [w.text for w in tr.words] == ["Train"]

        fake_cuda_profile = HardwareProfile(
            accelerator=AcceleratorType.CUDA,
            torch_device=torch.device("cpu"),
            device_name="NVIDIA GeForce RTX 3050 Laptop GPU",
            vram_gb=4.0,
            physical_cores=6,
            logical_cores=12,
            supports_complex_fft=True,
            supports_fp16=True,
            supports_bf16=False,
        )
        with (
            patch.object(HardwareBackendManager, "detect_profile", return_value=fake_cuda_profile),
            patch("ctranslate2.get_cuda_device_count", return_value=1),
            patch("ghepensai.hardware._can_load_cublas12", return_value=False),
        ):
            assert HardwareBackendManager.get_device_for_task("whisper") == "cpu"
            assert HardwareBackendManager.get_whisper_compute_type() == "int8"

    def test_aligner_sustained_pedal_reattaches_to_empty_verse_lines_without_tail_spill(self):
        """
        Un singolo accordo pedale lungo (es. 14s di A su [Strumentale] + 3 righe di strofa)
        deve comparire sopra TUTTE le 3 righe cantate (colonna 0), mentre una coda breve
        (0.3s su una riga vuota di 3.0s) NON deve essere duplicata erroneamente.
        """
        from ghepensai.aggregator.aligner import AlignerConfig

        words = [
            # 0.0 - 4.0: [Strumentale]
            WordEvent(start_time=4.0, end_time=5.4, text="Crazy"),
            WordEvent(start_time=5.5, end_time=7.0, text="goes"),
            # pausa 0.5s + gap_threshold=0.45 -> riga 2
            WordEvent(start_time=7.5, end_time=9.0, text="Millions"),
            WordEvent(start_time=9.1, end_time=10.5, text="foes"),
            # pausa 0.5s -> riga 3 (11.0 - 14.0): A fino a 12.5, poi E (12.5 - 14.8) che sborda di 0.3s su riga 4
            WordEvent(start_time=11.0, end_time=12.4, text="Maybe"),
            WordEvent(start_time=12.5, end_time=14.0, text="late"),
            # riga 4 (14.5 - 17.5): coperta solo per 0.3s dalla coda residua di E (12.5 - 14.8)
            WordEvent(start_time=14.5, end_time=16.0, text="Silent"),
            WordEvent(start_time=16.1, end_time=17.5, text="line"),
        ]
        timeline = ChordTimeline(
            events=[
                ChordEvent(start_time=0.0, end_time=12.5, chord_label="A", confidence=0.85),
                ChordEvent(start_time=12.5, end_time=14.8, chord_label="E", confidence=0.80),
            ],
            bpm=138.0,
            estimated_key="A",
            duration_seconds=18.0,
        )
        tr = Transcript(
            language="en",
            words=words,
            raw_text="Crazy goes Millions foes Maybe late Silent line",
        )
        cfg = AlignerConfig(gap_threshold=0.45, min_instrumental_gap=2.0, beat_quantize=False)
        lines = ChordTextAligner(cfg).align(timeline, tr)

        sung_lines = [ln for ln in lines if "[Strumentale]" not in ln.line_text]
        assert len(sung_lines) == 4
        # Righe 0 e 1 hanno il solo pedale A (colonna 0); riga 2 ha E (attacca su 'late')
        for idx in range(2):
            assert sung_lines[idx].chords_above == ["A"], (
                f"Riga strofa {idx} senza accordo pedale A: {sung_lines[idx]}"
            )
            assert sung_lines[idx].chord_positions == [0]
        assert "E" in sung_lines[2].chords_above

        # La riga 4 ha solo 0.3s di coda su 3.0s (10%): NON deve ereditare E
        assert sung_lines[3].chords_above == []

    def test_neural_btc_recovers_active_metal_n_gaps_preserves_silence_and_fast_bpm(self):
        """
        1) Su frame musicalmente attivi (raw_cqt ~ 0.0) dove BTC assegna 'N' (0.62) e 'A' (0.28),
           decode_probabilities deve recuperare 'A' invece di lasciare un buco vuoto,
           mantenendo 'N' sui frame di vero silenzio (raw_cqt ~ -14.0).
        2) A 138 BPM (1 beat = 0.435s), un accordo da 0.40s (< 0.45s default) deve essere preservato.
        """
        rec = NeuralBTCChordRecognizer(device="cpu")
        label_map = {0: "A:maj", 1: "E:maj", 2: "N"}
        hop = 0.10

        # Caso 1: 15 frame silenzio (1.5s) + 25 frame riff distorto attivo (2.5s)
        n_frames = 40
        frame_times = np.arange(n_frames, dtype=np.float32) * hop
        frame_probs = np.zeros((n_frames, 3), dtype=np.float32)
        frame_probs[:, 2] = 0.62  # 'N'
        frame_probs[:, 0] = 0.28  # 'A'
        frame_probs[:, 1] = 0.10  # 'E'

        raw_cqt = np.full((144, n_frames), -14.0, dtype=np.float32)
        raw_cqt[:, 15:] = 0.0  # Riff attivo da 1.5s a 4.0s

        tl = rec.decode_probabilities(
            frame_probs=frame_probs,
            frame_times=frame_times,
            raw_cqt=raw_cqt,
            idx_to_chord=label_map,
            bpm=138.0,
            enable_slash_chords=False,
        )
        assert len(tl.events) == 1
        assert tl.events[0].chord_label == "A"
        assert tl.events[0].start_time >= 1.3  # Il silenzio 0.0–1.5s resta 'N'

        # Caso 2: 138 BPM -> accordo da 0.40s (4 frame da 0.10s) preservato grazie a effective_min_dur (~0.313s)
        # Struttura: 1.0s A + 0.40s E (alta confidenza) + 1.0s A
        n_fast = 24
        ft_fast = np.arange(n_fast, dtype=np.float32) * hop
        fp_fast = np.full((n_fast, 3), 0.01, dtype=np.float32)
        fp_fast[:10, 0] = 0.98
        fp_fast[10:14, 1] = 0.98  # 0.40s di E
        fp_fast[14:, 0] = 0.98

        tl_fast = rec.decode_probabilities(
            frame_probs=fp_fast,
            frame_times=ft_fast,
            idx_to_chord=label_map,
            bpm=138.0,
            enable_slash_chords=False,
        )
        labels_fast = [ev.chord_label for ev in tl_fast.events]
        assert "E" in labels_fast, f"Accordo 1-beat a 138 BPM perso: {tl_fast.events}"

    def test_whisper_vocal_island_vad_preserves_late_metal_verse(self, tmp_path: Path):
        """
        Con Vocal-Island VAD su tracce lunghe con assoli (es. Metallica - One),
        ogni isola vocale viene trascritta separatamente con vad_filter=False e
        timestamp traslati correttamente: nessuna strofa finale viene saltata.
        """
        from types import SimpleNamespace
        from ghepensai.transcriber.whisper_adapter import TranscriptConfig, WhisperTranscriber

        wav_path = tmp_path / "one_vocals.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

        y16 = np.zeros(110 * 16000, dtype=np.float32)
        islands = [(14.0, 40.0), (75.0, 102.0)]
        calls: list[dict] = []

        class IslandFakeModel:
            def transcribe(self, audio_in, **kwargs):
                calls.append(dict(kwargs))
                idx = len(calls)
                text_w = " Darkness" if idx == 1 else " Remember"
                w = SimpleNamespace(start=1.0, end=1.6, word=text_w, probability=0.95)
                seg = SimpleNamespace(start=1.0, end=1.6, text=text_w, words=[w])
                info = SimpleNamespace(language="en", language_probability=0.99, duration=27.0)
                return iter([seg]), info

        cfg = TranscriptConfig(device="cpu", compute_type="int8", language=None, vad_filter=True)
        transcriber = WhisperTranscriber(cfg)
        with (
            patch.object(WhisperTranscriber, "_load_model", return_value=IslandFakeModel()),
            patch.object(
                WhisperTranscriber,
                "_detect_vocal_islands",
                return_value=(y16, 110.0, islands),
            ),
        ):
            tr = transcriber.transcribe(wav_path)

        assert len(calls) == 2
        assert all(c["vad_filter"] is False for c in calls)
        # La seconda isola (27s) viene sondata per prima per bloccare language='en',
        # poi l'output finale è in ordine cronologico con offset +14.0 e +75.0!
        assert [w.text for w in tr.words] == ["Remember", "Darkness"]
        assert tr.words[0].start_time == pytest.approx(15.0, abs=0.05)
        assert tr.words[1].start_time == pytest.approx(76.0, abs=0.05)

    def test_aligner_downbeat_anticipation_moves_opening_chord_into_next_section(self):
        """
        1) Un accordo sul battere alla fine di [Strumentale] (es. Bm 152.80-154.63) prima di
           Strofa 2 (153.60-159.26) deve spostarsi su Strofa 2 a colonna 0, non restare sullo [Strumentale].
        2) Un accordo sul battere alla fine di Ritornello che attraversa una pausa respiro di 1.0s
           verso la Strofa successiva deve spostarsi sulla Strofa.
        """
        from ghepensai.aggregator.aligner import AlignerConfig

        # Caso 1: [Strumentale] (139.58 - 153.60) -> Strofa 2 (153.60 - 159.26)
        words = [
            WordEvent(start_time=138.0, end_time=139.58, text="wake"),
            WordEvent(start_time=153.60, end_time=155.00, text="Back"),
            WordEvent(start_time=155.10, end_time=159.26, text="in the womb"),
        ]
        timeline = ChordTimeline(
            events=[
                ChordEvent(start_time=138.0, end_time=140.3, chord_label="D", confidence=0.9),
                ChordEvent(start_time=140.3, end_time=152.80, chord_label="Em", confidence=0.9),
                ChordEvent(start_time=152.80, end_time=154.63, chord_label="Bm", confidence=0.9),
                ChordEvent(start_time=154.63, end_time=159.26, chord_label="Gmaj7", confidence=0.9),
            ],
            bpm=115.0,
            estimated_key="Em",
            duration_seconds=160.0,
        )
        tr = Transcript(language="en", words=words, raw_text="wake Back in the womb")
        lines = ChordTextAligner(AlignerConfig(min_instrumental_gap=5.0, beat_quantize=False)).align(timeline, tr)

        inst_line = [ln for ln in lines if "[Strumentale]" in ln.line_text][0]
        verse2_line = [ln for ln in lines if "Back" in ln.line_text][0]
        assert "Bm" not in inst_line.chords_above
        assert verse2_line.chords_above[0] == "Bm"
        assert verse2_line.chord_positions[0] == 0

        # Caso 2: Ritornello (0.0 - 4.0) -> pausa 1.0s -> Strofa (5.0 - 9.0) con Am (3.4 - 6.0)
        words2 = [
            WordEvent(start_time=0.0, end_time=2.0, text="Dream"),
            WordEvent(start_time=2.1, end_time=4.0, text="Californication"),
            WordEvent(start_time=5.0, end_time=7.0, text="Space"),
            WordEvent(start_time=7.1, end_time=9.0, text="frontier"),
        ]
        tl2 = ChordTimeline(
            events=[
                ChordEvent(start_time=0.0, end_time=3.4, chord_label="Dm", confidence=0.9),
                ChordEvent(start_time=3.4, end_time=6.0, chord_label="Am", confidence=0.9),
                ChordEvent(start_time=6.0, end_time=9.0, chord_label="F", confidence=0.9),
            ],
            bpm=96.0,
            estimated_key="Am",
            duration_seconds=9.0,
        )
        tr2 = Transcript(language="en", words=words2, raw_text="Dream Californication Space frontier")
        lines2 = ChordTextAligner(AlignerConfig(gap_threshold=0.8, min_instrumental_gap=5.0, beat_quantize=False)).align(tl2, tr2)
        assert len(lines2) == 2
        assert "Am" not in lines2[0].chords_above
        assert lines2[1].chords_above[0] == "Am"

    def test_neural_btc_local_energy_quiet_intro_and_root_aware_metal_smoothing(self):
        """
        1) In un brano con enorme dinamica (intro pulito E=0.027 vs metal E=0.45), la soglia
           energetica locale deve recuperare l'arpeggio iniziale Bm7 lasciando 'N' il rumore puro (N=0.99).
        2) _smooth_transient_chords deve preservare un power chord breve (0.42s) con probabilità
           divisa su E (0.35) + Em (0.28) = 0.63 >= 0.58, assorbendo invece un glitch a bassa confidenza.
        """
        rec = NeuralBTCChordRecognizer(device="cpu")
        label_map = {0: "B:min7", 1: "B:min", 2: "E:maj", 3: "N"}
        hop = 0.10

        # 20 frame rumore puro (2s, N=0.99) + 180 frame arpeggio quieto (18s, E=0.027) + 200 frame metal forte (20s, E=0.45)
        n_frames = 400
        frame_times = np.arange(n_frames, dtype=np.float32) * hop
        frame_probs = np.zeros((n_frames, 4), dtype=np.float32)
        frame_probs[:20, 3] = 0.99
        frame_probs[:20, 0] = 0.01
        frame_probs[20:200, 3] = 0.58
        frame_probs[20:200, 0] = 0.25  # Bm7
        frame_probs[20:200, 1] = 0.17  # Bm
        frame_probs[200:, 2] = 0.90    # E
        frame_probs[200:, 3] = 0.10

        raw_cqt = np.full((144, n_frames), -3.6, dtype=np.float32)  # exp(-3.6) = 0.0273
        raw_cqt[:, 200:] = -0.8                                      # exp(-0.8) = 0.449

        tl = rec.decode_probabilities(
            frame_probs=frame_probs,
            frame_times=frame_times,
            raw_cqt=raw_cqt,
            idx_to_chord=label_map,
            bpm=115.0,
            enable_slash_chords=False,
        )
        labels = [ev.chord_label for ev in tl.events]
        assert any(lbl.startswith("Bm") for lbl in labels), f"Intro quieto Bm perso: {tl.events}"
        assert tl.events[0].start_time >= 1.8, f"Rumore iniziale non doveva emettere accordi: {tl.events}"

        # Test _smooth_transient_chords root-aware confidence
        ev_prev = ChordEvent(start_time=0.0, end_time=1.0, chord_label="A", confidence=0.85, candidates=[ChordCandidate(chord_label="A", confidence=0.85)])
        ev_power = ChordEvent(
            start_time=1.0,
            end_time=1.42,
            chord_label="E",
            confidence=0.35,
            candidates=[
                ChordCandidate(chord_label="E", confidence=0.35),
                ChordCandidate(chord_label="Em", confidence=0.28),
            ],
        )
        ev_next = ChordEvent(start_time=1.42, end_time=2.5, chord_label="A", confidence=0.85, candidates=[ChordCandidate(chord_label="A", confidence=0.85)])
        smoothed_power = NeuralBTCChordRecognizer._smooth_transient_chords([ev_prev, ev_power, ev_next])
        assert [e.chord_label for e in smoothed_power] == ["A", "E", "A"]

        ev_glitch = ChordEvent(
            start_time=1.0,
            end_time=1.35,
            chord_label="D",
            confidence=0.25,
            candidates=[
                ChordCandidate(chord_label="D", confidence=0.25),
                ChordCandidate(chord_label="A", confidence=0.45),
            ],
        )
        smoothed_glitch = NeuralBTCChordRecognizer._smooth_transient_chords([ev_prev, ev_glitch, ev_next])
        assert [e.chord_label for e in smoothed_glitch] == ["A", "A"]

    def test_milanese_preset_it_lmo_and_dialect_glossary(self):
        """
        Il preset 'it-lmo' deve normalizzare la lingua Whisper a 'it' e iniettare sia il prompt
        milanese naturale sia le parole del glossario dialettale personalizzato.
        """
        from ghepensai.transcriber.whisper_adapter import MILANESE_INITIAL_PROMPT, TranscriptConfig

        cfg = TranscriptConfig(language="it-lmo", dialect_glossary="Madunina, scarpinocc\nBrogoconmax")
        assert cfg.language == "it"
        assert cfg.initial_prompt is not None
        assert MILANESE_INITIAL_PROMPT in cfg.initial_prompt
        assert "Madunina, scarpinocc, Brogoconmax" in cfg.initial_prompt

        from ghepensai.transcriber.whisper_adapter import WhisperTranscriber
        assert WhisperTranscriber._clean_word_text("meeeeeeeeeeeeee") == "mee"
        assert WhisperTranscriber._clean_word_text("free") == "free"
        assert WhisperTranscriber._clean_word_text("tutto") == "tutto"

    def test_job_cancel_endpoint_and_cooperative_abort(self, tmp_path: Path):
        """
        Verifica:
          1) POST /api/jobs/nonexistent/cancel -> 404.
          2) cancel_job su job in coda -> status immediato 'cancelled' e cancel_requested=True.
          3) POST /api/jobs/{job_id}/cancel su job di analisi in esecuzione -> interrompe
             cooperativamente tra le fasi, libera memoria e NON salva alcun progetto corrotto.
        """
        import threading
        import time
        from ghepensai.model_manager import ModelManager
        from ghepensai.server.app import create_app
        from ghepensai.server.jobs import JobStatus, PipelineJobManager
        from ghepensai.server.store import ProjectStore

        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        jm = PipelineJobManager(store=store, model_manager=mm)
        app = create_app(store=store, model_manager=mm, job_manager=jm, auto_shutdown=False)
        client = TestClient(app)

        # 1) 404 su job inesistente
        r404 = client.post("/api/jobs/does_not_exist/cancel")
        assert r404.status_code == 404

        # 2) Cancellazione immediata di un job in coda (queued)
        jm._jobs["queued_1"] = JobStatus(job_id="queued_1", kind="analyze", status="queued")
        jm._cancel_events["queued_1"] = threading.Event()
        rq = client.post("/api/jobs/queued_1/cancel")
        assert rq.status_code == 200
        body_q = rq.json()
        assert body_q["status"] == "cancelled"
        assert body_q["cancel_requested"] is True

        # 3) Cancellazione cooperativa di un job in esecuzione
        entered_phase1 = threading.Event()
        release_phase1 = threading.Event()
        separate_called = False

        def _blocking_load_audio(path):
            entered_phase1.set()
            release_phase1.wait(timeout=5.0)
            from types import SimpleNamespace
            return SimpleNamespace(duration_seconds=10.0, sample_rate=44100, path=Path(path))

        def _should_not_run(*args, **kwargs):
            nonlocal separate_called
            separate_called = True
            raise AssertionError("separate_for_songbook non deve mai partire dopo cancel!")

        wav_path = tmp_path / "cancel_song.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

        with (
            patch("ghepensai.separator.audio_io.load_audio", side_effect=_blocking_load_audio),
            patch(
                "ghepensai.separator.roformer_adapter.SmartAudioSeparator.separate_for_songbook",
                side_effect=_should_not_run,
            ),
        ):
            job_id = jm.submit_analysis(audio_path=wav_path, title="Cancel Test")
            assert entered_phase1.wait(timeout=3.0), "Il worker non è entrato nella Fase 1"

            rc = client.post(f"/api/jobs/{job_id}/cancel")
            assert rc.status_code == 200
            assert rc.json()["cancel_requested"] is True

            release_phase1.set()

            final_status = None
            for _ in range(40):
                st = jm.get_job(job_id)
                if st and st["status"] in ("cancelled", "completed", "failed"):
                    final_status = st
                    break
                time.sleep(0.05)

        jm.shutdown()
        assert final_status is not None
        assert final_status["status"] == "cancelled"
        assert separate_called is False
        assert store.list_summaries() == []

    def test_pipeline_does_not_generate_pdf_eagerly(self, tmp_path: Path):
        """
        Il PDF NON deve essere generato durante la generazione della canzone (Fase 5),
        ma solo on-demand quando l'utente chiama GET /api/projects/{id}/export/pdf.
        """
        import time
        from types import SimpleNamespace
        from ghepensai.chord_detector.neural_btc import NeuralBTCResult
        from ghepensai.model_manager import ModelManager
        from ghepensai.models import SeparatedTracks
        from ghepensai.server.app import create_app
        from ghepensai.server.jobs import PipelineJobManager
        from ghepensai.server.store import ProjectStore

        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        jm = PipelineJobManager(store=store, model_manager=mm)
        app = create_app(store=store, model_manager=mm, job_manager=jm, auto_shutdown=False)
        client = TestClient(app)

        wav_path = tmp_path / "lazy_pdf.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

        fake_audio = SimpleNamespace(duration_seconds=10.0, sample_rate=44100, path=wav_path)
        fake_tracks = SeparatedTracks(
            vocals_path=str(wav_path),
            accompaniment_path=str(wav_path),
            sample_rate=44100,
            duration_seconds=10.0,
            source_path=str(wav_path),
        )
        fake_bpm = SimpleNamespace(bpm=120.0, beat_times=[0.0, 0.5, 1.0, 1.5], downbeat_times=[0.0])
        fake_tl = ChordTimeline(
            events=[ChordEvent(start_time=0.0, end_time=4.0, chord_label="Am", confidence=0.9)],
            bpm=120.0,
            estimated_key="Am",
            duration_seconds=10.0,
        )
        fake_btc = NeuralBTCResult(timeline=fake_tl)
        fake_tr = Transcript(
            language="en",
            language_probability=0.99,
            words=[WordEvent(start_time=0.5, end_time=1.2, text="Hello", probability=0.95)],
            raw_text="Hello",
        )

        with (
            patch("ghepensai.separator.audio_io.load_audio", return_value=fake_audio),
            patch(
                "ghepensai.separator.roformer_adapter.SmartAudioSeparator.separate_for_songbook",
                return_value=fake_tracks,
            ),
            patch("ghepensai.chord_detector.bpm.BPMAnalyzer.analyze", return_value=fake_bpm),
            patch(
                "ghepensai.chord_detector.neural_btc.NeuralBTCChordRecognizer.recognize_audio",
                return_value=fake_btc,
            ),
            patch(
                "ghepensai.transcriber.qwen_asr_adapter.transcribe_hybrid",
                return_value=fake_tr,
            ),
            patch(
                "ghepensai.aggregator.pdf_renderer.PDFRenderer.render",
                side_effect=AssertionError("PDF deve essere generato solo on-demand!"),
            ),
        ):
            job_id = jm.submit_analysis(audio_path=wav_path, title="Lazy PDF Song")
            final_status = None
            for _ in range(60):
                st = jm.get_job(job_id)
                if st and st["status"] in ("completed", "failed", "cancelled"):
                    final_status = st
                    break
                time.sleep(0.05)

        jm.shutdown()
        assert final_status is not None and final_status["status"] == "completed", f"Job failed: {final_status}"
        pid = final_status["project_id"]
        assert pid is not None

        # Ora richiediamo il PDF on-demand: deve generarlo al volo!
        r_pdf = client.get(f"/api/projects/{pid}/export/pdf?notation=en&semitones=0&vocab_mode=full")
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF")


# ===========================================================================
# 10. Auto-Updater GitHub (v0.6.3-beta)
# ===========================================================================


class TestV063AutoUpdater:
    def test_version_parsing_and_comparison(self):
        from ghepensai.updater import is_newer_version, parse_version

        assert parse_version("v0.6.3-beta") > parse_version("v0.6.2-beta")
        assert is_newer_version("v0.6.3-beta", "v0.6.2-beta") is True
        assert is_newer_version("v0.6.3", "v0.6.3-beta") is True
        assert is_newer_version("v1.0.0", "v0.6.3-beta") is True
        assert is_newer_version("v0.6.3-rc1", "v0.6.3-beta") is True
        assert is_newer_version("v0.6.3-beta", "v0.6.3-beta") is False
        assert is_newer_version("v0.6.2-beta", "v0.6.3-beta") is False

    def test_check_for_updates_online_offline_and_disabled(self, tmp_path: Path, monkeypatch):
        import io
        import json
        import urllib.error
        from ghepensai.updater import check_for_updates, clear_update_cache

        clear_update_cache()

        # 1) Disabilitato via env
        monkeypatch.setenv("GHEPENSAI_NO_UPDATE_CHECK", "1")
        res_off = check_for_updates(current_version="v0.6.3-beta", repo_root=tmp_path, force=True)
        assert res_off["enabled"] is False
        assert res_off["update_available"] is False
        monkeypatch.delenv("GHEPENSAI_NO_UPDATE_CHECK", raising=False)

        # 2) Modalità offline (URLError): nessun crash, offline=True
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            res_net = check_for_updates(current_version="v0.6.3-beta", repo_root=tmp_path, force=True)
        assert res_net["offline"] is True
        assert res_net["update_available"] is False

        # 3) Nuova pre-release su GitHub rilevata correttamente
        fake_releases = [
            {
                "tag_name": "v0.6.4-beta",
                "name": "GhePensAI Studio v0.6.4-beta",
                "body": "- Nuovo miglioramento fantastico",
                "html_url": "https://github.com/DDR-web/GhePensAI/releases/tag/v0.6.4-beta",
                "published_at": "2026-12-15T10:00:00Z",
                "prerelease": True,
                "draft": False,
            },
            {
                "tag_name": "v0.6.2-beta",
                "name": "Old",
                "body": "",
                "prerelease": True,
                "draft": False,
            },
        ]

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps(fake_releases).encode("utf-8"))),
            patch("ghepensai.updater._inspect_git_repo", return_value=(True, None)),
        ):
            res_new = check_for_updates(current_version="v0.6.3-beta", repo_root=tmp_path, force=True)

        assert res_new["offline"] is False
        assert res_new["update_available"] is True
        assert res_new["latest_version"] == "v0.6.4-beta"
        assert res_new["can_auto_update"] is True
        assert "Nuovo miglioramento" in res_new["release_notes"]

    def test_extract_safe_new_deps_never_touches_torch_and_blocks_dirty_repo(self, tmp_path: Path):
        from ghepensai.updater import _extract_safe_new_deps, apply_update

        old_deps = ["fastapi>=0.115.0", "torch>=2.1.0"]
        new_deps = [
            "fastapi>=0.115.0",
            "torch>=2.6.0",
            "torchaudio>=2.6.0",
            "nvidia-cublas-cu12>=12.4",
            "rocm-sdk>=7.0",
            "httpx>=0.27.0",
        ]
        safe = _extract_safe_new_deps(old_deps, new_deps)
        assert safe == ["httpx>=0.27.0"]

        # Repository non-Git o sporco deve essere rifiutato prima di lanciare git pull
        with pytest.raises(RuntimeError):
            apply_update(repo_root=tmp_path)

    def test_updater_api_endpoints_and_active_job_guard(self, tmp_path: Path):
        from ghepensai.model_manager import ModelManager
        from ghepensai.server.app import create_app
        from ghepensai.server.jobs import JobStatus, PipelineJobManager
        from ghepensai.server.store import ProjectStore

        store = ProjectStore(projects_dir=tmp_path / "projects")
        mm = ModelManager(models_dir=tmp_path / "models")
        jm = PipelineJobManager(store=store, model_manager=mm)
        restarted: list[bool] = []
        app = create_app(
            store=store,
            model_manager=mm,
            job_manager=jm,
            auto_shutdown=False,
            on_restart=lambda: restarted.append(True),
        )
        client = TestClient(app)

        fake_check = {
            "enabled": True,
            "offline": False,
            "current_version": "v0.6.3-beta",
            "latest_version": "v0.6.4-beta",
            "update_available": True,
            "release_name": "v0.6.4-beta",
            "release_notes": "Bugfix",
            "release_url": "https://github.com/DDR-web/GhePensAI/releases",
            "published_at": "",
            "is_prerelease": True,
            "can_auto_update": True,
            "cannot_update_reason": None,
        }
        with patch("ghepensai.server.app.check_for_updates", return_value=fake_check):
            rc = client.get("/api/system/update-check?force=true")
            assert rc.status_code == 200
            assert rc.json()["update_available"] is True

        # Con un job attivo, POST /api/system/update-apply deve rispondere 409 Conflict
        jm._jobs["busy_1"] = JobStatus(job_id="busy_1", kind="analyze", status="running")
        r409 = client.post("/api/system/update-apply")
        assert r409.status_code == 409
        assert restarted == []

        # Con nessun job attivo, esegue apply_update e invoca on_restart
        jm._jobs["busy_1"].status = "completed"
        fake_apply = {
            "ok": True,
            "updated": True,
            "old_commit": "aaa1111",
            "new_commit": "bbb2222",
            "new_version": "v0.6.4-beta",
            "installed_deps": [],
            "restarting": True,
        }
        with patch("ghepensai.server.app.apply_update", return_value=fake_apply):
            r200 = client.post("/api/system/update-apply")
            assert r200.status_code == 200
            assert r200.json()["new_version"] == "v0.6.4-beta"
            assert r200.json()["previous_instance"] == client.get("/api/system/info").json()["instance_id"]
            assert not client.app.state.window_loaded.is_set()
            assert client.get("/").status_code == 200
            assert client.app.state.window_loaded.is_set()
            assert restarted == [True]
        jm.shutdown()
