"""
Test Suite — Phase 2 Sala Prove Mini-Mixer + Phase 1 Accuracy Fixes
====================================================================
Copre:
  1. Fix duplicazione accordi sui confini tra strofa / ritornello / strumentale (`aligner.py`).
  2. Fix struttura: parole-hook singole di fine strofa non creano falsi `Ritornello` di 1 riga;
     turnaround <16s sono `[Strumentale]` e non `[Assolo]`.
  3. Fix filtro anti-allucinazione su parole ripetute spaziate nell'outro (`whisper_adapter.py`).
  4. Phase 2 DSP Engine (`ghepensai/mixer/engine.py`):
     - Preset `MIXER_PRESETS` & `build_preset_state`
     - `apply_channel_dsp` (warmth, punch, space, room_cleanup, mute, pan) via Spotify `pedalboard`
     - `render_mix` (Mix completo, Solo, Mute, Minus-One, normalizzazione `-14 LUFS`, zero clipping)
     - `export_stems_zip` (archivio ZIP valido con tutti gli stem)
  5. Phase 2 FastAPI Endpoints (`/api/mixer/presets`, `/api/mixer/sessions`, `/state`, `/stem/{name}`,
     `/render-preview`, `/export` mix/minus_one/stems_zip, `/send-to-songbook`).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner
from ghepensai.aggregator.structure import StructureConfig, StructureDetector
from ghepensai.mixer.engine import (
    MIXER_PRESETS,
    apply_channel_dsp,
    build_preset_state,
    export_stems_zip,
    render_mix,
)
from ghepensai.model_manager import ModelManager
from ghepensai.models import (
    AlignedLine,
    ChordEvent,
    ChordTimeline,
    MixerSession,
    MixerState,
    StemChannelState,
    Transcript,
    WordEvent,
)
from ghepensai.server.app import create_app
from ghepensai.server.store import MixerStore, ProjectStore
from ghepensai.transcriber.whisper_adapter import WhisperTranscriber


def _make_tone_wav(path: Path, freq: float = 220.0, duration: float = 1.5, sr: int = 44100, amp: float = 0.2) -> Path:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, samplerate=sr, subtype="PCM_16")
    return path


# ===========================================================================
# 1. Fix Accordi Duplicati, Struttura & Allucinazioni Outro
# ===========================================================================


class TestSongbookBugfixes:
    def test_no_duplicate_chord_across_verse_and_chorus_boundary(self):
        """
        Un singolo ChordEvent che attraversa il confine tra fine strofa e inizio ritornello
        (o fine verso e inizio strumentale) deve comparire su UNA SOLA riga, mai duplicato!
        """
        words = [
            WordEvent(start_time=0.0, end_time=1.0, text="Fine"),
            WordEvent(start_time=1.1, end_time=2.0, text="strofa"),
            # Pausa 1.0s -> nuova riga (ritornello)
            WordEvent(start_time=3.0, end_time=4.0, text="Inizio"),
            WordEvent(start_time=4.1, end_time=5.0, text="ritornello"),
        ]
        # G inizia a 1.8s (0.2s prima della fine di riga 1) e dura fino a 4.0s -> anticipazione di riga 2!
        # Am dura da 0.0 a 1.8s -> appartiene solo a riga 1.
        # C dura da 4.0 a 5.0s -> appartiene solo a riga 2.
        timeline = ChordTimeline(
            events=[
                ChordEvent(start_time=0.0, end_time=1.8, chord_label="Am", confidence=0.9),
                ChordEvent(start_time=1.8, end_time=4.0, chord_label="G", confidence=0.9),
                ChordEvent(start_time=4.0, end_time=5.0, chord_label="C", confidence=0.9),
            ],
            bpm=120.0,
            estimated_key="Am",
            duration_seconds=5.0,
        )
        tr = Transcript(language="it", words=words, raw_text="Fine strofa Inizio ritornello")
        lines = ChordTextAligner(AlignerConfig(gap_threshold=0.8, min_instrumental_gap=2.0)).align(timeline, tr)
        assert len(lines) == 2
        # G NON deve essere duplicato sia su riga 1 sia su riga 2!
        g_count = sum(line.chords_above.count("G") for line in lines)
        assert g_count == 1, f"G duplicato tra le righe: {[l.chords_above for l in lines]}"
        # Poiché G attacca negli ultimi 0.2s di riga 1 e risuona per 1.0s su riga 2, va su riga 2!
        assert "G" in lines[1].chords_above
        assert "G" not in lines[0].chords_above

    def test_sustaining_chord_not_duplicated_onto_instrumental_gap(self):
        """L'ultimo accordo che attacca dentro la riga cantata non va duplicato sull'inizio dello [Strumentale]."""
        words = [
            WordEvent(start_time=0.0, end_time=1.5, text="Californication"),
            WordEvent(start_time=6.0, end_time=7.5, text="Prossima"),
        ]
        timeline = ChordTimeline(
            events=[
                ChordEvent(start_time=0.0, end_time=0.8, chord_label="F", confidence=0.9),
                ChordEvent(start_time=0.8, end_time=3.0, chord_label="Dm", confidence=0.9),
                ChordEvent(start_time=3.0, end_time=6.0, chord_label="Am", confidence=0.9),
                ChordEvent(start_time=6.0, end_time=8.0, chord_label="G", confidence=0.9),
            ],
            bpm=96.0,
            estimated_key="Am",
            duration_seconds=8.0,
        )
        tr = Transcript(language="en", words=words, raw_text="Californication Prossima")
        lines = ChordTextAligner(AlignerConfig(min_instrumental_gap=2.0)).align(timeline, tr)
        assert len(lines) == 3  # testo, [Strumentale], testo
        dm_total = sum(line.chords_above.count("Dm") for line in lines)
        assert dm_total == 1, f"Dm duplicato: {[l.chords_above for l in lines]}"

    def test_single_hook_word_does_not_create_fake_chorus_and_short_break_is_not_assolo(self):
        """Una singola parola finale ripetuta ('Californication') non crea un falso Ritornello di 1 parola."""
        lines = [
            AlignedLine(line_text="Psychic spies from China try to steal your mind", start_time=0.0, end_time=4.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Californication", start_time=4.3, end_time=5.5, chords_above=["Dm"], chord_positions=[0]),
            AlignedLine(line_text="[Strumentale] __INSTRUMENTAL_ZONE__", start_time=5.5, end_time=15.0, chords_above=["Am", "F"], chord_positions=[0, 6]),
            AlignedLine(line_text="Space may be the final frontier made in Hollywood", start_time=15.0, end_time=19.0, chords_above=["Am", "F"], chord_positions=[0, 20]),
            AlignedLine(line_text="Californication", start_time=19.3, end_time=20.5, chords_above=["Dm"], chord_positions=[0]),
            # Vero ritornello multi-parola
            AlignedLine(line_text="Dream of Californication tonight", start_time=23.0, end_time=26.0, chords_above=["C", "G", "Dm"], chord_positions=[0, 10, 20]),
            AlignedLine(line_text="Dream of Californication forever", start_time=26.3, end_time=29.0, chords_above=["C", "G", "Dm"], chord_positions=[0, 10, 20]),
            AlignedLine(line_text="Another unique verse narrative line here", start_time=33.0, end_time=37.0, chords_above=["Am", "F"], chord_positions=[0, 15]),
            AlignedLine(line_text="Dream of Californication tonight", start_time=40.0, end_time=43.0, chords_above=["C", "G", "Dm"], chord_positions=[0, 10, 20]),
            AlignedLine(line_text="Dream of Californication forever", start_time=43.3, end_time=46.0, chords_above=["C", "G", "Dm"], chord_positions=[0, 10, 20]),
        ]
        tl = ChordTimeline(events=[], bpm=96.0, estimated_key="Am", duration_seconds=46.0)
        sheet = StructureDetector(StructureConfig()).detect(lines, tl, bpm=96.0, title="Hook Test", duration_seconds=46.0)
        chorus_sections = [s for s in sheet.sections if s.label == "Ritornello"]
        assert len(chorus_sections) == 2
        # Nessuna sezione Ritornello deve essere composta dalla sola parola "Californication"
        for cs in chorus_sections:
            assert len(cs.lines) >= 2

    def test_spaced_outro_hallucination_loop_filtered(self):
        """Rimuove allucinazioni spaziate di fine brano tipo 'education, [3.6s] education, [3.5s] education'."""
        words = [
            WordEvent(start_time=1.0, end_time=1.4, text="Firstborn"),
            WordEvent(start_time=1.5, end_time=2.0, text="unicorn"),
            WordEvent(start_time=2.2, end_time=2.8, text="dream"),
            WordEvent(start_time=3.0, end_time=3.5, text="again"),
            WordEvent(start_time=10.0, end_time=10.8, text="education,"),
            WordEvent(start_time=14.4, end_time=15.7, text="education,"),
            WordEvent(start_time=19.3, end_time=20.5, text="education"),
        ]
        cleaned, n_removed = WhisperTranscriber._filter_hallucination_loops(words)
        assert n_removed == 3
        assert [w.text for w in cleaned] == ["Firstborn", "unicorn", "dream", "again"]


# ===========================================================================
# 2. Phase 2 — Spotify Pedalboard DSP Engine & -14 LUFS Export
# ===========================================================================


class TestPhase2MixerEngine:
    def test_presets_build_all_6_channels(self):
        assert "rehearsal_fix" in MIXER_PRESETS
        assert "clean_demo" in MIXER_PRESETS
        st = build_preset_state("rehearsal_fix")
        assert st.room_cleanup is True
        assert set(st.channels.keys()) == {"vocals", "guitar", "bass", "drums", "piano", "other"}
        assert st.channels["vocals"].volume_db > 0

    def test_pedalboard_channel_dsp_and_mute_pan(self):
        sr = 44100
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=0)

        ch_active = StemChannelState(
            stem_name="vocals",
            volume_db=2.0,
            pan=-0.8,
            warmth=40.0,
            punch=50.0,
            space=30.0,
        )
        out = apply_channel_dsp(stereo, sr, ch_active, room_cleanup=True)
        assert out.shape == stereo.shape
        assert np.isfinite(out).all()
        # Pan a sinistra (-0.8) -> canale L più forte del canale R
        assert float(np.sqrt(np.mean(out[0] ** 2))) > float(np.sqrt(np.mean(out[1] ** 2)))

        # Mute produce silenzio esatto
        ch_muted = StemChannelState(stem_name="vocals", mute=True)
        out_m = apply_channel_dsp(stereo, sr, ch_muted)
        assert float(np.max(np.abs(out_m))) == 0.0

    def test_render_mix_minus_one_lufs_and_stems_zip(self, tmp_path: Path):
        stems = {
            "vocals": str(_make_tone_wav(tmp_path / "vocals.wav", freq=440.0)),
            "guitar": str(_make_tone_wav(tmp_path / "guitar.wav", freq=330.0)),
            "bass": str(_make_tone_wav(tmp_path / "bass.wav", freq=110.0)),
            "drums": str(_make_tone_wav(tmp_path / "drums.wav", freq=180.0)),
            "piano": str(_make_tone_wav(tmp_path / "piano.wav", freq=523.0)),
            "other": str(_make_tone_wav(tmp_path / "other.wav", freq=660.0)),
        }
        state = build_preset_state("clean_demo")

        # 1. Mix completo WAV con normalizzazione -14 LUFS e zero clipping
        mix_wav = tmp_path / "mix.wav"
        meta = render_mix(stems, state, mix_wav, audio_format="wav")
        assert mix_wav.exists()
        assert len(meta["active_stems"]) == 6
        assert meta["peak_dbfs"] <= 0.0
        assert -18.0 <= meta["integrated_lufs"] <= -10.0

        # 2. Minus-One senza chitarra (FLAC)
        minus_flac = tmp_path / "minus_guitar.flac"
        meta_m1 = render_mix(stems, state, minus_flac, exclude_stem="guitar", audio_format="flac")
        assert minus_flac.exists()
        assert "guitar" not in meta_m1["active_stems"]
        assert len(meta_m1["active_stems"]) == 5

        # 3. Stems ZIP
        zip_out = tmp_path / "stems.zip"
        export_stems_zip(stems, state, zip_out, apply_dsp=True, audio_format="wav")
        assert zip_out.exists()
        with zipfile.ZipFile(zip_out, "r") as zf:
            names = zf.namelist()
            assert len(names) == 6
            assert any("vocals" in n for n in names)


# ===========================================================================
# 3. Phase 2 — FastAPI Mixer Endpoints & Send-To-Songbook Handoff
# ===========================================================================


class TestPhase2MixerAPI:
    def test_mixer_crud_state_stream_preview_export_and_handoff(self, tmp_path: Path):
        store = ProjectStore(projects_dir=tmp_path / "projects")
        mixer_store = MixerStore(mixer_dir=tmp_path / "mixer")
        mm = ModelManager(models_dir=tmp_path / "models")

        src_wav = _make_tone_wav(tmp_path / "rehearsal.wav", freq=220.0)
        stems = {
            "vocals": str(_make_tone_wav(tmp_path / "vocals.wav", freq=440.0)),
            "guitar": str(_make_tone_wav(tmp_path / "guitar.wav", freq=330.0)),
            "bass": str(_make_tone_wav(tmp_path / "bass.wav", freq=110.0)),
            "drums": str(_make_tone_wav(tmp_path / "drums.wav", freq=180.0)),
            "piano": str(_make_tone_wav(tmp_path / "piano.wav", freq=523.0)),
            "other": str(_make_tone_wav(tmp_path / "other.wav", freq=660.0)),
        }
        sess = MixerSession(
            session_id="mix_test_01",
            title="Prova Sala Test 音楽",
            created_at="2026-12-04T18:00:00",
            source_audio=str(src_wav),
            duration_seconds=1.5,
            sample_rate=44100,
            tier_used="studio",
            separation_engine="bs_roformer_6s",
            stems=stems,
            mixer_state=build_preset_state("rehearsal_fix"),
        )
        mixer_store.save(sess)

        app = create_app(store=store, model_manager=mm, mixer_store=mixer_store)
        client = TestClient(app)

        # Presets & Sessions list
        r_pre = client.get("/api/mixer/presets")
        assert r_pre.status_code == 200
        assert len(r_pre.json()["presets"]) >= 5

        r_list = client.get("/api/mixer/sessions")
        assert r_list.status_code == 200
        assert len(r_list.json()["sessions"]) == 1

        # PATCH state
        new_state = build_preset_state("live_punch")
        new_state.channels["guitar"].mute = True
        r_patch = client.patch("/api/mixer/sessions/mix_test_01/state", json=new_state.model_dump())
        assert r_patch.status_code == 200
        assert r_patch.json()["mixer_state"]["channels"]["guitar"]["mute"] is True

        # HTTP 206 Range streaming of stem
        r_range = client.get(
            "/api/mixer/sessions/mix_test_01/stem/vocals",
            headers={"Range": "bytes=0-255"},
        )
        assert r_range.status_code == 206
        assert len(r_range.content) == 256

        # Render Master Preview (-14 LUFS)
        r_prev = client.post("/api/mixer/sessions/mix_test_01/render-preview", json=new_state.model_dump())
        assert r_prev.status_code == 200
        assert "preview_url" in r_prev.json()
        r_prev_audio = client.get(r_prev.json()["preview_url"])
        assert r_prev_audio.status_code == 200
        assert r_prev_audio.content[:4] == b"RIFF"

        # Export Minus-One WAV + Stems ZIP
        r_m1 = client.post(
            "/api/mixer/sessions/mix_test_01/export",
            json={"mode": "minus_one", "audio_format": "wav", "exclude_stem": "vocals"},
        )
        assert r_m1.status_code == 200
        assert r_m1.content[:4] == b"RIFF"

        r_zip = client.post(
            "/api/mixer/sessions/mix_test_01/export",
            json={"mode": "stems_zip", "audio_format": "wav"},
        )
        assert r_zip.status_code == 200
        assert r_zip.content[:2] == b"PK"

        # Send-to-Songbook handoff (mock submit_analysis so no heavy ML runs in unit test)
        with patch("ghepensai.server.jobs.PipelineJobManager.submit_analysis", return_value="job_sb_99") as m_sub:
            r_send = client.post("/api/mixer/sessions/mix_test_01/send-to-songbook", json={})
            assert r_send.status_code == 200
            body = r_send.json()
            assert body["job_id"] == "job_sb_99"
            assert body["project_id"]
            assert m_sub.called
            # Il file mixed.wav passato al Canzoniere deve esistere su disco!
            passed_audio = m_sub.call_args.kwargs["audio_path"]
            assert Path(passed_audio).exists()

        # Export single_stem (solo Basso)
        r_single = client.post(
            "/api/mixer/sessions/mix_test_01/export",
            json={
                "mode": "single_stem",
                "target_stem": "bass",
                "audio_format": "wav",
                "apply_dsp": True,
            },
        )
        assert r_single.status_code == 200
        assert r_single.content[:4] == b"RIFF"

    def test_noise_gate_bass_antilimiter_and_three_reverbs(self):
        sr = 44100
        # 1. Noise Gate: -48 dBFS hum nella prima metà, -10 dBFS nota nella seconda metà
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        hum = 0.004 * np.sin(2 * np.pi * 60.0 * t[:sr])
        note = 0.32 * np.sin(2 * np.pi * 110.0 * t[sr:])
        mono = np.concatenate([hum, note])
        stereo = np.stack([mono, mono], axis=0)

        ch_gated = StemChannelState(stem_name="bass", gate_threshold_db=-30.0)
        out_gated = apply_channel_dsp(stereo, sr, ch_gated)
        hum_rms_in = float(np.sqrt(np.mean(stereo[:, int(sr * 0.2) : int(sr * 0.8)] ** 2)))
        hum_rms_out = float(np.sqrt(np.mean(out_gated[:, int(sr * 0.2) : int(sr * 0.8)] ** 2)))
        note_rms_out = float(np.sqrt(np.mean(out_gated[:, int(sr * 1.2) : int(sr * 1.8)] ** 2)))
        assert hum_rms_out < hum_rms_in * 0.35, f"Gate did not attenuate hum enough: {hum_rms_out} vs {hum_rms_in}"
        assert note_rms_out > 0.15, f"Gate cut loud note: {note_rms_out}"

        # 2. Bass boost +12 dB con warmth & punch: zero clipping (> 0.99 vietato)
        loud_bass = 0.55 * np.sin(2 * np.pi * 82.4 * t)
        bass_stereo = np.stack([loud_bass, loud_bass], axis=0)
        ch_boost = StemChannelState(stem_name="bass", volume_db=12.0, warmth=80.0, punch=60.0)
        out_boost = apply_channel_dsp(bass_stereo, sr, ch_boost)
        peak = float(np.max(np.abs(out_boost)))
        assert peak <= 0.99, f"Bass +12 dB clipped: peak={peak}"

        # 3. 3 Riverberi distinti (Stanza < Sala < Chiesa per energia coda)
        burst = np.zeros(sr * 3, dtype=np.float32)
        burst[: int(sr * 0.12)] = 0.5 * np.sin(2 * np.pi * 440.0 * t[: int(sr * 0.12)])
        burst_stereo = np.stack([burst, burst], axis=0)
        tail_slice = slice(int(sr * 0.6), int(sr * 2.5))
        energies = {}
        for rtype in ("room", "hall", "church"):
            ch_rev = StemChannelState(stem_name="vocals", space=75.0, reverb_type=rtype)
            out_rev = apply_channel_dsp(burst_stereo, sr, ch_rev)
            energies[rtype] = float(np.sqrt(np.mean(out_rev[:, tail_slice] ** 2)))
        assert energies["church"] > energies["hall"] > energies["room"], f"Unexpected reverb tail order: {energies}"


def test_master_meter_matches_final_audio(tmp_path):
    import pyloudnorm as pyln

    from ghepensai.mixer.engine import _apply_master_loudness

    sr = 44100
    tone = np.tile(.2 * np.sin(np.arange(sr) * 2 * np.pi * 440 / sr), (2, 1))
    for transient in (False, True):
        if transient:
            tone[:, sr // 2] = 4
        audio, lufs, peak = _apply_master_loudness(tone, sr)
        assert peak <= -.5
        assert np.max(np.abs(audio)) <= 10 ** (-.5 / 20) + 1e-6
        assert lufs == pytest.approx(pyln.Meter(sr).integrated_loudness(audio.T), abs=.01)
        if not transient:
            assert lufs == pytest.approx(-14, abs=.05)
    assert _apply_master_loudness(tone[:, :100], sr)[1] is None
    assert _apply_master_loudness(np.zeros_like(tone), sr)[1] is None


def test_stereo_pan_preserves_opposite_side():
    from ghepensai.mixer.engine import _apply_constant_power_pan

    signal = np.eye(2, dtype=np.float32)
    for pan, side in [(-1, 0), (1, 1)]:
        out = _apply_constant_power_pan(signal, pan)
        np.testing.assert_allclose(out[side], [1, 1])
        np.testing.assert_allclose(out[1-side], 0, atol=1e-6)
    np.testing.assert_array_equal(signal, np.eye(2))


def test_raw_stem_and_zip_ignore_dereverb(tmp_path):
    from ghepensai.mixer.engine import export_single_stem

    original = _make_tone_wav(tmp_path / "source.wav", 110)
    dry = _make_tone_wav(tmp_path / "dry.wav", 660)
    state = build_preset_state("rehearsal_fix")
    state.channels["vocals"].dereverb = True
    for dsp in [False, True]:
        opts = dict(stems={"vocals": str(original)}, mixer_state=state,
                    dereverbed_stems={"vocals": str(dry)}, apply_dsp=dsp)
        single = export_single_stem(stem_name="vocals", output_path=tmp_path / "one.wav", **opts)
        archive = export_stems_zip(zip_path=tmp_path / "all.zip", **opts)
        with zipfile.ZipFile(archive) as zf:
            assert zf.read(zf.namelist()[0]) == single.read_bytes()
        assert (single.read_bytes() == original.read_bytes()) is not dsp


def test_silent_mix_preserves_short_and_unequal_lengths(tmp_path):
    stems = {name: str(_make_tone_wav(tmp_path / f"{name}.wav", duration=d))
             for name, d in [("vocals", .1), ("piano", .3)]}
    state = build_preset_state("raw")
    for muted in (False, True):
        for ch in state.channels.values():
            ch.mute = muted
        path = tmp_path / "mix.wav"
        render_mix(stems, state, path)
        data, sr = sf.read(path)
        assert len(data) == round(.3 * sr)
        assert bool(np.any(data)) != muted


def test_score_focus_mix_resamples_stem_and_keeps_originals(tmp_path):
    from types import SimpleNamespace

    from fastapi import FastAPI

    from ghepensai.server.scores import register_scores

    app = FastAPI()
    register_scores(app, SimpleNamespace(store=SimpleNamespace(projects_dir=tmp_path)))
    score_id = "a" * 32
    folder = tmp_path / "_scores" / score_id
    folder.mkdir(parents=True)
    (folder / "score.json").write_text("{}")
    mix, bass = folder / "mix.wav", folder / "bass.wav"
    url = f"/api/scores/{score_id}/mix"
    client = TestClient(app)
    assert client.get(url + "?focus=true").status_code == 404

    t = np.arange(44100 * 9) / 44100
    low = .12 * np.sin(2 * np.pi * 110 * t)
    high = .20 * np.sin(2 * np.pi * 440 * t)
    sf.write(mix, np.column_stack((low + high, low - high)), 44100)
    sf.write(bass, .12 * np.sin(2 * np.pi * 110 * np.arange(48000 * 8) / 48000), 48000)
    originals = (mix.read_bytes(), bass.read_bytes())
    assert client.get(url).content == originals[0]
    assert not (folder / "focus-bass.wav").exists()
    response = client.get(url + "?focus=true", headers={"Range": "bytes=0-43"})
    assert response.status_code == 206 and response.content.startswith(b"RIFF")
    with patch("ghepensai.server.scores._focus_preview", side_effect=AssertionError):
        assert client.get(url + "?focus=true").status_code == 200
    audio, rate = sf.read(folder / "focus-bass.wav")
    assert rate == 44100 and audio.shape == (len(t), 2)
    assert np.allclose((audio[:, 0] - audio[:, 1]) / 2, high, atol=.0001)
    expected = low.copy()
    expected[:8 * rate] *= 2
    assert np.allclose(audio.mean(axis=1), expected, atol=.001)
    assert (mix.read_bytes(), bass.read_bytes()) == originals


def test_score_focus_peak_protection_uses_one_gain(tmp_path):
    from ghepensai.server.scores import _focus_preview

    mix, stem, output = (tmp_path / name for name in ("mix.wav", "stem.wav", "focus.wav"))
    audio = np.r_[np.full(32000, .8), np.full(8000, .2)]
    sf.write(mix, audio, 8000)
    sf.write(stem, np.column_stack((audio, audio)), 8000)
    _focus_preview(mix, stem, output)
    data, rate = sf.read(output)
    assert rate == 8000 and data.shape == audio.shape
    assert np.max(np.abs(data)) == pytest.approx(10 ** (-.5 / 20), abs=.00004)
    assert data[0] == pytest.approx(4 * data[-1], abs=.0002)


def test_mixer_mp3_bitrate(tmp_path):
    import shutil

    from ghepensai.mixer.engine import export_single_stem

    if not shutil.which("ffmpeg"):
        pytest.skip("Serve FFmpeg")
    stems = {"bass": str(_make_tone_wav(tmp_path / "bass.wav", freq=110.0))}
    state = build_preset_state("rehearsal_fix")
    sizes = []
    for bitrate in (128, 320):
        path = export_single_stem(
            stems, "bass", state, tmp_path / f"bass-{bitrate}.mp3",
            audio_format="mp3", bitrate=bitrate, apply_dsp=False,
        )
        sizes.append(path.stat().st_size)
    assert 0 < 2 * sizes[0] < sizes[1]
    archive = export_stems_zip(
        stems, state, tmp_path / "tracce.zip", audio_format="mp3", bitrate=128, apply_dsp=False
    )
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.infolist()[0].file_size == sizes[0]
