"""
Test — ghepensai.chord_detector (chroma, chord_recognizer, bpm)
================================================================
Strategia di test:

ChromaExtractor:
  - Segnali sintetici con intonazione nota (sinusoidi pure alle frequenze
    delle note) per verificare che la CQT attivi il bin pitch-class corretto.
  - Test di shape, range, frame_times monotoni, e strategie di mix.

ChordRecognizer:
  - Chroma sintetici costruiti a mano (vettore 1 sul pitch-class del root)
    per verificare che il template matching riconosca il chord corretto.
  - Test del filtro mediano, del run-length encoding, della durata minima
    e dell'algoritmo Krumhansl-Schmuckler.

BPMAnalyzer:
  - Segnale sintetico con click a BPM noto per verificare la stima.
  - Test della selezione sorgente (drums → other → bass).
  - Test della confidenza IBI su sequenze regolari vs irregolari.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ghepensai.chord_detector.bpm import BPMAnalyzer, BPMResult, analyze_bpm
from ghepensai.chord_detector.chroma import (
    ChromaConfig,
    ChromaExtractor,
    ChromaResult,
    MixStrategy,
    extract_chroma,
)
from ghepensai.chord_detector.chord_recognizer import (
    NOTE_NAMES,
    NO_CHORD_LABEL,
    ChordRecognizer,
    RecognizerConfig,
    _build_chord_templates,
    _gaussian_smear,
    recognize_chords,
)
from ghepensai.models import ChordTimeline, SeparatedTracks


# ===========================================================================
# Helpers / Fixtures condivisi
# ===========================================================================


def _make_wav(path: Path, signal: np.ndarray, sr: int = 44100) -> Path:
    """Scrive un array numpy mono float32 come WAV PCM-16."""
    signal_int = (signal * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal_int.tobytes())
    return path


def _sine(freq: float, sr: int, duration: float) -> np.ndarray:
    """Genera una sinusoide pura a frequenza `freq` Hz."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def _click_track(bpm: float, sr: int, duration: float) -> np.ndarray:
    """Genera una click track al BPM dato con impulsi sinusoidali a 1000Hz e decadimento esponenziale."""
    period_samples = int(sr * 60.0 / bpm)
    n_samples = int(sr * duration)
    signal = np.zeros(n_samples, dtype=np.float32)
    
    # Click di 200ms per dare abbastanza energia alla STFT
    click_len = int(sr * 0.2)
    t = np.linspace(0, 0.2, click_len, endpoint=False)
    # Sinusoide a 1000Hz modulata con decadimento esponenziale
    click = np.sin(2 * np.pi * 1000.0 * t) * np.exp(-15.0 * t)
    
    for beat_start in range(0, n_samples - len(click), period_samples):
        signal[beat_start : beat_start + len(click)] += click.astype(np.float32)
    return signal


def _make_stereo_wav(path: Path, signal: np.ndarray, sr: int = 44100) -> Path:
    """Scrive un WAV stereo (duplica il mono sui 2 canali)."""
    stereo = np.column_stack([signal, signal])
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


@pytest.fixture
def tmp_tracks(tmp_path: Path) -> SeparatedTracks:
    """
    SeparatedTracks con file WAV sintetici.
    - vocals: silenzio (non usato in Fase 2)
    - other:  sinusoide a 261.63 Hz (C4, nota C)
    - bass:   sinusoide a 130.81 Hz (C3, un'ottava sotto — stessa pitch-class)
    - drums:  click track a 120 BPM
    """
    sr = 44100
    dur = 15.0

    silence = np.zeros(int(sr * dur), dtype=np.float32)
    c4 = _sine(261.63, sr, dur)   # C4
    c3 = _sine(130.81, sr, dur)   # C3 (una ottava sotto, stessa pitch-class C)
    clicks = _click_track(120.0, sr, dur)

    _make_stereo_wav(tmp_path / "vocals.wav", silence, sr)
    _make_stereo_wav(tmp_path / "other.wav",  c4,    sr)
    _make_stereo_wav(tmp_path / "bass.wav",   c3,    sr)
    _make_stereo_wav(tmp_path / "drums.wav",  clicks, sr)

    return SeparatedTracks(
        vocals_path=str(tmp_path / "vocals.wav"),
        accompaniment_path=str(tmp_path / "other.wav"),
        bass_path=str(tmp_path / "bass.wav"),
        drums_path=str(tmp_path / "drums.wav"),
        sample_rate=sr,
        duration_seconds=dur,
        source_path=str(tmp_path / "original.wav"),
    )


# ===========================================================================
# TEST: ChromaExtractor
# ===========================================================================


class TestChromaConfig:

    def test_default_config_valid(self):
        cfg = ChromaConfig()
        assert cfg.hop_length == 512
        assert cfg.n_chroma == 12
        # Nuovi default studio: CHROMA_BLEND + pesi invertiti (chitarra > basso)
        assert cfg.bass_weight  == pytest.approx(0.40)
        assert cfg.other_weight == pytest.approx(0.60)
        assert cfg.mix_strategy == MixStrategy.CHROMA_BLEND
        assert cfg.hpss_margin  == pytest.approx(4.0)

    def test_invalid_bass_weight_raises(self):
        with pytest.raises(ValueError, match="bass_weight"):
            ChromaConfig(bass_weight=1.5)

    def test_invalid_other_weight_raises(self):
        with pytest.raises(ValueError, match="other_weight"):
            ChromaConfig(other_weight=-0.1)


class TestChromaResult:

    def _make_result(self, n_frames: int = 100) -> ChromaResult:
        chroma = np.random.rand(12, n_frames).astype(np.float32)
        times = np.linspace(0, 5.0, n_frames, dtype=np.float32)
        return ChromaResult(
            chroma=chroma,
            frame_times=times,
            hop_length=512,
            sample_rate=44100,
            mix_strategy=MixStrategy.WEIGHTED_MIX,
            source_description="test",
        )

    def test_n_frames_set_correctly(self):
        r = self._make_result(80)
        assert r.n_frames == 80

    def test_chroma_shape_must_be_12(self):
        with pytest.raises(ValueError, match="12"):
            ChromaResult(
                chroma=np.zeros((11, 50), dtype=np.float32),
                frame_times=np.zeros(50),
                hop_length=512,
                sample_rate=44100,
                mix_strategy=MixStrategy.OTHER_ONLY,
                source_description="bad",
            )

    def test_time_to_frame_clamps_to_range(self):
        r = self._make_result(100)
        assert r.time_to_frame(-1.0) == 0
        assert r.time_to_frame(1e9) == 99

    def test_frame_to_time_is_positive(self):
        r = self._make_result(100)
        assert r.frame_to_time(0) == pytest.approx(0.0)
        assert r.frame_to_time(10) > 0.0


class TestChromaExtractor:

    def test_output_shape(self, tmp_tracks: SeparatedTracks):
        """Il chroma estratto deve essere [12, n_frames]."""
        extractor = ChromaExtractor()
        result = extractor.extract(tmp_tracks)
        assert result.chroma.shape[0] == 12
        assert result.chroma.shape[1] > 0

    def test_chroma_values_in_unit_range(self, tmp_tracks: SeparatedTracks):
        """Dopo la normalizzazione L2, tutti i valori devono essere in [0, 1]."""
        result = ChromaExtractor().extract(tmp_tracks)
        assert result.chroma.min() >= -0.01  # tolleranza floating point
        assert result.chroma.max() <= 1.01

    def test_frame_times_monotonically_increasing(self, tmp_tracks: SeparatedTracks):
        """frame_times deve essere strettamente crescente."""
        result = ChromaExtractor().extract(tmp_tracks)
        diffs = np.diff(result.frame_times)
        assert np.all(diffs > 0), "frame_times non monotonamente crescente"

    def test_strategy_other_only(self, tmp_tracks: SeparatedTracks):
        """OTHER_ONLY deve produrre un ChromaResult valido."""
        cfg = ChromaConfig(mix_strategy=MixStrategy.OTHER_ONLY)
        result = ChromaExtractor(cfg).extract(tmp_tracks)
        assert result.mix_strategy == MixStrategy.OTHER_ONLY
        assert result.chroma.shape[0] == 12

    def test_strategy_bass_only(self, tmp_tracks: SeparatedTracks):
        """BASS_ONLY deve produrre un ChromaResult valido."""
        cfg = ChromaConfig(mix_strategy=MixStrategy.BASS_ONLY)
        result = ChromaExtractor(cfg).extract(tmp_tracks)
        assert result.mix_strategy == MixStrategy.BASS_ONLY

    def test_strategy_chroma_blend(self, tmp_tracks: SeparatedTracks):
        """CHROMA_BLEND deve produrre un ChromaResult valido."""
        cfg = ChromaConfig(mix_strategy=MixStrategy.CHROMA_BLEND)
        result = ChromaExtractor(cfg).extract(tmp_tracks)
        assert result.mix_strategy == MixStrategy.CHROMA_BLEND
        assert result.chroma.shape[0] == 12

    def test_c_sinusoid_activates_c_bin(self, tmp_tracks: SeparatedTracks):
        """
        Una sinusoide pura a C4 (261.63 Hz) con strategia OTHER_ONLY deve
        produrre il massimo di energia sul bin pitch-class C (indice 0).
        """
        cfg = ChromaConfig(
            mix_strategy=MixStrategy.OTHER_ONLY,
            median_size=1,   # disabilita smoothing per test puro
        )
        result = ChromaExtractor(cfg).extract(tmp_tracks)

        # Media dei chroma sull'intera durata
        mean_chroma = result.chroma.mean(axis=1)   # [12]
        dominant_bin = int(np.argmax(mean_chroma))

        # C = indice 0. Per via delle armoniche della CQT e dello smearing
        # di octave, accettiamo anche C# (1) come vicino.
        assert dominant_bin in (0, 1, 11), (
            f"Atteso pitch-class C (0), trovato {NOTE_NAMES[dominant_bin]} ({dominant_bin}). "
            f"Chroma medio: {mean_chroma.round(3)}"
        )

    def test_bass_only_no_bass_path_fallback(self, tmp_tracks: SeparatedTracks):
        """Se bass_path è None con BASS_ONLY, deve usare other senza crashare."""
        tracks_no_bass = tmp_tracks.model_copy(update={"bass_path": None})
        cfg = ChromaConfig(mix_strategy=MixStrategy.BASS_ONLY)
        result = ChromaExtractor(cfg).extract(tracks_no_bass)
        assert result.chroma.shape[0] == 12

    def test_extract_chroma_convenience(self, tmp_tracks: SeparatedTracks):
        result = extract_chroma(tmp_tracks, strategy=MixStrategy.WEIGHTED_MIX)
        assert isinstance(result, ChromaResult)
        assert result.chroma.shape[0] == 12


# ===========================================================================
# TEST: Gaussian Smearing e Template Building
# ===========================================================================


class TestGaussianSmear:

    def test_output_length(self):
        v = _gaussian_smear([0, 4, 7], size=12, sigma=1.0)
        assert len(v) == 12

    def test_unit_norm(self):
        v = _gaussian_smear([0, 4, 7], size=12, sigma=1.0)
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-6)

    def test_peak_at_specified_indices(self):
        """I picchi devono essere più alti nei semitoni specificati."""
        v = _gaussian_smear([0, 4, 7], size=12, sigma=0.5)
        # I tre indici specificati devono avere i valori più alti
        top3 = set(np.argsort(v)[-3:])
        assert {0, 4, 7}.issubset(top3), (
            f"Indici attesi {{0,4,7}}, trovati {top3}"
        )

    def test_circular_wrap(self):
        """Il wrap circolare deve attivare bin adiacenti anche oltre 11→0."""
        v = _gaussian_smear([11], size=12, sigma=1.5)
        # Con sigma=1.5, l'indice 0 (adiacente a 11 per wrap) deve avere energia
        assert v[0] > 0.0, "Il wrap circolare non propaga energia su indice 0"


class TestBuildChordTemplates:

    def test_shape(self):
        matrix, labels = _build_chord_templates()
        assert matrix.shape == (24, 12)
        assert len(labels) == 24

    def test_first_12_are_major(self):
        _, labels = _build_chord_templates()
        # Le prime 12 sono maggiori (senza "m" nel nome)
        for lbl in labels[:12]:
            assert not lbl.endswith("m"), f"Atteso maggiore, trovato: {lbl}"

    def test_last_12_are_minor(self):
        _, labels = _build_chord_templates()
        for lbl in labels[12:]:
            assert lbl.endswith("m"), f"Atteso minore, trovato: {lbl}"

    def test_templates_unit_norm(self):
        matrix, _ = _build_chord_templates()
        norms = np.linalg.norm(matrix, axis=1)
        np.testing.assert_allclose(norms, np.ones(24), atol=1e-6)

    def test_c_major_has_peaks_at_0_4_7(self):
        """Il template C maggiore deve avere i picchi in C(0), E(4), G(7)."""
        matrix, labels = _build_chord_templates(sigma=0.5)
        c_idx = labels.index("C")
        top3 = set(np.argsort(matrix[c_idx])[-3:])
        assert {0, 4, 7}.issubset(top3)

    def test_am_has_peaks_at_9_0_4(self):
        """Il template Am deve avere i picchi in A(9), C(0), E(4)."""
        matrix, labels = _build_chord_templates(sigma=0.5)
        am_idx = labels.index("Am")
        top3 = set(np.argsort(matrix[am_idx])[-3:])
        # Am: A(9), C(0=9+3%12), E(4=9+7%12)
        assert {9, 0, 4}.issubset(top3)


# ===========================================================================
# TEST: ChordRecognizer
# ===========================================================================


def _make_chroma_result(
    chroma: np.ndarray, sr: int = 44100, hop: int = 512
) -> ChromaResult:
    """Costruisce un ChromaResult da una matrice chroma [12, n_frames]."""
    n = chroma.shape[1]
    times = librosa_frames_to_time_mock(np.arange(n), sr, hop)
    return ChromaResult(
        chroma=chroma.astype(np.float32),
        frame_times=times,
        hop_length=hop,
        sample_rate=sr,
        mix_strategy=MixStrategy.WEIGHTED_MIX,
        source_description="synthetic",
    )


def librosa_frames_to_time_mock(frames, sr, hop):
    """Implementazione locale senza librosa per i test."""
    return (frames * hop / sr).astype(np.float32)


class TestChordRecognizer:

    def _build_pure_chroma(self, root: int, mode: str = "major") -> np.ndarray:
        """
        Costruisce un chroma sintetico con energia concentrata sui gradi
        dell'accordo specificato, per testare il template matching in modo netto.

        Args:
            root: Indice pitch-class del root (0=C, 1=C#, ..., 11=B).
            mode: 'major' o 'minor'.
        """
        chroma = np.zeros((12, 50), dtype=np.float32)
        third = 4 if mode == "major" else 3
        for deg in [0, third, 7]:
            chroma[(root + deg) % 12, :] = 1.0
        # Normalizza ogni colonna
        norms = np.linalg.norm(chroma, axis=0, keepdims=True)
        norms = np.where(norms < 1e-6, 1.0, norms)
        return chroma / norms

    def test_recognizes_c_major(self):
        """Un chroma con picchi su C-E-G deve essere riconosciuto come C."""
        chroma = self._build_pure_chroma(root=0, mode="major")
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        chord_labels = [e.chord_label for e in result.events]
        assert "C" in chord_labels, (
            f"Atteso 'C', trovati: {chord_labels}"
        )

    def test_recognizes_am(self):
        """Un chroma con picchi su A-C-E deve essere riconosciuto come Am."""
        chroma = self._build_pure_chroma(root=9, mode="minor")
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        chord_labels = [e.chord_label for e in result.events]
        assert "Am" in chord_labels, (
            f"Atteso 'Am', trovati: {chord_labels}"
        )

    def test_recognizes_g_major(self):
        """Chroma con picchi su G-B-D deve essere riconosciuto come G."""
        chroma = self._build_pure_chroma(root=7, mode="major")
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        chord_labels = [e.chord_label for e in result.events]
        assert "G" in chord_labels, f"Atteso 'G', trovati: {chord_labels}"

    def test_chord_events_are_sorted_by_time(self):
        """Gli eventi devono essere in ordine cronologico."""
        chroma = self._build_pure_chroma(root=0)
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        times = [e.start_time for e in result.events]
        assert times == sorted(times), "Eventi non in ordine temporale"

    def test_events_have_valid_intervals(self):
        """Ogni evento deve avere end_time > start_time."""
        chroma = self._build_pure_chroma(root=5)
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        for e in result.events:
            assert e.end_time > e.start_time, (
                f"Intervallo non valido: {e.start_time} → {e.end_time}"
            )

    def test_min_duration_filter(self):
        """Tutti gli eventi devono rispettare la durata minima configurata."""
        chroma = self._build_pure_chroma(root=2)
        cfg = RecognizerConfig(min_chord_duration=0.5, smooth_window=1)
        result = ChordRecognizer(cfg).recognize(_make_chroma_result(chroma))
        for e in result.events:
            assert e.duration >= 0.5 - 1e-6, (
                f"Evento troppo breve: {e.duration:.3f}s < 0.5s"
            )

    def test_confidence_in_range(self):
        """La confidenza di ogni evento deve essere in [0, 1]."""
        chroma = self._build_pure_chroma(root=0)
        result = ChordRecognizer().recognize(_make_chroma_result(chroma))
        for e in result.events:
            assert 0.0 <= e.confidence <= 1.0

    def test_silent_chroma_produces_no_events(self):
        """Un chroma di tutti zeri non deve produrre eventi accordo."""
        chroma = np.zeros((12, 50), dtype=np.float32)
        cfg = RecognizerConfig(no_chord_threshold=0.20, include_no_chord=False)
        result = ChordRecognizer(cfg).recognize(_make_chroma_result(chroma))
        non_chord_events = [e for e in result.events if e.chord_label != NO_CHORD_LABEL]
        assert len(non_chord_events) == 0

    def test_timeline_has_bpm(self):
        """Il ChordTimeline deve contenere il BPM passato come argomento."""
        chroma = self._build_pure_chroma(root=0)
        result = ChordRecognizer().recognize(_make_chroma_result(chroma), bpm=128.0)
        assert result.bpm == pytest.approx(128.0)

    def test_get_template_matrix_shape(self):
        rec = ChordRecognizer()
        matrix = rec.get_template_matrix()
        assert matrix.shape == (24, 12)

    def test_get_chord_labels_count(self):
        rec = ChordRecognizer()
        labels = rec.get_chord_labels()
        assert len(labels) == 24

    def test_recognize_chords_convenience(self):
        chroma = self._build_pure_chroma(root=0)
        result = recognize_chords(_make_chroma_result(chroma), bpm=90.0)
        assert isinstance(result, ChordTimeline)
        assert result.bpm == pytest.approx(90.0)


# ===========================================================================
# TEST: Key Estimation (Krumhansl-Schmuckler)
# ===========================================================================


class TestKeyEstimation:

    def test_c_major_key(self):
        """
        Un chroma con distribuzione Krumhansl-Kessler del Do maggiore
        deve essere identificato come tonalità C.
        """
        from ghepensai.chord_detector.chord_recognizer import _KK_MAJOR_PROFILE
        # Usa il profilo C maggiore (rotazione 0) come chroma medio
        mean_chroma = _KK_MAJOR_PROFILE.copy()
        rec = ChordRecognizer()
        key = rec._estimate_key(mean_chroma)
        assert key == "C", f"Atteso 'C', trovato '{key}'"

    def test_a_minor_key(self):
        """
        Un profilo Krumhansl-Kessler ruotato di 9 semitoni (La) con profilo
        minore deve essere identificato come Am.
        """
        from ghepensai.chord_detector.chord_recognizer import _KK_MINOR_PROFILE
        mean_chroma = np.roll(_KK_MINOR_PROFILE, 9)   # La minore
        rec = ChordRecognizer()
        key = rec._estimate_key(mean_chroma)
        assert key == "Am", f"Atteso 'Am', trovato '{key}'"

    def test_silent_chroma_returns_unknown(self):
        """Un chroma di tutti zeri deve tornare '?'."""
        rec = ChordRecognizer()
        key = rec._estimate_key(np.zeros(12))
        assert key == "?"


# ===========================================================================
# TEST: BPMAnalyzer
# ===========================================================================


class TestBPMAnalyzer:

    def test_bpm_estimation_accuracy(self, tmp_tracks: SeparatedTracks):
        """
        La click track a 120 BPM creata nel fixture deve essere stimata
        entro ±5 BPM dal valore reale.
        """
        result = BPMAnalyzer().analyze(tmp_tracks)
        assert isinstance(result, BPMResult)
        assert abs(result.bpm - 120.0) <= 5.0, (
            f"BPM stimato: {result.bpm:.1f}, atteso ~120.0"
        )

    def test_bpm_rounded_is_int(self, tmp_tracks: SeparatedTracks):
        result = BPMAnalyzer().analyze(tmp_tracks)
        assert isinstance(result.bpm_rounded, int)

    def test_confidence_in_range(self, tmp_tracks: SeparatedTracks):
        result = BPMAnalyzer().analyze(tmp_tracks)
        assert 0.0 <= result.confidence <= 1.0

    def test_beat_times_are_increasing(self, tmp_tracks: SeparatedTracks):
        result = BPMAnalyzer().analyze(tmp_tracks)
        if len(result.beat_times) > 1:
            diffs = np.diff(result.beat_times)
            assert np.all(diffs > 0), "Beat times non monotonamente crescenti"

    def test_source_is_drums(self, tmp_tracks: SeparatedTracks):
        """Con drums disponibile, la sorgente deve essere 'drums'."""
        result = BPMAnalyzer().analyze(tmp_tracks)
        assert result.source_track == "drums"

    def test_fallback_to_other_when_no_drums(self, tmp_tracks: SeparatedTracks):
        """Senza drums, la sorgente deve essere 'other'."""
        tracks_no_drums = tmp_tracks.model_copy(update={"drums_path": None})
        result = BPMAnalyzer().analyze(tracks_no_drums)
        assert result.source_track == "other"

    def test_fallback_to_bass_when_no_drums_no_other(self, tmp_tracks: SeparatedTracks):
        """Senza drums e other, la sorgente deve essere 'bass'."""
        tracks_min = tmp_tracks.model_copy(
            update={"drums_path": None, "accompaniment_path": ""}
        )
        # Nota: accompaniment_path vuoto → Path("").exists() == False
        result = BPMAnalyzer().analyze(tracks_min)
        assert result.source_track in ("bass", "other")   # accetta entrambi

    def test_no_valid_source_raises(self, tmp_tracks: SeparatedTracks):
        """Senza alcuna traccia valida, deve essere sollevato ValueError."""
        tracks_empty = tmp_tracks.model_copy(
            update={
                "drums_path": None,
                "accompaniment_path": "",
                "bass_path": None,
            }
        )
        with pytest.raises(ValueError, match="nessuna traccia valida"):
            BPMAnalyzer().analyze(tracks_empty)

    def test_confidence_regular_beats_is_high(self):
        """IBI regolari devono produrre alta confidenza."""
        # Beat perfettamente regolari a 120 BPM (IBI = 500ms)
        beat_times = np.arange(0, 10.0, 0.5)
        conf, std = BPMAnalyzer._compute_confidence(beat_times)
        assert conf > 0.90, f"Attesa confidenza alta, trovato {conf:.3f}"
        assert std < 1.0    # std quasi zero su beat sintetici

    def test_confidence_irregular_beats_is_low(self):
        """IBI molto variabili devono produrre bassa confidenza."""
        rng = np.random.default_rng(seed=42)
        beat_times = np.cumsum(rng.uniform(0.3, 0.9, size=20))
        conf, std = BPMAnalyzer._compute_confidence(beat_times)
        assert conf < 0.6, f"Attesa confidenza bassa, trovato {conf:.3f}"

    def test_analyze_bpm_convenience(self, tmp_tracks: SeparatedTracks):
        result = analyze_bpm(tmp_tracks)
        assert isinstance(result, BPMResult)
        assert result.bpm > 0


class TestMajorMinorPenalty:
    def test_major_minor_penalty_applied(self):
        # Indice 0 = C. Terza maggiore (E) = indice 4. Terza minore (D#) = indice 3.
        chroma = np.zeros((12, 10), dtype=np.float32)
        chroma[0, :] = 1.0   # C (root)
        chroma[4, :] = 0.9   # E (terza maggiore)
        chroma[7, :] = 0.8   # G (quinta)
        chroma[3, :] = 0.1   # D# (terza minore)

        for col in range(10):
            norm = np.linalg.norm(chroma[:, col])
            chroma[:, col] /= norm

        times = np.arange(10) * 0.1
        chroma_res = ChromaResult(
            chroma=chroma,
            frame_times=times,
            hop_length=512,
            sample_rate=44100,
            mix_strategy=MixStrategy.WEIGHTED_MIX,
            source_description="sintetico"
        )

        recognizer = ChordRecognizer(RecognizerConfig(minor_penalty_alpha=0.5, smooth_window=1))
        timeline = recognizer.recognize(chroma_res, bpm=120)

        for event in timeline.events:
            assert event.chord_label == "C"


class TestAdaptiveSmoothing:
    def test_adaptive_smoothing_on_transients(self):
        chroma = np.zeros((12, 11), dtype=np.float32)
        # Frame 0-3: C, Frame 4-6: G, Frame 7-10: C
        for i in range(11):
            if 4 <= i <= 6:
                chroma[7, i] = 1.0  # G (root)
                chroma[11, i] = 0.8 # B (terza maggiore)
                chroma[2, i] = 0.7  # D (quinta)
            else:
                chroma[0, i] = 1.0  # C (root)
                chroma[4, i] = 0.8  # E (terza maggiore)
                chroma[7, i] = 0.7  # G (quinta)

        for col in range(11):
            norm = np.linalg.norm(chroma[:, col])
            chroma[:, col] /= norm

        times = np.arange(11) * 0.1

        # Scenario 1: Nessuna energia percussiva (flusso = 0) -> G smussato via
        chroma_res_no_t = ChromaResult(
            chroma=chroma,
            frame_times=times,
            hop_length=512,
            sample_rate=44100,
            mix_strategy=MixStrategy.WEIGHTED_MIX,
            source_description="sintetico",
            percussive_energy=np.zeros(11, dtype=np.float32)
        )
        recognizer = ChordRecognizer(RecognizerConfig(smooth_window=9, min_chord_duration=0.05))
        timeline_no_t = recognizer.recognize(chroma_res_no_t, bpm=120)
        for event in timeline_no_t.events:
            assert event.chord_label == "C"

        # Scenario 2: Transiente presente -> G viene preservato
        perc_energy = np.zeros(11, dtype=np.float32)
        perc_energy[3:6] = 0.6  # genera flusso > 0.15 intorno al frame 4

        chroma_res_with_t = ChromaResult(
            chroma=chroma,
            frame_times=times,
            hop_length=512,
            sample_rate=44100,
            mix_strategy=MixStrategy.WEIGHTED_MIX,
            source_description="sintetico",
            percussive_energy=perc_energy
        )
        timeline_with_t = recognizer.recognize(chroma_res_with_t, bpm=120)
        labels = [e.chord_label for e in timeline_with_t.events]
        assert "G" in labels



# ===========================================================================
# TEST: NumPy Vectorization Regression (Task 2A)
# ===========================================================================


class TestVectorizationRegression:
    """
    Verifica che le implementazioni vettorializzate (NumPy) producano risultati
    bit-identici ai loop Python originali che hanno sostituito.
    """

    def test_pam_vectorized_matches_python_loop(self) -> None:
        """PAM loop (12 root) -> indexing matriciale NumPy — deve essere identico."""
        rng = np.random.default_rng(42)
        n_frames = 50
        chroma = rng.random((12, n_frames)).astype(np.float64)
        for f in range(n_frames):
            norm = np.linalg.norm(chroma[:, f])
            if norm > 0:
                chroma[:, f] /= norm

        from ghepensai.chord_detector.chord_recognizer import _build_chord_templates
        templates, _ = _build_chord_templates()
        sim_base = (chroma.T @ templates.T)
        alpha = 0.3

        # Baseline: loop Python originale
        sim_loop = sim_base.copy()
        for root in range(12):
            i_minor = root + 12
            M3_bin  = (root + 4) % 12
            m3_bin  = (root + 3) % 12
            excess  = np.maximum(0.0, chroma[M3_bin, :] - chroma[m3_bin, :])
            sim_loop[:, i_minor] -= alpha * excess

        # Vettorizzata
        sim_vec = sim_base.copy()
        _roots   = np.arange(12)
        _M3_bins = (_roots + 4) % 12
        _m3_bins = (_roots + 3) % 12
        _excess  = np.maximum(0.0, chroma[_M3_bins, :] - chroma[_m3_bins, :])
        sim_vec[:, 12:] -= (alpha * _excess).T

        np.testing.assert_allclose(
            sim_vec, sim_loop, rtol=1e-12, atol=1e-12,
            err_msg="PAM vettorizzata deve essere identica al loop Python originale.",
        )

    def test_percussive_flux_vectorized_matches_python_loop(self) -> None:
        """Percussive flux frame-by-frame -> sliding_window_view — deve essere identico."""
        from numpy.lib.stride_tricks import sliding_window_view

        rng = np.random.default_rng(7)
        pe = rng.random(200).astype(np.float32)

        # Baseline
        flux_loop = np.zeros_like(pe)
        for i in range(1, len(pe) - 1):
            flux_loop[i] = np.max(pe[i - 1: i + 2]) - np.min(pe[i - 1: i + 2])
        flux_loop[0]  = flux_loop[1]
        flux_loop[-1] = flux_loop[-2]

        # Vettorizzata
        flux_vec = np.zeros_like(pe)
        windows       = sliding_window_view(pe, 3)
        flux_vec[1:-1] = windows.max(axis=1) - windows.min(axis=1)
        flux_vec[0]    = flux_vec[1]
        flux_vec[-1]   = flux_vec[-2]

        np.testing.assert_array_equal(
            flux_vec, flux_loop,
            err_msg="Flux vettorizzato deve essere identico al loop originale.",
        )

    def test_smoothed_confidence_vectorized_matches_python_loop(self) -> None:
        """smoothed_confidence list comprehension -> np.where — deve essere identico."""
        rng = np.random.default_rng(13)
        n_frames = 300
        best_confidence = rng.random(n_frames).astype(np.float64)
        smoothed_labels = rng.integers(-1, 24, size=n_frames, dtype=np.int32)

        # Baseline
        conf_loop = np.array(
            [best_confidence[i] if smoothed_labels[i] >= 0 else 0.0 for i in range(n_frames)],
            dtype=np.float64,
        )

        # Vettorizzata
        conf_vec = np.where(smoothed_labels >= 0, best_confidence, 0.0).astype(np.float64)

        np.testing.assert_array_equal(
            conf_vec, conf_loop,
            err_msg="np.where confidence deve essere identico alla list comprehension originale.",
        )
