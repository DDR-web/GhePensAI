"""
Test — ghepensai.transcriber.whisper_adapter
=============================================
Strategia di test:
  - faster-whisper (WhisperModel) viene completamente mockato: nessun modello
    reale viene scaricato o eseguito. I mock simulano fedelmente la struttura
    del generator di segmenti e degli oggetti word/info restituiti dall'API.
  - Ogni test è focalizzato su un singolo comportamento del modulo:
      · Configurazione hardware (threads, device, compute_type)
      · Lazy loading del modello
      · Raccolta corretta dei WordEvent da segmenti mock
      · Filtro probabilità minima parole
      · Pulizia del testo (_clean_word_text)
      · Correzione automatica timestamp inconsistenti (end <= start)
      · Testo grezzo (raw_text) correttamente assemblato
      · Prompt iniziale milanese presente e configurabile
      · VAD parameters passati correttamente a model.transcribe()
      · File non trovato → FileNotFoundError
      · clear_model() → deallocazione e flag is_model_loaded
      · transcribe_vocals() convenience function

Mock structure che simula faster-whisper:
    Segment:
        .start: float
        .end: float
        .text: str
        .words: list[Word]
    Word:
        .start: float
        .end: float
        .word: str         (nota: non .text, ma .word in faster-whisper)
        .probability: float
    TranscriptionInfo:
        .language: str
        .language_probability: float
        .duration: float
"""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from ghepensai.models import Transcript, WordEvent
from ghepensai.transcriber.whisper_adapter import (
    MILANESE_INITIAL_PROMPT,
    TranscriptConfig,
    WhisperTranscriber,
    transcribe_vocals,
)


# ===========================================================================
# Helpers / Fixtures
# ===========================================================================


def _make_wav(path: Path, duration_s: float = 3.0, sr: int = 16000) -> Path:
    """WAV mono sintetico (silenzio) per i test che richiedono un file reale."""
    n = int(sr * duration_s)
    silence = np.zeros(n, dtype=np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(silence.tobytes())
    return path


def _make_word(text: str, start: float, end: float, prob: float = 0.95) -> SimpleNamespace:
    """Crea un oggetto Word che simula faster-whisper."""
    return SimpleNamespace(word=text, start=start, end=end, probability=prob)


def _make_segment(
    text: str,
    start: float,
    end: float,
    words: list,
) -> SimpleNamespace:
    """Crea un oggetto Segment che simula faster-whisper."""
    return SimpleNamespace(text=text, start=start, end=end, words=words)


def _make_info(
    language: str = "it",
    language_probability: float = 0.98,
    duration: float = 5.0,
) -> SimpleNamespace:
    """Crea un TranscriptionInfo che simula faster-whisper."""
    return SimpleNamespace(
        language=language,
        language_probability=language_probability,
        duration=duration,
    )


def _mock_model(segments: list, info: SimpleNamespace) -> MagicMock:
    """Crea un mock WhisperModel il cui .transcribe() restituisce (generator, info)."""
    model = MagicMock()
    # transcribe() deve restituire (generator, info)
    model.transcribe.return_value = (iter(segments), info)
    return model


@pytest.fixture
def vocals_wav(tmp_path: Path) -> Path:
    """File vocals WAV sintetico di 3 secondi."""
    return _make_wav(tmp_path / "vocals.wav", duration_s=3.0)


@pytest.fixture
def simple_segments() -> tuple[list, SimpleNamespace]:
    """
    Fixture con 2 segmenti e 4 parole che simulano un testo cantato:
      "Oggi piove" | "e il sole non c'è"
    """
    segs = [
        _make_segment(
            text=" Oggi piove",
            start=1.0,
            end=2.5,
            words=[
                _make_word(" Oggi", 1.0, 1.4, prob=0.97),
                _make_word(" piove", 1.5, 2.5, prob=0.93),
            ],
        ),
        _make_segment(
            text=" e il sole non c'è",
            start=3.0,
            end=5.0,
            words=[
                _make_word(" e",    3.0, 3.2, prob=0.88),
                _make_word(" il",   3.2, 3.4, prob=0.91),
                _make_word(" sole", 3.4, 4.0, prob=0.95),
                _make_word(" non",  4.0, 4.3, prob=0.90),
                _make_word(" c'è",  4.3, 5.0, prob=0.85),
            ],
        ),
    ]
    info = _make_info(language="it", language_probability=0.98, duration=5.0)
    return segs, info


# ===========================================================================
# TEST: TranscriptConfig
# ===========================================================================


class TestTranscriptConfig:

    def test_default_device_matches_config(self):
        from ghepensai import config
        cfg = TranscriptConfig()
        assert cfg.device == config.WHISPER_DEVICE

    def test_default_compute_type_matches_config(self):
        from ghepensai import config
        cfg = TranscriptConfig()
        assert cfg.compute_type == config.WHISPER_COMPUTE_TYPE

    def test_default_cpu_threads_matches_config(self):
        from ghepensai import config
        cfg = TranscriptConfig()
        assert cfg.cpu_threads == config.WHISPER_CPU_THREADS

    def test_default_model_is_large_v3_turbo(self):
        cfg = TranscriptConfig()
        assert cfg.model_name == "large-v3-turbo"

    def test_default_language_is_auto_detection(self):
        """In v3.0 la lingua di default è None (auto-detection reale multilingua)."""
        cfg = TranscriptConfig()
        assert cfg.language is None

    def test_default_vad_is_enabled(self):
        cfg = TranscriptConfig()
        assert cfg.vad_filter is True

    def test_default_word_timestamps_via_beam_size_positive(self):
        """beam_size > 0 implica che word_timestamps funzioneranno."""
        cfg = TranscriptConfig()
        assert cfg.beam_size > 0

    def test_initial_prompt_contains_milanese_words_only_for_italian(self):
        """Il prompt milanese viene applicato SOLO quando language='it', mai in auto-detect."""
        cfg_auto = TranscriptConfig()
        assert cfg_auto.initial_prompt is None

        cfg_it = TranscriptConfig(language="it")
        milanese_terms = ["minga", "l'è", "gh'è", "vardà"]
        for term in milanese_terms:
            assert term in cfg_it.initial_prompt, (
                f"Termine milanese '{term}' non trovato nel prompt italiano"
            )

    def test_custom_initial_prompt_overrides_default(self):
        custom = "Testo personalizzato per test."
        cfg = TranscriptConfig(initial_prompt=custom)
        assert cfg.initial_prompt == custom

    def test_temperature_is_zero_for_determinism(self):
        cfg = TranscriptConfig()
        assert cfg.temperature == 0.0

    def test_condition_on_previous_text_disabled_by_default(self):
        """condition_on_previous_text=False evita loop di allucinazione sugli assoli."""
        cfg = TranscriptConfig()
        assert cfg.condition_on_previous_text is False


# ===========================================================================
# TEST: WhisperTranscriber — Lazy Loading
# ===========================================================================


class TestLazyLoading:

    def test_model_not_loaded_at_construction(self):
        """Il modello NON deve essere caricato al __init__."""
        with patch("ghepensai.transcriber.whisper_adapter.WhisperTranscriber._load_model") as mock_load:
            transcriber = WhisperTranscriber()
            mock_load.assert_not_called()
        assert transcriber.is_model_loaded is False

    def test_model_loaded_on_first_transcribe(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """Il modello viene caricato solo alla prima chiamata a transcribe()."""
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            transcriber = WhisperTranscriber()
            assert transcriber.is_model_loaded is False
            transcriber.transcribe(vocals_wav)
            assert transcriber.is_model_loaded is True

    def test_model_reused_on_second_call(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """La seconda chiamata a transcribe() NON deve ricaricare il modello."""
        segs, info = simple_segments

        with patch.object(WhisperTranscriber, "_load_model") as mock_load:
            fake_model = _mock_model(segs, info)
            mock_load.return_value = fake_model

            transcriber = WhisperTranscriber()

            # Prima chiamata — segmenti consumati, rinizializza il mock
            transcriber.transcribe(vocals_wav)
            fake_model.transcribe.return_value = (iter(segs), info)
            transcriber.transcribe(vocals_wav)

            # _load_model deve essere stato chiamato UNA SOLA VOLTA
            assert mock_load.call_count == 1

    def test_clear_model_sets_flag_false(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """clear_model() deve resettare is_model_loaded a False."""
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            transcriber = WhisperTranscriber()
            transcriber.transcribe(vocals_wav)
            assert transcriber.is_model_loaded is True

            transcriber.clear_model()
            assert transcriber.is_model_loaded is False


# ===========================================================================
# TEST: WhisperTranscriber — Parametri di chiamata al modello
# ===========================================================================


class TestModelCallParameters:

    def _transcribe_with_mock(
        self, vocals_wav: Path, segments: list, info: SimpleNamespace,
        cfg: TranscriptConfig | None = None,
    ) -> MagicMock:
        """Helper: esegue transcribe() e restituisce il mock model per ispezione."""
        fake_model = _mock_model(segments, info)
        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            t = WhisperTranscriber(cfg)
            t.transcribe(vocals_wav)
        return fake_model

    def test_word_timestamps_always_true(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """word_timestamps=True deve sempre essere passato al modello."""
        segs, info = simple_segments
        model = self._transcribe_with_mock(vocals_wav, segs, info)
        call_kwargs = model.transcribe.call_args.kwargs
        assert call_kwargs.get("word_timestamps") is True

    def test_language_passed_correctly(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        cfg = TranscriptConfig(language="en")
        model = self._transcribe_with_mock(vocals_wav, segs, info, cfg)
        assert model.transcribe.call_args.kwargs["language"] == "en"

    def test_initial_prompt_passed_correctly(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        custom_prompt = "Test prompt personalizzato."
        cfg = TranscriptConfig(initial_prompt=custom_prompt)
        model = self._transcribe_with_mock(vocals_wav, segs, info, cfg)
        assert model.transcribe.call_args.kwargs["initial_prompt"] == custom_prompt

    def test_vad_filter_passed_correctly(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        cfg = TranscriptConfig(vad_filter=True)
        model = self._transcribe_with_mock(vocals_wav, segs, info, cfg)
        assert model.transcribe.call_args.kwargs["vad_filter"] is True

    def test_vad_parameters_structure(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """vad_parameters deve contenere min_silence_duration_ms e speech_pad_ms."""
        segs, info = simple_segments
        cfg = TranscriptConfig(vad_min_silence_ms=800, vad_speech_pad_ms=300)
        model = self._transcribe_with_mock(vocals_wav, segs, info, cfg)
        vad_params = model.transcribe.call_args.kwargs["vad_parameters"]
        assert vad_params["min_silence_duration_ms"] == 800
        assert vad_params["speech_pad_ms"] == 300

    def test_beam_size_passed(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        cfg = TranscriptConfig(beam_size=10)
        model = self._transcribe_with_mock(vocals_wav, segs, info, cfg)
        assert model.transcribe.call_args.kwargs["beam_size"] == 10

    def test_temperature_passed(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        model = self._transcribe_with_mock(vocals_wav, segs, info)
        assert model.transcribe.call_args.kwargs["temperature"] == 0.0


# ===========================================================================
# TEST: WhisperTranscriber — Output Transcript
# ===========================================================================


class TestTranscriptOutput:

    def _get_transcript(
        self,
        vocals_wav: Path,
        segments: list,
        info: SimpleNamespace,
        cfg: TranscriptConfig | None = None,
    ) -> Transcript:
        fake_model = _mock_model(segments, info)
        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            return WhisperTranscriber(cfg).transcribe(vocals_wav)

    def test_returns_transcript_instance(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        assert isinstance(result, Transcript)

    def test_language_from_info(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        assert result.language == "it"

    def test_language_probability_from_info(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        assert result.language_probability == pytest.approx(0.98, abs=1e-3)

    def test_word_count_matches_segments(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """Devono esserci esattamente 7 parole (2+5) dal fixture simple_segments."""
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        assert len(result.words) == 7

    def test_words_are_word_event_instances(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        for w in result.words:
            assert isinstance(w, WordEvent)

    def test_word_timestamps_are_correct(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """start_time e end_time di ogni parola devono corrispondere al mock."""
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        first_word = result.words[0]
        assert first_word.start_time == pytest.approx(1.0, abs=0.01)
        assert first_word.end_time   == pytest.approx(1.4, abs=0.01)

    def test_word_text_is_stripped(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """I testi delle parole devono essere senza spazi iniziali."""
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        for w in result.words:
            assert not w.text.startswith(" "), (
                f"Spazio iniziale non rimosso in '{w.text}'"
            )

    def test_apostrophe_preserved(
        self, vocals_wav: Path
    ):
        """Le parole con apostrofo (dialettale e italiano) devono essere preservate."""
        segs = [
            _make_segment(
                text=" c'è l'è",
                start=0.0,
                end=2.0,
                words=[
                    _make_word(" c'è", 0.0, 0.8, prob=0.90),
                    _make_word(" l'è", 0.9, 2.0, prob=0.88),
                ],
            )
        ]
        info = _make_info(duration=2.0)
        result = self._get_transcript(vocals_wav, segs, info)
        texts = [w.text for w in result.words]
        assert "c'è" in texts, f"'c'è' non trovato in {texts}"
        assert "l'è" in texts, f"'l'è' non trovato in {texts}"

    def test_raw_text_contains_all_segments(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """raw_text deve contenere il testo di entrambi i segmenti."""
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        assert "Oggi piove" in result.raw_text
        assert "e il sole non c'è" in result.raw_text

    def test_words_are_sorted_by_start_time(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        """Le parole devono essere in ordine cronologico (stessa sequenza dei segmenti)."""
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        times = [w.start_time for w in result.words]
        assert times == sorted(times)

    def test_end_time_always_greater_than_start_time(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        for w in result.words:
            assert w.end_time > w.start_time, (
                f"Timestamp non valido: {w.start_time} → {w.end_time} per '{w.text}'"
            )

    def test_probability_in_unit_range(
        self, vocals_wav: Path, simple_segments: tuple
    ):
        segs, info = simple_segments
        result = self._get_transcript(vocals_wav, segs, info)
        for w in result.words:
            assert 0.0 <= w.probability <= 1.0


# ===========================================================================
# TEST: Filtri di qualità
# ===========================================================================


class TestQualityFilters:

    def test_low_probability_words_are_filtered(
        self, vocals_wav: Path
    ):
        """Parole con probabilità < min_word_probability devono essere scartate."""
        segs = [
            _make_segment(
                text=" test basso",
                start=0.0,
                end=2.0,
                words=[
                    _make_word(" test",  0.0, 0.9, prob=0.95),    # OK
                    _make_word(" basso", 1.0, 2.0, prob=0.05),    # sotto soglia → scartato
                ],
            )
        ]
        info = _make_info(duration=2.0)
        cfg = TranscriptConfig(min_word_probability=0.10)
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = WhisperTranscriber(cfg).transcribe(vocals_wav)

        assert len(result.words) == 1
        assert result.words[0].text == "test"

    def test_all_words_kept_with_zero_threshold(
        self, vocals_wav: Path
    ):
        """Con min_word_probability=0.0 tutte le parole devono essere incluse."""
        segs = [
            _make_segment(
                text=" a b c",
                start=0.0,
                end=3.0,
                words=[
                    _make_word(" a", 0.0, 1.0, prob=0.01),
                    _make_word(" b", 1.0, 2.0, prob=0.01),
                    _make_word(" c", 2.0, 3.0, prob=0.01),
                ],
            )
        ]
        info = _make_info(duration=3.0)
        cfg = TranscriptConfig(min_word_probability=0.0)
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = WhisperTranscriber(cfg).transcribe(vocals_wav)

        assert len(result.words) == 3

    def test_inconsistent_timestamps_are_corrected(
        self, vocals_wav: Path
    ):
        """Se end <= start, il modulo deve applicare una durata minima di 50ms."""
        segs = [
            _make_segment(
                text=" glitch",
                start=1.0,
                end=1.5,
                words=[
                    # end == start → timestamp inconsistente
                    _make_word(" glitch", 1.2, 1.2, prob=0.80),
                ],
            )
        ]
        info = _make_info(duration=2.0)
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = WhisperTranscriber().transcribe(vocals_wav)

        assert len(result.words) == 1
        w = result.words[0]
        assert w.end_time > w.start_time, "Timestamp corretto deve essere end > start"
        assert (w.end_time - w.start_time) >= 0.04   # almeno 40ms (±rounding)

    def test_empty_segment_text_skipped(self, vocals_wav: Path):
        """Segmenti con testo vuoto non devono contribuire al raw_text."""
        segs = [
            _make_segment(text="", start=0.0, end=1.0, words=[]),
            _make_segment(
                text=" ciao",
                start=1.0, end=2.0,
                words=[_make_word(" ciao", 1.0, 2.0, prob=0.95)],
            ),
        ]
        info = _make_info(duration=2.0)
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = WhisperTranscriber().transcribe(vocals_wav)

        assert "ciao" in result.raw_text
        assert result.raw_text.strip() == "ciao"


# ===========================================================================
# TEST: _clean_word_text (statico)
# ===========================================================================


class TestCleanWordText:

    def test_strips_leading_space(self):
        assert WhisperTranscriber._clean_word_text(" oggi") == "oggi"

    def test_strips_trailing_space(self):
        assert WhisperTranscriber._clean_word_text("oggi ") == "oggi"

    def test_strips_both_spaces(self):
        assert WhisperTranscriber._clean_word_text("  oggi  ") == "oggi"

    def test_preserves_apostrophe(self):
        assert WhisperTranscriber._clean_word_text(" l'è") == "l'è"

    def test_preserves_accented_chars(self):
        assert WhisperTranscriber._clean_word_text(" città") == "città"

    def test_preserves_milanese_u_umlaut(self):
        """ü è presente in alcune parole milanesi."""
        assert WhisperTranscriber._clean_word_text(" sü") == "sü"

    def test_pure_punctuation_returns_empty(self):
        """Una stringa di sola punteggiatura deve essere scartata."""
        assert WhisperTranscriber._clean_word_text(",") == ""
        assert WhisperTranscriber._clean_word_text("...") == ""
        assert WhisperTranscriber._clean_word_text(".") == ""

    def test_empty_string_returns_empty(self):
        assert WhisperTranscriber._clean_word_text("") == ""

    def test_multiple_dashes_normalized(self):
        result = WhisperTranscriber._clean_word_text("parola--composta")
        assert "--" not in result
        assert "parola-composta" == result

    def test_digit_words_preserved(self):
        """Numeri cantati (es. "uno", "2") devono essere preservati."""
        assert WhisperTranscriber._clean_word_text(" 2") == "2"
        assert WhisperTranscriber._clean_word_text(" uno") == "uno"


# ===========================================================================
# TEST: Errori e casi limite
# ===========================================================================


class TestErrorHandling:

    def test_file_not_found_raises(self, tmp_path: Path):
        transcriber = WhisperTranscriber()
        with pytest.raises(FileNotFoundError, match="vocals non trovato"):
            transcriber.transcribe(tmp_path / "inesistente.wav")

    def test_faster_whisper_not_installed_raises_runtime(
        self, vocals_wav: Path
    ):
        """Se faster-whisper non è installato, deve essere sollevata RuntimeError."""
        with patch.dict("sys.modules", {"faster_whisper": None}):
            transcriber = WhisperTranscriber()
            with pytest.raises((RuntimeError, ImportError)):
                transcriber.transcribe(vocals_wav)

    def test_empty_vocals_returns_empty_transcript(
        self, vocals_wav: Path
    ):
        """Audio completamente silenzioso (zero segmenti VAD) → Transcript vuoto."""
        info = _make_info(duration=3.0)
        fake_model = _mock_model([], info)   # nessun segmento

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = WhisperTranscriber().transcribe(vocals_wav)

        assert result.words == []
        assert result.raw_text == ""
        assert result.language == "it"


# ===========================================================================
# TEST: transcribe_vocals convenience function
# ===========================================================================


class TestTranscribeVocalsConvenience:

    def test_returns_transcript(self, vocals_wav: Path, simple_segments: tuple):
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            result = transcribe_vocals(vocals_wav)

        assert isinstance(result, Transcript)
        assert len(result.words) == 7

    def test_custom_prompt_is_used(self, vocals_wav: Path, simple_segments: tuple):
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)
        custom_prompt = "Prompt personalizzato per test."

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            transcribe_vocals(vocals_wav, initial_prompt=custom_prompt)

        call_kwargs = fake_model.transcribe.call_args.kwargs
        assert call_kwargs["initial_prompt"] == custom_prompt

    def test_model_cleared_after_call(self, vocals_wav: Path, simple_segments: tuple):
        """La convenience function deve chiamare clear_model() al termine."""
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)

        captured_transcriber: list[WhisperTranscriber] = []
        original_init = WhisperTranscriber.__init__

        def capturing_init(self_t, *args, **kwargs):
            original_init(self_t, *args, **kwargs)
            captured_transcriber.append(self_t)

        with patch.object(WhisperTranscriber, "__init__", capturing_init):
            with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
                transcribe_vocals(vocals_wav)

        if captured_transcriber:
            assert captured_transcriber[0].is_model_loaded is False

    def test_vad_false_passed_to_config(self, vocals_wav: Path, simple_segments: tuple):
        segs, info = simple_segments
        fake_model = _mock_model(segs, info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            transcribe_vocals(vocals_wav, vad_filter=False)

        call_kwargs = fake_model.transcribe.call_args.kwargs
        assert call_kwargs["vad_filter"] is False


# ===========================================================================
# TEST: MILANESE_INITIAL_PROMPT — costante pubblica
# ===========================================================================


class TestMilanesePrompt:

    def test_prompt_is_nonempty_string(self):
        assert isinstance(MILANESE_INITIAL_PROMPT, str)
        assert len(MILANESE_INITIAL_PROMPT) > 50

    def test_prompt_mentions_dialect(self):
        assert "dialett" in MILANESE_INITIAL_PROMPT.lower() or "milan" in MILANESE_INITIAL_PROMPT.lower()

    def test_prompt_instructs_no_translation(self):
        """Il prompt deve contenere istruzioni a non tradurre."""
        assert "non" in MILANESE_INITIAL_PROMPT.lower() or "Non" in MILANESE_INITIAL_PROMPT

    def test_prompt_contains_examples(self):
        """Il prompt deve contenere almeno 3 esempi di parole dialettali."""
        examples = ["minga", "l'è", "gh'è", "andà", "vardà", "savé"]
        found = [ex for ex in examples if ex in MILANESE_INITIAL_PROMPT]
        assert len(found) >= 3, (
            f"Trovati solo {len(found)} esempi dialettali nel prompt: {found}"
        )


# ===========================================================================
# TEST: WhisperTranscriber — VAD Fallback Automatico
# ===========================================================================


class TestVADAutomaticFallback:

    def test_automatic_fallback_on_low_word_count(self, vocals_wav: Path):
        """
        Se il VAD è attivo, la durata della traccia è > 120s e le parole
        rilevate sono < 60, deve essere rieseguita la trascrizione con vad_filter=False.
        """
        from types import SimpleNamespace

        # Definiamo 10 parole fittizie (molto meno di 60)
        fake_words = [
            SimpleNamespace(word="test", start=1.0, end=2.0, probability=0.9)
        ] * 10
        fake_segment = SimpleNamespace(text="test", start=0.0, end=10.0, words=fake_words)
        
        # Info con durata 150 secondi (maggiore di 120s)
        fake_info = SimpleNamespace(
            language="it",
            language_probability=0.99,
            duration=150.0,
        )

        fake_model = MagicMock()
        fake_model.transcribe.return_value = (iter([fake_segment]), fake_info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            cfg = TranscriptConfig(vad_filter=True, language="it")
            transcriber = WhisperTranscriber(cfg)
            
            # Eseguiamo la trascrizione
            transcriber.transcribe(vocals_wav)
            
            # Verifichiamo che transcribe sia stato chiamato 2 volte
            assert fake_model.transcribe.call_count == 2
            
            # La prima chiamata deve avere vad_filter=True
            first_call_kwargs = fake_model.transcribe.call_args_list[0].kwargs
            assert first_call_kwargs["vad_filter"] is True
            
            # La seconda chiamata (fallback) deve avere vad_filter=False
            second_call_kwargs = fake_model.transcribe.call_args_list[1].kwargs
            assert second_call_kwargs["vad_filter"] is False

    def test_no_fallback_if_duration_short(self, vocals_wav: Path):
        """Se la durata è corta (< 120s), non esegue il fallback anche con poche parole."""
        from types import SimpleNamespace
        fake_words = [SimpleNamespace(word="test", start=1.0, end=2.0, probability=0.9)] * 10
        fake_segment = SimpleNamespace(text="test", start=0.0, end=10.0, words=fake_words)
        fake_info = SimpleNamespace(language="it", language_probability=0.99, duration=100.0)

        fake_model = MagicMock()
        fake_model.transcribe.return_value = (iter([fake_segment]), fake_info)

        with patch.object(WhisperTranscriber, "_load_model", return_value=fake_model):
            cfg = TranscriptConfig(vad_filter=True, language="it")
            transcriber = WhisperTranscriber(cfg)
            transcriber.transcribe(vocals_wav)
            
            # Solo 1 chiamata, nessun fallback
            assert fake_model.transcribe.call_count == 1
