"""
GhePensAI — Fase 3B: Qwen3-ASR + Qwen3-ForcedAligner & Hybrid Transcriber (v2.0)
================================================================================
Integra la famiglia **Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B`)** e **Qwen3-ForcedAligner
(`Qwen/Qwen3-ForcedAligner-0.6B`)** su GPU (AMD ROCm / NVIDIA CUDA / Apple MPS)
o CPU, orchestrando la pipeline ibrida a 3 livelli:
  1. **Lookup Testo Ufficiale / Manuale**: LRCLIB (`syncedLyrics` o `plainLyrics`),
     file `.lrc`/`.txt` locale o testo incollato/modificato dall'utente nella GUI.
  2. **Allineamento Forzato / Ancoraggio Acustico**:
     - Se i pesi di `Qwen3-ForcedAligner-0.6B` sono presenti o richiesti (`engine="qwen3"`),
       allinea sillaba-per-sillaba il testo alla traccia vocale su GPU ROCm/CUDA.
     - In modalità `"hybrid"` (default), combina i timestamp vocali ad alta precisione
       con il testo ufficiale LRCLIB/LRC tramite `align_synced_lrc_with_asr_words` e
       `align_plain_lyrics_with_asr_words`.
  3. **Ri-allineamento Istantaneo (<1 secondo)**:
     - `realign_transcript_with_custom_lyrics()` permette alla GUI di correggere o
       incollare il testo di qualsiasi canzone e ricalcolare l'intero canzoniere in
       meno di 1 secondo senza rieseguire Demucs o Whisper!
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from typing import Optional

import torch

from ghepensai import config
from ghepensai.hardware import HardwareBackendManager
from ghepensai.models import Transcript, WordEvent
from ghepensai.transcriber.lyrics_fetcher import (
    FetchedLyrics,
    LyricsFetcher,
    align_plain_lyrics_with_asr_words,
    align_synced_lrc_with_asr_words,
    parse_lrc_content,
)
from ghepensai.transcriber.whisper_adapter import (
    WhisperTranscriber,
    transcribe_vocals,
)

logger = logging.getLogger(__name__)

# Mappa codici ISO 639-1 verso i nomi lingua attesi da Qwen3-ASR / ForcedAligner
_ISO_TO_QWEN_LANG: dict[str, str] = {
    "it": "Italian",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
}


def _ensure_qwen_asr_compat() -> None:
    """
    Garantisce che `qwen_asr` possa essere importato anche su Linux senza `nagisa`
    (usato solo per il giapponese) registrando uno stub leggero se assente.
    """
    if "nagisa" not in sys.modules:
        try:
            import nagisa  # noqa: F401
        except ImportError:
            stub = types.ModuleType("nagisa")
            stub.tagging = lambda text: types.SimpleNamespace(words=list(text))  # type: ignore[attr-defined]
            sys.modules["nagisa"] = stub


class Qwen3ASRAdapter:
    """
    Adattatore per `Qwen/Qwen3-ASR-1.7B` e `Qwen/Qwen3-ForcedAligner-0.6B`.
    Supporta GPU AMD ROCm (RX 7800 XT), NVIDIA CUDA, Apple MPS e CPU.
    """

    def __init__(
        self,
        asr_model_name: str = config.QWEN_ASR_MODEL,
        aligner_model_name: str = config.QWEN_ALIGNER_MODEL,
        device: str = config.QWEN_ASR_DEVICE,
    ) -> None:
        self.asr_model_name = asr_model_name
        self.aligner_model_name = aligner_model_name
        self.device = device
        self._asr_model = None
        self._aligner_model = None

    @staticmethod
    def is_model_cached_locally(repo_id: str) -> bool:
        """Verifica se un modello HuggingFace è già scaricato nella cache locale."""
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        folder_name = "models--" + repo_id.replace("/", "--")
        local_dir = hf_cache / folder_name
        gp_dir = config.CACHE_DIR / "qwen_asr" / folder_name
        return (local_dir.exists() and any(local_dir.iterdir())) or (
            gp_dir.exists() and any(gp_dir.iterdir())
        )

    def align_text_to_audio(
        self,
        vocals_path: str | Path,
        text: str,
        language: str = "it",
    ) -> list[WordEvent]:
        """
        Usa `Qwen/Qwen3-ForcedAligner-0.6B` per riallineare un testo noto
        sulla traccia `vocals_path`, restituendo `WordEvent` con timestamp millimetrici.
        """
        _ensure_qwen_asr_compat()
        from qwen_asr import Qwen3ForcedAligner  # type: ignore[import]

        if self._aligner_model is None:
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            logger.info(
                "Caricamento Qwen3-ForcedAligner (%s) su %s (%s)...",
                self.aligner_model_name,
                self.device,
                dtype,
            )
            self._aligner_model = Qwen3ForcedAligner.from_pretrained(
                self.aligner_model_name,
                dtype=dtype,
                device_map=self.device,
            )

        qwen_lang = _ISO_TO_QWEN_LANG.get((language or "it").lower(), "Italian")
        results = self._aligner_model.align(
            audio=str(vocals_path),
            text=text,
            language=qwen_lang,
        )
        words: list[WordEvent] = []
        if results and len(results) > 0:
            for item in results[0]:
                w_text = str(getattr(item, "text", "")).strip()
                w_start = float(getattr(item, "start_time", 0.0))
                w_end = float(getattr(item, "end_time", w_start + 0.08))
                if w_end <= w_start:
                    w_end = w_start + 0.05
                if w_text:
                    words.append(
                        WordEvent(
                            start_time=round(w_start, 4),
                            end_time=round(w_end, 4),
                            text=w_text,
                            probability=1.0,
                        )
                    )
        return words

    def transcribe(
        self,
        vocals_path: str | Path,
        language: Optional[str] = "it",
    ) -> Transcript:
        """
        Trascrive `vocals_path` con `Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B`.
        """
        _ensure_qwen_asr_compat()
        from qwen_asr import Qwen3ASRModel  # type: ignore[import]

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        if self._asr_model is None:
            logger.info(
                "Caricamento Qwen3-ASR (%s) + Aligner (%s) su %s...",
                self.asr_model_name,
                self.aligner_model_name,
                self.device,
            )
            self._asr_model = Qwen3ASRModel.from_pretrained(
                self.asr_model_name,
                forced_aligner=self.aligner_model_name,
                forced_aligner_kwargs={"dtype": dtype, "device_map": self.device},
                dtype=dtype,
                device_map=self.device,
                max_new_tokens=2048,
            )

        qwen_lang = _ISO_TO_QWEN_LANG.get((language or "").lower()) if language else None
        results = self._asr_model.transcribe(
            audio=str(vocals_path),
            language=qwen_lang,
            return_time_stamps=True,
        )
        words: list[WordEvent] = []
        raw_text = ""
        detected_lang = language or "it"

        if results and len(results) > 0:
            res = results[0]
            raw_text = str(getattr(res, "text", "")).strip()
            ts_list = getattr(res, "time_stamps", None) or []
            for item in ts_list:
                w_text = str(getattr(item, "text", "")).strip()
                w_start = float(getattr(item, "start_time", 0.0))
                w_end = float(getattr(item, "end_time", w_start + 0.08))
                if w_end <= w_start:
                    w_end = w_start + 0.05
                if w_text:
                    words.append(
                        WordEvent(
                            start_time=round(w_start, 4),
                            end_time=round(w_end, 4),
                            text=w_text,
                            probability=0.98,
                        )
                    )

        return Transcript(
            language=detected_lang,
            language_probability=1.0,
            words=words,
            raw_text=raw_text,
            lyrics_source="qwen3_asr",
        )

    def clear_model(self) -> None:
        if self._asr_model is not None:
            del self._asr_model
            self._asr_model = None
        if self._aligner_model is not None:
            del self._aligner_model
            self._aligner_model = None
        HardwareBackendManager.clear_memory()


def realign_transcript_with_custom_lyrics(
    custom_lyrics: str | Transcript,
    base_transcript: Transcript | str,
    duration_seconds: Optional[float] = None,
) -> Transcript:
    """
    Ri-allinea istantaneamente (<0.1s) un testo fornito/modificato dall'utente
    (in formato `.lrc` con timestamp `[mm:ss.xx]` oppure testo semplice riga per riga)
    usando i `WordEvent` acustici già estratti in `base_transcript`.

    Usato dal pulsante GUI **"Modifica / Incolla Testo e Ri-Allinea (1s)"** e dalla pipeline ibrida.
    """
    if isinstance(custom_lyrics, Transcript) and isinstance(base_transcript, str):
        custom_lyrics, base_transcript = base_transcript, custom_lyrics
    assert isinstance(custom_lyrics, str) and isinstance(base_transcript, Transcript)
    cleaned = custom_lyrics.strip()
    if not cleaned:
        return base_transcript

    # Controlla se il testo incollato contiene timestamp LRC [mm:ss.xx]
    lrc_lines = parse_lrc_content(cleaned, total_duration=duration_seconds)
    if lrc_lines:
        aligned_words = align_synced_lrc_with_asr_words(
            lrc_lines, base_transcript.words, total_duration=duration_seconds
        )
        plain_text = "\n".join(l.text for l in lrc_lines)
        source = "manual_lrc"
    else:
        aligned_words = align_plain_lyrics_with_asr_words(
            cleaned, base_transcript.words, total_duration=duration_seconds
        )
        plain_text = cleaned
        source = "manual"

    return Transcript(
        language=base_transcript.language,
        language_probability=1.0,
        words=aligned_words,
        raw_text=plain_text,
        lyrics_source=source,
    )


def transcribe_hybrid(
    vocals_path: str | Path,
    source_audio_path: Optional[str | Path] = None,
    duration_seconds: Optional[float] = None,
    language: Optional[str] = "it",
    initial_prompt: Optional[str] = None,
    vad_filter: bool = True,
    custom_lyrics: Optional[str] = None,
    enable_lrclib: bool = config.LYRICS_LOOKUP_ENABLED,
    engine: str = config.TRANSCRIBER_ENGINE,
    *,
    audio_source_path: Optional[str | Path] = None,
    use_lrclib: Optional[bool] = None,
) -> Transcript:
    """
    Pipeline Ibrida di Trascrizione e Allineamento v2.0:
      1. Cerca testo ufficiale (manuale, `.lrc`/`.txt` locale, o **LRCLIB** online).
      2. Esegue il rilevamento dei timestamp vocali acustici (tramite `Qwen3-ASR` /
         `Qwen3-ForcedAligner` o `faster-whisper` anti-allucinazione).
      3. Se il testo ufficiale è disponibile, fonde il testo ufficiale (100% esatto,
         zero errori, zero allucinazioni sugli strumentali) con i timestamp acustici!
    """
    if source_audio_path is None and audio_source_path is not None:
        source_audio_path = audio_source_path
    if use_lrclib is not None:
        enable_lrclib = use_lrclib

    fetched: Optional[FetchedLyrics] = None

    if custom_lyrics and custom_lyrics.strip():
        lrc_lines = parse_lrc_content(custom_lyrics, total_duration=duration_seconds)
        fetched = FetchedLyrics(
            source="manual",
            plain_lyrics=custom_lyrics.strip(),
            synced_lines=lrc_lines,
            duration_seconds=duration_seconds,
        )
    elif source_audio_path is not None:
        fetcher = LyricsFetcher()
        fetched = fetcher.fetch_for_audio(
            source_audio_path,
            duration_seconds=duration_seconds,
            enable_online=enable_lrclib,
        )

    # Scegliamo il motore acustico per i timestamp a livello di parola
    asr_transcript: Optional[Transcript] = None
    use_qwen = engine == "qwen3" or (
        engine == "hybrid" and Qwen3ASRAdapter.is_model_cached_locally(config.QWEN_ASR_MODEL)
    )

    if use_qwen:
        qwen_adapter = Qwen3ASRAdapter()
        try:
            if fetched and not fetched.is_empty and Qwen3ASRAdapter.is_model_cached_locally(config.QWEN_ALIGNER_MODEL):
                aligned_words = qwen_adapter.align_text_to_audio(
                    vocals_path=vocals_path,
                    text=fetched.plain_lyrics,
                    language=language or "it",
                )
                if aligned_words:
                    return Transcript(
                        language=language or "it",
                        language_probability=1.0,
                        words=aligned_words,
                        raw_text=fetched.plain_lyrics,
                        lyrics_source=fetched.source,
                    )
            asr_transcript = qwen_adapter.transcribe(vocals_path, language=language)
        except Exception as exc:
            logger.warning("Qwen3-ASR non disponibile o fallito (%s), fallback a faster-whisper.", exc)
        finally:
            qwen_adapter.clear_model()

    if asr_transcript is None:
        # Usa faster-whisper con protezione anti-allucinazione v2.0
        asr_transcript = transcribe_vocals(
            vocals_path=vocals_path,
            initial_prompt=initial_prompt,
            language=language or "it",
            vad_filter=vad_filter,
        )

    # Se abbiamo trovato il testo ufficiale (LRCLIB / LRC locale / manuale),
    # allineiamo le parole ufficiali ai timestamp acustici rilevati!
    if fetched is not None and not fetched.is_empty:
        if fetched.is_synced:
            aligned_words = align_synced_lrc_with_asr_words(
                fetched.synced_lines,
                asr_transcript.words,
                total_duration=duration_seconds,
            )
            raw_text = "\n".join(l.text for l in fetched.synced_lines)
        else:
            aligned_words = align_plain_lyrics_with_asr_words(
                fetched.plain_lyrics,
                asr_transcript.words,
                total_duration=duration_seconds,
            )
            raw_text = fetched.plain_lyrics

        logger.info(
            "✓ Allineamento ibrido completato (%s): %d parole ufficiali ancorate.",
            fetched.source,
            len(aligned_words),
        )
        return Transcript(
            language=asr_transcript.language,
            language_probability=1.0,
            words=aligned_words,
            raw_text=raw_text,
            lyrics_source=fetched.source,
        )

    return asr_transcript
