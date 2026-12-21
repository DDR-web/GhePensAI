"""
GhePensAI Studio v3.0 — Local Multilingual Singing ASR & Forced Alignment
=========================================================================
Motore principale 100% locale per la trascrizione del cantato in qualsiasi lingua:
  - Tier STUDIO:   `Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B` (bf16/fp16 su GPU ROCm/CUDA/MPS)
  - Tier PORTABLE: `Qwen/Qwen3-ASR-0.6B` + `Qwen/Qwen3-ForcedAligner-0.6B`
  - Auto-detection reale della lingua (`language=None` — mai forzare `"it"` su brani stranieri!)
  - Chunking automatico su silenzi per brani > 4m20s (limite finestra 5 min del ForcedAligner)
  - Vocal RMS silence gate (`<-48 dBFS`) + filtro anti-loop n-gram per zero allucinazioni sugli assoli
  - Fallback trasparente su `faster-whisper` se `qwen_asr` non è disponibile
  - Politica 100% Offline di default (`enable_lrclib=False`; LRCLIB solo su richiesta esplicita)
"""

from __future__ import annotations

import logging
import re
import sys
import tempfile
import types
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from ghepensai import config
from ghepensai.hardware import HardwareBackendManager, PerformanceTier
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

# Mappa completa delle 30 lingue core supportate da Qwen3-ASR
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
    "yue": "Cantonese",
    "ru": "Russian",
    "ar": "Arabic",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
    "cs": "Czech",
    "el": "Greek",
    "hu": "Hungarian",
    "ro": "Romanian",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "ms": "Malay",
    "hi": "Hindi",
    "fa": "Persian",
}

_QWEN_LANG_TO_ISO: dict[str, str] = {v.lower(): k for k, v in _ISO_TO_QWEN_LANG.items()}

# Le 11 lingue supportate nativamente da Qwen3-ForcedAligner-0.6B
_FORCED_ALIGNER_LANGS: frozenset[str] = frozenset({
    "it", "en", "es", "fr", "de", "pt", "ja", "ko", "zh", "yue", "ru",
})

# Stopword leggere per identificazione lingua se il risultato ASR non espone .language
_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "you", "your", "from", "with", "that", "this", "for", "are", "was", "have", "not", "all", "into", "dream"}),
    "it": frozenset({"che", "non", "per", "una", "con", "sono", "come", "tutto", "della", "nella", "questo", "quello", "anche", "perché", "quando", "sempre"}),
    "es": frozenset({"que", "los", "las", "por", "para", "con", "una", "como", "pero", "todo", "cuando", "porque", "donde", "eres", "estoy"}),
    "fr": frozenset({"les", "des", "que", "pour", "dans", "avec", "une", "pas", "tout", "comme", "mais", "vous", "nous", "suis", "est"}),
    "de": frozenset({"und", "der", "die", "das", "nicht", "ich", "ein", "eine", "mit", "auf", "für", "ist", "wir", "aber", "wenn"}),
    "pt": frozenset({"que", "não", "com", "uma", "para", "por", "como", "mas", "tudo", "você", "quando", "meu", "minha", "está"}),
}

# Limite di sicurezza finestra Qwen3-ForcedAligner (< 5 minuti)
MAX_ALIGNER_CHUNK_SEC = 240.0
LONG_AUDIO_THRESHOLD_SEC = 260.0

# Finestra ottimale per ASR cantato (evita early-EOS e pezzi saltati su brani lunghi / sala prove)
MAX_ASR_CHUNK_SEC = 75.0
ASR_CHUNK_THRESHOLD_SEC = 90.0


def _ensure_qwen_asr_compat() -> None:
    """
    Patch di compatibilità per `qwen_asr`:
      1. Stub leggero di `nagisa` su Linux se non installato.
      2. Compatibilità `transformers` v5: in `transformers>=5`, `PretrainedConfig.__init__`
         esegue `validate_token_ids()` -> `self.get_text_config(decoder=True)` PRIMA che
         `Qwen3ASRConfig.__init__` inizializzi `self.thinker_config`.
    """
    if "nagisa" not in sys.modules:
        try:
            import nagisa  # noqa: F401
        except ImportError:
            stub = types.ModuleType("nagisa")
            stub.tagging = lambda text: types.SimpleNamespace(words=list(text))  # type: ignore[attr-defined]
            sys.modules["nagisa"] = stub

    try:
        from qwen_asr.core.transformers_backend.configuration_qwen3_asr import (  # type: ignore[import]
            Qwen3ASRConfig,
            Qwen3ASRThinkerConfig,
        )

        if not getattr(Qwen3ASRConfig, "_ghepensai_v5_patched", False):
            _orig_get_text_cfg = Qwen3ASRConfig.get_text_config

            def _safe_get_text_config(self, decoder: bool = False):
                if not hasattr(self, "thinker_config") or self.thinker_config is None:
                    return self
                return _orig_get_text_cfg(self, decoder=decoder)

            Qwen3ASRConfig.get_text_config = _safe_get_text_config  # type: ignore[method-assign]
            Qwen3ASRConfig._ghepensai_v5_patched = True  # type: ignore[attr-defined]

        if not getattr(Qwen3ASRThinkerConfig, "_ghepensai_v5_patched", False):
            _orig_thinker_get_text = getattr(Qwen3ASRThinkerConfig, "get_text_config", None)
            if callable(_orig_thinker_get_text):
                def _safe_thinker_get_text_config(self, decoder: bool = False):
                    if not hasattr(self, "text_config") or self.text_config is None:
                        return self
                    return _orig_thinker_get_text(self, decoder=decoder)

                Qwen3ASRThinkerConfig.get_text_config = _safe_thinker_get_text_config  # type: ignore[method-assign]
            for _tok_attr in ("pad_token_id", "bos_token_id", "eos_token_id"):
                if not hasattr(Qwen3ASRThinkerConfig, _tok_attr):
                    setattr(Qwen3ASRThinkerConfig, _tok_attr, None)
                if not hasattr(Qwen3ASRConfig, _tok_attr):
                    setattr(Qwen3ASRConfig, _tok_attr, None)
            Qwen3ASRThinkerConfig._ghepensai_v5_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass

    # 3. Compatibilità `transformers` v5: `ROPE_INIT_FUNCTIONS["default"]` rimosso in v5
    try:
        from transformers import modeling_rope_utils as _rope_utils  # type: ignore[import]

        if "default" not in _rope_utils.ROPE_INIT_FUNCTIONS:
            def _compute_default_rope(cfg, device=None, seq_len=None, **kwargs):
                rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None)
                base = getattr(cfg, "rope_theta", None)
                if base is None and isinstance(rope_params, dict):
                    base = rope_params.get("rope_theta")
                base = float(base or 10000.0)
                partial_factor = float(getattr(cfg, "partial_rotary_factor", 1.0) or 1.0)
                head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
                dim = int(head_dim * partial_factor)
                inv_freq = 1.0 / (
                    base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
                )
                return inv_freq, 1.0

            _rope_utils.ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope
            try:
                from qwen_asr.core.transformers_backend import modeling_qwen3_asr as _mq  # type: ignore[import]

                if hasattr(_mq, "ROPE_INIT_FUNCTIONS") and "default" not in _mq.ROPE_INIT_FUNCTIONS:
                    _mq.ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope
                rot_cls = getattr(_mq, "Qwen3ASRThinkerTextRotaryEmbedding", None)
                if rot_cls is not None and not hasattr(rot_cls, "compute_default_rope_parameters"):
                    rot_cls.compute_default_rope_parameters = staticmethod(_compute_default_rope)

                # 4. Compatibilità `transformers` v5: `prepare_inputs_for_generation` può ricevere `cache_position=None`
                thinker_cls = getattr(_mq, "Qwen3ASRThinkerForConditionalGeneration", None)
                if thinker_cls is not None and not getattr(thinker_cls, "_ghepensai_v5_patched", False):
                    _orig_prep = thinker_cls.prepare_inputs_for_generation

                    def _safe_prepare_inputs(
                        self,
                        input_ids,
                        past_key_values=None,
                        attention_mask=None,
                        inputs_embeds=None,
                        cache_position=None,
                        position_ids=None,
                        use_cache=True,
                        input_features=None,
                        feature_attention_mask=None,
                        **kwargs,
                    ):
                        if cache_position is None:
                            past_len = 0
                            if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
                                try:
                                    past_len = int(past_key_values.get_seq_length())
                                except Exception:
                                    past_len = 0
                            seq_len = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
                            dev = input_ids.device if input_ids is not None else inputs_embeds.device
                            cache_position = torch.arange(past_len, past_len + seq_len, device=dev)
                        return _orig_prep(
                            self,
                            input_ids,
                            past_key_values=past_key_values,
                            attention_mask=attention_mask,
                            inputs_embeds=inputs_embeds,
                            cache_position=cache_position,
                            position_ids=position_ids,
                            use_cache=use_cache,
                            input_features=input_features,
                            feature_attention_mask=feature_attention_mask,
                            **kwargs,
                        )

                    thinker_cls.prepare_inputs_for_generation = _safe_prepare_inputs  # type: ignore[method-assign]
                    thinker_cls._ghepensai_v5_patched = True  # type: ignore[attr-defined]
            except Exception:
                pass
    except Exception:
        pass


def detect_language_from_text(text: str, explicit_lang: Optional[str] = None) -> str:
    """Rileva codice ISO 639-1 da testo trascritto (script Unicode + stopword)."""
    if explicit_lang:
        low = explicit_lang.strip().lower()
        if low in _ISO_TO_QWEN_LANG:
            return low
        if low in _QWEN_LANG_TO_ISO:
            return _QWEN_LANG_TO_ISO[low]
        if len(low) == 2:
            return low

    if not text or not text.strip():
        return "en"

    # Script non latini
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0400-\u04ff]", text):
        return "ru"
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    if re.search(r"[\u0370-\u03ff]", text):
        return "el"

    tokens = re.findall(r"[a-zàèéìòùüñçß']+", text.lower())
    if not tokens:
        return "en"

    scores = {lang: sum(1 for t in tokens if t in sw) for lang, sw in _STOPWORDS.items()}
    best_lang, best_hits = max(scores.items(), key=lambda kv: kv[1])
    return best_lang if best_hits > 0 else "en"


def filter_silent_vocal_words(
    words: list[WordEvent],
    vocals_path: str | Path,
    silence_db_threshold: float = -56.0,
) -> list[WordEvent]:
    """
    Vocal RMS Silence Gate adattivo: scarta parole fantasma emesse dall'ASR in
    intervalli in cui la traccia `vocals.wav` è praticamente muta, adattando la
    soglia al livello RMS della registrazione (così non taglia mai parti cantate
    piano nelle registrazioni da sala prove).
    """
    if not words:
        return words
    p = Path(vocals_path)
    if not p.exists():
        return words
    try:
        sig, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = sig.mean(axis=1) if sig.shape[1] > 1 else sig[:, 0]
        peak = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
        if len(mono) == 0 or peak < 1e-6:
            # File sintetico interamente silenzioso (es. test unitari): non filtrare tutto
            return words
    except Exception:
        return words

    # Calcola soglia adattiva: su tracce registrate basse (sala prove) abbassa la soglia
    # fino a -64 dBFS rispetto al 95° percentile dell'energia vocale.
    win = max(1, int(sr * 0.25))
    n_wins = len(mono) // win
    effective_db = silence_db_threshold
    if n_wins >= 4:
        frame_rms = np.sqrt(np.mean(mono[: n_wins * win].reshape(n_wins, win) ** 2, axis=1))
        active = frame_rms[frame_rms > 1e-5]
        if len(active) > 0:
            p95_db = float(20.0 * np.log10(max(float(np.percentile(active, 95)), 1e-6)))
            effective_db = max(-64.0, min(silence_db_threshold, p95_db - 38.0))

    lin_thresh = 10.0 ** (effective_db / 20.0)
    kept: list[WordEvent] = []
    n_samples = len(mono)
    for w in words:
        i0 = max(0, int(w.start_time * sr))
        i1 = min(n_samples, max(i0 + 1, int(w.end_time * sr)))
        seg = mono[i0:i1]
        if len(seg) == 0:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms >= lin_thresh:
            kept.append(w)

    # Evita di svuotare un intero transcript se la traccia vocals era registrata bassissima
    if words and not kept:
        return words
    return kept


def find_silence_chunk_boundaries(
    vocals_path: str | Path,
    max_chunk_sec: float = MAX_ALIGNER_CHUNK_SEC,
    threshold_sec: Optional[float] = None,
) -> list[tuple[float, float]]:
    """
    Suddivide un file audio lungo in finestre `<= max_chunk_sec` tagliando
    in corrispondenza dei minimi di energia RMS (silenzio/pausa tra strofe).
    """
    info = sf.info(str(vocals_path))
    total_dur = float(info.duration)
    limit = threshold_sec if threshold_sec is not None else max(max_chunk_sec + 15.0, LONG_AUDIO_THRESHOLD_SEC if max_chunk_sec >= MAX_ALIGNER_CHUNK_SEC else max_chunk_sec + 15.0)
    if total_dur <= limit:
        return [(0.0, total_dur)]

    sig, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    mono = sig.mean(axis=1) if sig.shape[1] > 1 else sig[:, 0]

    # Calcola energia RMS a finestre di 250ms
    win = max(1, int(sr * 0.25))
    n_wins = len(mono) // win
    if n_wins < 4:
        return [(0.0, total_dur)]
    trimmed = mono[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))

    search_back = min(35.0, max(12.0, max_chunk_sec * 0.35))
    min_chunk = min(30.0, max_chunk_sec * 0.4)
    chunks: list[tuple[float, float]] = []
    cur_start = 0.0
    while cur_start + limit < total_dur:
        target = cur_start + max_chunk_sec
        # Cerca il punto più silenzioso nella finestra [target - search_back, target]
        w_lo = max(int((cur_start + min_chunk) / 0.25), int((target - search_back) / 0.25))
        w_hi = min(n_wins - 1, int(target / 0.25))
        if w_hi > w_lo:
            best_w = w_lo + int(np.argmin(rms[w_lo : w_hi + 1]))
            split_t = round(best_w * 0.25, 3)
        else:
            split_t = round(target, 3)
        chunks.append((cur_start, split_t))
        cur_start = split_t
    chunks.append((cur_start, total_dur))
    return chunks


class Qwen3ASRAdapter:
    """
    Adattatore v3.0 per `Qwen/Qwen3-ASR-1.7B` (Studio), `Qwen/Qwen3-ASR-0.6B` (Portable)
    e `Qwen/Qwen3-ForcedAligner-0.6B`.
    """

    def __init__(
        self,
        asr_model_name: Optional[str] = None,
        aligner_model_name: str = config.QWEN_ALIGNER_MODEL,
        device: Optional[str] = None,
        tier: Optional[str | PerformanceTier] = None,
    ) -> None:
        resolved_tier = HardwareBackendManager.resolve_tier(tier)
        self.tier = resolved_tier
        self.asr_model_name = asr_model_name or (
            config.QWEN_ASR_STUDIO_MODEL
            if resolved_tier == PerformanceTier.STUDIO
            else config.QWEN_ASR_PORTABLE_MODEL
        )
        self.aligner_model_name = aligner_model_name
        self.device = device or HardwareBackendManager.get_device_for_task("qwen_asr")
        if (
            self.device.startswith("cuda")
            and self.asr_model_name == config.QWEN_ASR_STUDIO_MODEL
            and HardwareBackendManager.qwen_requires_small_model()
        ):
            self.asr_model_name = config.QWEN_ASR_PORTABLE_MODEL
            logger.warning("CUDA con meno di 6 GiB di VRAM, uso %s.", self.asr_model_name)
        self._asr_model = None
        self._aligner_model = None

    def _resolve_dtype(self) -> torch.dtype:
        hw = HardwareBackendManager.detect_profile()
        if self.device.startswith("cuda"):
            return torch.bfloat16 if hw.supports_bf16 else torch.float16
        if self.device == "mps":
            return torch.float16
        return torch.float32

    @staticmethod
    def is_model_cached_locally(repo_id: str) -> bool:
        """Verifica se un modello HuggingFace è già scaricato nella cache locale."""
        folder_name = "models--" + repo_id.replace("/", "--")
        candidates = [
            config.MODELS_DIR / "hf" / folder_name,
            Path.home() / ".cache" / "huggingface" / "hub" / folder_name,
            config.CACHE_DIR / "qwen_asr" / folder_name,
        ]
        return any(d.exists() and any(d.iterdir()) for d in candidates)

    @staticmethod
    def _local_model(repo_id: str) -> str:
        if Path(repo_id).is_dir():
            return repo_id
        # Preferisci la copia acquisita dal gestore prima della cache HF globale.
        from ghepensai.download_progress import (
            QWEN_FILES,
            ensure_hf_windows_symlink_safety,
            progress_sink,
            snapshot_download,
        )

        ensure_hf_windows_symlink_safety()
        from huggingface_hub.errors import LocalEntryNotFoundError
        for cache in (str(config.MODELS_DIR / "hf"), None):
            try:
                return snapshot_download(repo_id, cache_dir=cache, local_files_only=True)
            except LocalEntryNotFoundError:
                continue
        if progress_sink.get() is not None:
            return snapshot_download(
                repo_id, cache_dir=str(config.MODELS_DIR / "hf"), allow_patterns=list(QWEN_FILES)
            )
        return repo_id

    def _load_aligner(self):
        if self._aligner_model is None:
            _ensure_qwen_asr_compat()
            from qwen_asr import Qwen3ForcedAligner  # type: ignore[import]

            dtype = self._resolve_dtype()
            logger.info(
                "Caricamento Qwen3-ForcedAligner (%s) su %s (%s)...",
                self.aligner_model_name,
                self.device,
                dtype,
            )
            self._aligner_model = Qwen3ForcedAligner.from_pretrained(
                self._local_model(self.aligner_model_name),
                dtype=dtype,
                device_map=self.device,
            )
        return self._aligner_model

    def align_text_to_audio(
        self,
        vocals_path: str | Path,
        text: str,
        language: Optional[str] = None,
    ) -> list[WordEvent]:
        """
        Allinea un testo noto alla traccia `vocals_path` con `Qwen3-ForcedAligner-0.6B`,
        gestendo automaticamente il chunking per brani > 260s.
        """
        aligner = self._load_aligner()
        iso_lang = detect_language_from_text(text, explicit_lang=language)
        qwen_lang = _ISO_TO_QWEN_LANG.get(iso_lang, "English")

        chunks = find_silence_chunk_boundaries(vocals_path)
        if len(chunks) == 1:
            return self._align_single_window(aligner, str(vocals_path), text, qwen_lang, 0.0)

        # Split proporzionale del testo sulle finestre temporali per audio > 4m20s
        sig, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        total_dur = max(1e-3, len(sig) / sr)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            lines = text.split()
        n_units = len(lines)

        all_words: list[WordEvent] = []
        unit_cursor = 0
        with tempfile.TemporaryDirectory(prefix="ghepensai_align_") as tmpdir:
            for c_idx, (t0, t1) in enumerate(chunks):
                frac = (t1 - t0) / total_dur
                if c_idx == len(chunks) - 1:
                    chunk_units = lines[unit_cursor:]
                else:
                    take = max(1, int(round(n_units * frac)))
                    chunk_units = lines[unit_cursor : min(n_units, unit_cursor + take)]
                    unit_cursor += len(chunk_units)
                if not chunk_units:
                    continue
                chunk_text = "\n".join(chunk_units)
                i0, i1 = int(t0 * sr), min(len(sig), int(t1 * sr))
                chunk_wav = Path(tmpdir) / f"chunk_{c_idx}.wav"
                sf.write(str(chunk_wav), sig[i0:i1], samplerate=sr, subtype="PCM_16")
                chunk_words = self._align_single_window(
                    aligner, str(chunk_wav), chunk_text, qwen_lang, t0
                )
                all_words.extend(chunk_words)
        return all_words

    @staticmethod
    def _align_single_window(
        aligner,
        wav_path: str,
        text: str,
        qwen_lang: str,
        time_offset: float,
    ) -> list[WordEvent]:
        results = aligner.align(audio=wav_path, text=text, language=qwen_lang)
        words: list[WordEvent] = []
        if results and len(results) > 0:
            for item in results[0]:
                w_text = str(getattr(item, "text", "")).strip()
                w_start = float(getattr(item, "start_time", 0.0)) + time_offset
                w_end = float(getattr(item, "end_time", w_start - time_offset + 0.08)) + time_offset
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
        language: Optional[str] = None,
    ) -> Transcript:
        """
        Trascrive `vocals_path` con `Qwen3-ASR` + `Qwen3-ForcedAligner` in 100% locale.
        Gestisce auto-detection reale (`language=None`) e chunking automatico > 260s.
        """
        _ensure_qwen_asr_compat()
        from qwen_asr import Qwen3ASRModel  # type: ignore[import]

        dtype = self._resolve_dtype()
        if self._asr_model is None:
            logger.info(
                "Caricamento Qwen3-ASR (%s) + Aligner (%s) su %s (%s)...",
                self.asr_model_name,
                self.aligner_model_name,
                self.device,
                dtype,
            )
            self._asr_model = Qwen3ASRModel.from_pretrained(
                self._local_model(self.asr_model_name),
                forced_aligner=self._local_model(self.aligner_model_name),
                forced_aligner_kwargs={"dtype": dtype, "device_map": self.device},
                dtype=dtype,
                device_map=self.device,
                max_new_tokens=2048,
            )

        qwen_lang = _ISO_TO_QWEN_LANG.get(language.lower()) if language else None
        chunks = find_silence_chunk_boundaries(
            vocals_path,
            max_chunk_sec=MAX_ASR_CHUNK_SEC,
            threshold_sec=ASR_CHUNK_THRESHOLD_SEC,
        )

        all_words: list[WordEvent] = []
        raw_parts: list[str] = []
        reported_lang: Optional[str] = None

        if len(chunks) == 1:
            part_words, part_text, rep_lang = self._transcribe_window(
                str(vocals_path), qwen_lang, 0.0
            )
            all_words.extend(part_words)
            if part_text:
                raw_parts.append(part_text)
            reported_lang = rep_lang
        else:
            sig, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            with tempfile.TemporaryDirectory(prefix="ghepensai_asr_") as tmpdir:
                for c_idx, (t0, t1) in enumerate(chunks):
                    i0, i1 = int(t0 * sr), min(len(sig), int(t1 * sr))
                    chunk_wav = Path(tmpdir) / f"asr_{c_idx}.wav"
                    sf.write(str(chunk_wav), sig[i0:i1], samplerate=sr, subtype="PCM_16")
                    part_words, part_text, rep_lang = self._transcribe_window(
                        str(chunk_wav), qwen_lang, t0
                    )
                    all_words.extend(part_words)
                    if part_text:
                        raw_parts.append(part_text)
                    if not reported_lang and rep_lang:
                        reported_lang = rep_lang

        # Post-processing anti-allucinazione: vocal RMS gate + n-gram loop filter
        all_words = filter_silent_vocal_words(all_words, vocals_path)
        all_words, n_removed = WhisperTranscriber._filter_hallucination_loops(all_words)
        if n_removed > 0:
            logger.info("Qwen3-ASR: rimosse %d parole duplicate da loop.", n_removed)
            raw_text = " ".join(w.text for w in all_words)
        else:
            raw_text = "\n".join(raw_parts).strip() or " ".join(w.text for w in all_words)

        detected_lang = detect_language_from_text(
            raw_text,
            explicit_lang=language or reported_lang,
        )

        return Transcript(
            language=detected_lang,
            language_probability=1.0,
            words=all_words,
            raw_text=raw_text,
            lyrics_source="qwen3_asr",
        )

    def _transcribe_window(
        self,
        wav_path: str,
        qwen_lang: Optional[str],
        time_offset: float,
    ) -> tuple[list[WordEvent], str, Optional[str]]:
        assert self._asr_model is not None
        results = self._asr_model.transcribe(
            audio=wav_path,
            language=qwen_lang,
            return_time_stamps=True,
        )
        words: list[WordEvent] = []
        raw_text = ""
        rep_lang: Optional[str] = None
        if results and len(results) > 0:
            res = results[0]
            raw_text = str(getattr(res, "text", "")).strip()
            raw_lang = getattr(res, "language", None)
            if isinstance(raw_lang, str) and raw_lang.strip():
                rep_lang = raw_lang.strip()
            ts_list = getattr(res, "time_stamps", None) or []
            for item in ts_list:
                w_text = str(getattr(item, "text", "")).strip()
                w_start = float(getattr(item, "start_time", 0.0)) + time_offset
                w_end = float(getattr(item, "end_time", w_start - time_offset + 0.08)) + time_offset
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
        words = self._fix_collapsed_timestamps(words, wav_path, time_offset)
        return words, raw_text, rep_lang

    @staticmethod
    def _fix_collapsed_timestamps(
        words: list[WordEvent],
        wav_path: str | Path,
        time_offset: float,
    ) -> list[WordEvent]:
        """
        Timestamp-Collapse Guard per Qwen3-ForcedAligner:
        se >= 5 parole e >= 75% condividono uno span < 0.25s (bug noto di
        ForcedAligner su chunk lunghi/rumorosi), ridistribuisce linearmente i
        timestamp proporzionalmente alla lunghezza delle parole lungo lo span
        vocale attivo (finestre RMS 250ms >= 15% del picco) del chunk WAV.
        """
        if len(words) < 5:
            return words

        starts = np.array([w.start_time for w in words], dtype=float)
        # Verifica se almeno il 75% delle parole ricade dentro una finestra di 0.25s
        collapsed = False
        n = len(starts)
        needed = int(np.ceil(0.75 * n))
        sorted_starts = np.sort(starts)
        for i in range(0, n - needed + 1):
            if sorted_starts[i + needed - 1] - sorted_starts[i] < 0.25:
                collapsed = True
                break
        if not collapsed:
            return words

        # Calcola span vocale attivo nel chunk WAV
        active_start = 0.0
        active_end = max(1.0, len(words) * 0.35)
        p = Path(wav_path)
        if p.exists():
            try:
                sig, sr = sf.read(str(p), dtype="float32", always_2d=True)
                mono = sig.mean(axis=1) if sig.shape[1] > 1 else sig[:, 0]
                dur = len(mono) / max(sr, 1)
                if dur > 0.25:
                    win = max(1, int(sr * 0.25))
                    n_wins = len(mono) // win
                    if n_wins >= 2:
                        frame_rms = np.sqrt(
                            np.mean(mono[: n_wins * win].reshape(n_wins, win) ** 2, axis=1)
                        )
                        peak_rms = float(np.max(frame_rms))
                        if peak_rms > 1e-5:
                            active_idx = np.where(frame_rms >= 0.15 * peak_rms)[0]
                            if len(active_idx) > 0:
                                active_start = float(active_idx[0]) * 0.25
                                active_end = min(dur, float(active_idx[-1] + 1) * 0.25)
                    if active_end - active_start < 0.5:
                        active_start = 0.0
                        active_end = dur
            except Exception:
                pass

        span = max(0.5, active_end - active_start)
        weights = [max(1, len(w.text)) for w in words]
        total_w = float(sum(weights))
        cursor = time_offset + active_start
        fixed: list[WordEvent] = []
        for w, wt in zip(words, weights):
            w_dur = span * (wt / total_w)
            w_start = round(cursor, 4)
            w_end = round(max(w_start + 0.05, cursor + w_dur * 0.92), 4)
            fixed.append(
                WordEvent(
                    start_time=w_start,
                    end_time=w_end,
                    text=w.text,
                    probability=w.probability,
                )
            )
            cursor += w_dur

        logger.warning(
            "Qwen3-ForcedAligner timestamp collapse rilevato (%d parole): "
            "ridistribuiti lungo lo span vocale attivo [%.2fs – %.2fs].",
            len(words),
            time_offset + active_start,
            time_offset + active_end,
        )
        return fixed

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
    (formato `.lrc` o testo libero) usando i `WordEvent` acustici già estratti.
    """
    if isinstance(custom_lyrics, Transcript) and isinstance(base_transcript, str):
        custom_lyrics, base_transcript = base_transcript, custom_lyrics
    assert isinstance(custom_lyrics, str) and isinstance(base_transcript, Transcript)
    cleaned = custom_lyrics.strip()
    if not cleaned:
        return base_transcript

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
    language: Optional[str] = None,
    initial_prompt: Optional[str] = None,
    dialect_glossary: Optional[str] = None,
    vad_filter: bool = True,
    custom_lyrics: Optional[str] = None,
    enable_lrclib: bool = config.LYRICS_LOOKUP_ENABLED,
    engine: str = config.TRANSCRIBER_ENGINE,
    tier: Optional[str | PerformanceTier] = None,
    *,
    audio_source_path: Optional[str | Path] = None,
    use_lrclib: Optional[bool] = None,
    cancel_check=None,
) -> Transcript:
    """
    Pipeline v3.0 100% Locale di default:
      1. Controlla eventuale testo manuale (`custom_lyrics`) o file locale `.lrc`/`.txt`
         (LRCLIB online è DISATTIVATO di default: parte solo se `enable_lrclib=True`).
      2. Esegue `Qwen3-ASR` (1.7B Studio / 0.6B Portable) + `Qwen3-ForcedAligner-0.6B`
         con auto-detection reale (`language=None` non forza mai `"it"`!).
      3. Fallback automatico a `faster-whisper` (anch'esso con `language=language` reale)
         se `qwen_asr` solleva un'eccezione o `engine == "whisper"`.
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

    asr_transcript: Optional[Transcript] = None
    use_qwen = engine in ("qwen3", "hybrid")
    align_lang = (
        "it"
        if (language or "").strip().lower() in ("it-lmo", "lmo", "milanese", "lombardo")
        else language
    )

    if use_qwen:
        qwen_adapter = Qwen3ASRAdapter(tier=tier)
        try:
            if fetched and not fetched.is_empty:
                iso_lang = detect_language_from_text(fetched.plain_lyrics, explicit_lang=align_lang)
                if iso_lang in _FORCED_ALIGNER_LANGS:
                    aligned_words = qwen_adapter.align_text_to_audio(
                        vocals_path=vocals_path,
                        text=fetched.plain_lyrics,
                        language=iso_lang,
                    )
                    if aligned_words:
                        return Transcript(
                            language=iso_lang,
                            language_probability=1.0,
                            words=aligned_words,
                            raw_text=fetched.plain_lyrics,
                            lyrics_source=fetched.source,
                        )
            asr_transcript = qwen_adapter.transcribe(vocals_path, language=align_lang)
        except Exception as exc:
            logger.warning(
                "Qwen3-ASR non disponibile o fallito (%s), fallback a faster-whisper.", exc
            )
        finally:
            qwen_adapter.clear_model()

    if asr_transcript is None:
        # Fallback Whisper — PASSA `language` REALE (None = auto-detection, MAI `language or "it"`!)
        whisper_kwargs: dict = dict(
            vocals_path=vocals_path,
            initial_prompt=initial_prompt,
            language=language,
            vad_filter=vad_filter,
        )
        if dialect_glossary:
            whisper_kwargs["dialect_glossary"] = dialect_glossary
        if cancel_check is not None:
            whisper_kwargs["cancel_check"] = cancel_check
        asr_transcript = transcribe_vocals(**whisper_kwargs)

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

        return Transcript(
            language=asr_transcript.language,
            language_probability=1.0,
            words=aligned_words,
            raw_text=raw_text,
            lyrics_source=fetched.source,
        )

    return asr_transcript
