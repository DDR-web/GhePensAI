"""
GhePensAI — Fase 3: Whisper Adapter (CTranslate2 / MLX)
================================================================
Responsabilità:
  - Caricare Whisper large-v3-turbo sulla GPU compatibile o in int8 su CPU.
  - Trascrivere la traccia "vocals" prodotta da Demucs con timestamp
    a livello di singola parola (word_timestamps=True), indispensabili
    per l'allineatore testo-accordi della Fase 4.
  - Esporre un initial_prompt configurabile per condizionare i pesi del
    decoder Whisper a riconoscere il dialetto milanese senza italianizzare
    forzatamente le espressioni tipiche.
  - Applicare Voice Activity Detection (VAD) per filtrare le sezioni
    strumentali e i silenzi tipici delle registrazioni live da sala prove,
    prevenendo le "allucinazioni" di testo su segmenti non vocali.
  - Applicare un filtro di qualità per scartare parole con probabilità
    di trascrizione molto bassa (artefatti di rumori interpretati come voce).
  - Restituire un oggetto Transcript con la lista di WordEvent tipizzati
    e il testo grezzo completo del brano.

Architettura interna:
  ┌──────────────────────────────────────────────────────────────────────┐
  │  TranscriptConfig                                                    │
  │  (dataclass con tutti i parametri faster-whisper esposti)            │
  └─────────────────────────┬────────────────────────────────────────────┘
                            │
  ┌─────────────────────────▼────────────────────────────────────────────┐
  │  WhisperTranscriber                                                  │
  │  ├── _model: WhisperModel | None   (Lazy Initialization)            │
  │  ├── transcribe(vocals_path) → Transcript   (metodo pubblico)       │
  │  ├── _get_model() → WhisperModel             (carica se None)       │
  │  ├── _consume_segments() → tuple[list[WordEvent], str]              │
  │  │     └── itera il generator di segmenti, raccoglie WordEvent      │
  │  ├── _clean_word_text() → str                (normalizzazione)      │
  │  └── clear_model()                           (libera RAM)           │
  └──────────────────────────────────────────────────────────────────────┘

Note su faster-whisper e CTranslate2:
  - faster-whisper è un'implementazione ottimizzata di Whisper su CTranslate2.
  - compute_type="int8": quantizza i pesi del modello a 8 bit interi.
    Riduce l'uso di RAM da ~6 GB (float32) a ~1.5 GB con perdita di
    accuratezza trascurabile sulla trascrizione (< 1% WER delta su IT).
  - cpu_threads=6: mappa su `intra_op_num_threads` di CTranslate2,
    controllando il parallelismo dentro ogni operazione (matmul, etc.).
    Ideale per 6 core fisici (Ryzen 5 7600). Non aumentare oltre i core
    fisici: causa thrashing da context switch.
  - num_workers=2: thread di prefetching audio. Mantenerlo basso (1–2)
    su singolo file per non sprecare core al preprocessing.
  - temperature=0.0: decodifica greedy (deterministica). Più coerente
    di temperature > 0 per trascrizione di testi ripetuti (ritornelli).

Note sul VAD filter:
  - faster-whisper integra Silero VAD per rilevare automaticamente
    i segmenti con voce attiva, saltando strumentali e silenzi.
  - Cruciale per registrazioni live: senza VAD, Whisper alluciocina testo
    su sezioni di sola chitarra/batteria.
  - `min_silence_duration_ms=600`: non spezza le parole con respiro breve
    (pausa naturale tra strofa e ritornello ~ 0.6–2s in un brano rock).

Note sull'initial_prompt per dialetto milanese:
  - Il decoder Whisper è un modello autoregressivo: il testo precedente
    condiziona le probabilità del token successivo.
  - Fornire un initial_prompt che contenga parole dialettali naturali
    "innesca" il decoder a produrre output simili anziché correggere
    automaticamente verso l'italiano standard.
  - Il prompt è esposto in TranscriptConfig.initial_prompt e sovrascrivibile
    a runtime per band che cantano in altri dialetti o lingue.
"""

from __future__ import annotations

import gc
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Generator, Optional

from ghepensai import config
from ghepensai.models import Transcript, WordEvent

logger = logging.getLogger(__name__)


_ACCELERATOR_ERROR_TOKENS: tuple[str, ...] = (
    "cublas",
    "cudnn",
    "libcublas",
    "libcudnn",
    "curand",
    "cusolver",
    "cuda",
    "out of memory",
    "nvrtc",
    "device-side assert",
    "hip error",
    "hiperror",
    "hipblas",
    "rocblas",
    "miopen",
    "metal error",
    "metal::",
    "mlx.core",
    "mlx_whisper",
)


def _is_accelerator_error(exc: BaseException) -> bool:
    """Riconosce errori di accelerazione lungo l'intera catena di eccezioni."""
    visited: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        msg = str(cur).lower()
        if any(tok in msg for tok in _ACCELERATOR_ERROR_TOKENS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# ---------------------------------------------------------------------------
# Initial prompt — dialetto milanese
# ---------------------------------------------------------------------------

# Prompt arricchito rispetto alla config base: contiene frammenti testuali
# in dialetto milanese che "condizionano" il decoder Whisper a produrre
# output simili senza tradurre o normalizzare le espressioni dialettali.
#
# Struttura del prompt:
#   1. Dichiarazione di contesto (testo cantato, non parlato).
#   2. Avviso sul dialetto con esempi di termini specifici.
#   3. Istruzione esplicita a NON correggere in italiano standard.
#
# Termini milanesi inclusi come "ancora":
#   minga (mica/non), l'è (è), gh'è (c'è), rà/andà (andare/andato),
#   trà (tra), vardà (guardare), savé (sapere), parché (perché),
#   cossa (cosa), dent (dentro), fò (fuori), nagòt (niente).

MILANESE_INITIAL_PROMPT: str = (
    "O mia bela Madunina, che te brillet de lontan, tüta d'ora e piscinina, ti te dominet Milan. "
    "Dialett milanes, non tradurre: gh'è minga de andà via, l'è inscì, savé parché, "
    "vardà dent e fò, cossa te voeuret, gh'hoo nagòt, sü e giò, mì, tì, lü, lee, semper insema."
)

_MILANESE_LANG_ALIASES: frozenset[str] = frozenset({"it-lmo", "lmo", "milanese", "lombardo"})


# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------


@dataclass
class TranscriptConfig:
    """
    Parametri di configurazione per WhisperTranscriber.

    Tutti i parametri hanno default ottimizzati per il target hardware
    (Ryzen 5 7600, 6 core fisici, nessuna GPU CUDA).

    Attributes:
        model_name:       Modello faster-whisper. Default "large-v3-turbo"
                          (massima accuratezza/velocità, ~1.5 GB RAM in int8).
        device:           CPU, CUDA (NVIDIA o ROCm) oppure MLX su Apple Silicon.
        compute_type:     Tipo di quantizzazione. "int8" ottimale su CPU
                          (bilanciamento accuratezza/velocità/RAM).
        cpu_threads:      Thread CTranslate2 (intra_op). Uguale ai core
                          fisici del Ryzen 5 7600 = 6.
        num_workers:      Thread di prefetching audio. 2 è il massimo utile
                          per file singolo su 6 core.
        language:         Lingua attesa. "it" per italiano. Specificarlo
                          evita il rilevamento automatico (più lento e meno
                          accurato su registrazioni rumorose).
        initial_prompt:   Testo di contesto per condizionare il decoder.
                          Pre-configurato per dialetto milanese.
        beam_size:        Larghezza del beam search. 5 = buon bilanciamento
                          qualità/velocità. Aumentare a 10 per massima qualità.
        vad_filter:       Abilita Silero VAD per filtrare sezioni non vocali.
                          SEMPRE True per registrazioni live.
        vad_min_silence_ms: Pausa minima (ms) per separare segmenti VAD.
                           600ms evita di spezzare frasi con respiri brevi.
        vad_speech_pad_ms:  Padding (ms) aggiunto prima/dopo ogni segmento VAD
                           per non troncare consonanti iniziali/finali.
        temperature:      0.0 = decodifica greedy (deterministica e coerente
                          su ritornelli ripetuti). Non aumentare.
        condition_on_previous_text: True = il decoder usa il testo del
                          segmento precedente come contesto. Aiuta la
                          coerenza dialettale tra strofe consecutive.
        no_speech_threshold:  Soglia probabilità "no speech" di Whisper.
                          Segmenti con p(no_speech) > soglia vengono scartati.
        log_prob_threshold:  Soglia log-probabilità media del segmento.
                          Segmenti sotto soglia sono probabilmente allucinazioni.
        compression_ratio_threshold: Rapporto di compressione gzip del testo.
                          Alto (>2.4) indica testo ripetitivo/allucinato.
        min_word_probability: Parole con probabilità < soglia vengono scartate
                          dall'output (artefatti di rumori interpretati come voce).
        download_root:    Directory cache per i pesi del modello.
    """
    # ── Hardware ──────────────────────────────────────────────────────────
    model_name:   str   = config.WHISPER_MODEL          # "large-v3-turbo"
    device:       str   = config.WHISPER_DEVICE         # "cpu"
    compute_type: str   = config.WHISPER_COMPUTE_TYPE   # "int8"
    cpu_threads:  int   = config.WHISPER_CPU_THREADS    # 6
    num_workers:  int   = 2

    # ── Trascrizione ──────────────────────────────────────────────────────
    language:     Optional[str] = config.WHISPER_LANGUAGE       # None = auto-detection multilingua
    initial_prompt: Optional[str] = None
    dialect_glossary: Optional[str] = None
    beam_size:    int   = 5
    temperature:  float = 0.0
    condition_on_previous_text: bool = False

    # ── VAD (Voice Activity Detection) ────────────────────────────────────
    vad_filter:         bool  = True
    vad_min_silence_ms: int   = 500
    vad_speech_pad_ms:  int   = 350

    # ── Filtri qualità segmento (Whisper-interno) ─────────────────────────
    no_speech_threshold:         float = 0.60   # p(silenzio) > 0.6 → scarta
    log_prob_threshold:          float = -1.0   # log-prob media minima
    compression_ratio_threshold: float = 2.4    # gzip ratio max

    # ── Filtro parole post-processing ─────────────────────────────────────
    min_word_probability: float = 0.10   # scarta parole "fantasma"

    # ── Paths ─────────────────────────────────────────────────────────────
    download_root: str = str(config.CACHE_DIR / "whisper")

    def __post_init__(self) -> None:
        raw_lang = (self.language or "").strip().lower()
        if raw_lang in _MILANESE_LANG_ALIASES:
            self.language = "it"
            if self.initial_prompt is None:
                self.initial_prompt = MILANESE_INITIAL_PROMPT
        elif self.initial_prompt is None and self.language == "it":
            self.initial_prompt = MILANESE_INITIAL_PROMPT

        if self.dialect_glossary and self.dialect_glossary.strip():
            terms = [
                p.strip()
                for p in re.split(r"[\n,;]+", self.dialect_glossary)
                if p.strip()
            ]
            if terms:
                clean_gloss = ", ".join(terms)
                if self.initial_prompt:
                    self.initial_prompt = f"{self.initial_prompt} {clean_gloss}".strip()
                else:
                    self.initial_prompt = clean_gloss

    @property
    def model_size(self) -> str:
        return self.model_name



# ---------------------------------------------------------------------------
# WhisperTranscriber — classe principale
# ---------------------------------------------------------------------------


class WhisperTranscriber:
    """
    Adattatore faster-whisper per la trascrizione della traccia vocale.

    Usa il pattern Lazy Initialization: il modello viene caricato
    (e scaricato da internet se necessario) solo alla prima chiamata a
    transcribe(), non al momento del costruttore. Questo consente di
    creare l'istanza all'avvio del CLI senza bloccare per ~30–60 secondi.

    Uso tipico:
        transcriber = WhisperTranscriber()
        transcript  = transcriber.transcribe(tracks.vocals_path)
        # transcript.words: lista di WordEvent con timestamp millimetrici
    """

    def __init__(self, cfg: Optional[TranscriptConfig] = None) -> None:
        self.cfg = cfg or TranscriptConfig()
        self._model = None   # caricamento lazy

        logger.debug(
            "WhisperTranscriber configurato: modello=%s  device=%s  "
            "compute=%s  threads=%d  language=%s  vad=%s",
            self.cfg.model_name,
            self.cfg.device,
            self.cfg.compute_type,
            self.cfg.cpu_threads,
            self.cfg.language,
            self.cfg.vad_filter,
        )

    # ── Metodo pubblico principale ─────────────────────────────────────────

    def transcribe(
        self,
        vocals_path: str | Path,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Transcript:
        """
        Trascrive la traccia vocals con timestamps per singola parola.

        Flusso:
          1. Carica il modello (lazy, prima chiamata ~30–60s su CPU).
          2. Invoca model.transcribe() con VAD e word_timestamps abilitati.
          3. Consuma il generator di segmenti, raccoglie WordEvent.
          4. Applica filtri di qualità (probabilità minima parola).
          5. Ricostruisce il testo grezzo completo.
          6. Restituisce Transcript con lingua, probabilità e parole.

        Args:
            vocals_path: Percorso al file vocals.wav prodotto da Demucs.

        Returns:
            Transcript con words (lista di WordEvent con timestamps precisi)
            e raw_text (testo completo concatenato).

        Raises:
            FileNotFoundError: Se vocals_path non esiste.
            RuntimeError:      Se il modello non riesce ad essere caricato.
        """
        vocals_path = Path(vocals_path)
        if not vocals_path.exists():
            raise FileNotFoundError(f"File vocals non trovato: {vocals_path}")

        logger.info(
            "━━━━ Whisper Transcription ━━━━  File: %s  Modello: %s [%s/%s]  "
            "Thread: %d  VAD: %s",
            vocals_path.name,
            self.cfg.model_name,
            self.cfg.device,
            self.cfg.compute_type,
            self.cfg.cpu_threads,
            self.cfg.vad_filter,
        )

        t0 = time.perf_counter()

        try:
            words, raw_text, info = self._run_transcribe_once(vocals_path, cancel_check=cancel_check)
        except Exception as exc:
            if self.cfg.device != "cpu" and (
                _is_accelerator_error(exc)
                or (self.cfg.device == "mlx" and isinstance(exc, (ImportError, RuntimeError)))
            ):
                logger.warning(
                    "Errore di accelerazione durante Whisper [%s/%s]: %s. "
                    "Eseguo fallback automatico e trasparente su CPU (int8)...",
                    self.cfg.device,
                    self.cfg.compute_type,
                    exc,
                )
                self.clear_model()
                self.cfg.device = "cpu"
                self.cfg.compute_type = "int8"
                words, raw_text, info = self._run_transcribe_once(vocals_path, cancel_check=cancel_check)
            else:
                raise

        # ── Vocal RMS silence gate + filtro parola isolata di coda ─────────
        before_count = len(words)
        if words:
            try:
                from ghepensai.transcriber.qwen_asr_adapter import filter_silent_vocal_words

                words = filter_silent_vocal_words(words, vocals_path)
            except Exception as exc:
                logger.debug("Vocal RMS silence gate saltato: %s", exc)

        # Scarta eventuale singola parola fantasma isolata nel fade-out finale
        if (
            len(words) >= 2
            and words[-1].probability < 0.45
            and (words[-1].start_time - words[-2].end_time) > 5.0
        ):
            logger.info(
                "Parola isolata di coda filtrata (p=%.2f, gap=%.1fs): '%s'",
                words[-1].probability,
                words[-1].start_time - words[-2].end_time,
                words[-1].text,
            )
            words = words[:-1]

        if len(words) != before_count:
            raw_text = " ".join(w.text for w in words)

        elapsed = time.perf_counter() - t0
        logger.info(
            "✓ Trascrizione completata in %.1fs — "
            "%d parole  lingua: %s (p=%.2f)  RTF: %.2fx",
            elapsed,
            len(words),
            info.language,
            info.language_probability,
            elapsed / max(info.duration, 1e-6),   # Real-Time Factor
        )

        # ── Log parole filtrate ────────────────────────────────────────────
        return Transcript(
            language=info.language,
            language_probability=round(float(info.language_probability), 4),
            words=words,
            raw_text=raw_text,
        )

    def _detect_vocal_islands(self, vocals_path: Path):
        """
        Esegue Silero VAD sulla traccia vocale (> 35s) e raggruppa i segmenti parlati/cantati
        in 'isole vocali' separate ogni volta che c'è uno stacco strumentale >= 3.5s
        oppure quando il blocco raggiunge 28s (evitando lo stitching cieco di faster-whisper
        che può far saltare intere strofe dopo assoli lunghi o teletrasportare parole).
        """
        if not self.cfg.vad_filter:
            return None
        try:
            import librosa
            import numpy as np
            import soundfile as sf
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            sf_info = sf.info(str(vocals_path))
            total_dur = float(sf_info.duration)
            if total_dur <= 35.0:
                return None

            sig, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            mono = sig.mean(axis=1) if sig.shape[1] > 1 else sig[:, 0]
            if len(mono) == 0:
                return None
            if sr != 16000:
                y16 = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
            else:
                y16 = mono.astype(np.float32, copy=False)

            raw_chunks = get_speech_timestamps(
                y16,
                VadOptions(
                    threshold=0.35,
                    min_silence_duration_ms=self.cfg.vad_min_silence_ms,
                    speech_pad_ms=self.cfg.vad_speech_pad_ms,
                ),
            )
            if not raw_chunks:
                return None

            # Raggruppa chunk vicini in isole vocali (split su pause >= 3.5s o blocco > 28s)
            islands: list[list[float]] = []
            for ch in raw_chunks:
                c_start = float(ch["start"]) / 16000.0
                c_end = float(ch["end"]) / 16000.0
                if not islands:
                    islands.append([c_start, c_end])
                else:
                    cur_start, cur_end = islands[-1]
                    if (c_start - cur_end) >= 3.5 or (c_end - cur_start) > 28.0:
                        islands.append([c_start, c_end])
                    else:
                        islands[-1][1] = max(cur_end, c_end)

            if len(islands) < 2:
                return None

            # Piccolo margine non-sovrapposto (0.25s) per non tagliare attacchi consonantici
            padded: list[tuple[float, float]] = []
            for idx, (s, e) in enumerate(islands):
                lo = max(0.0, s - 0.25)
                hi = min(total_dur, e + 0.25)
                if idx > 0:
                    prev_e = islands[idx - 1][1]
                    lo = max(lo, 0.5 * (prev_e + s))
                if idx + 1 < len(islands):
                    next_s = islands[idx + 1][0]
                    hi = min(hi, 0.5 * (e + next_s))
                if hi - lo >= 0.15:
                    padded.append((round(lo, 4), round(hi, 4)))

            if len(padded) < 2:
                return None
            return y16, total_dur, padded
        except Exception as exc:
            logger.debug("Vocal-Island VAD saltato (uso percorso standard): %s", exc)
            return None

    def _run_transcribe_once(
        self,
        vocals_path: Path,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        """
        Esegue caricamento modello, invocazione `model.transcribe()` (con Vocal-Island VAD
        su tracce lunghe > 35s per evitare salti dopo gli assoli), consumo del generator
        (dove CTranslate2 può caricare pigramente libcublas.so.12) ed eventuale fallback no-VAD.
        """
        model = self._get_model()

        island_data = self._detect_vocal_islands(vocals_path) if self.cfg.vad_filter else None
        if island_data is not None:
            y16, total_dur, islands = island_data
            logger.info(
                "Vocal-Island VAD: %d isole vocali rilevate su %.1fs (trascrizione indipendente per sezione).",
                len(islands),
                total_dur,
            )

            detected_lang = self.cfg.language
            detected_lang_prob = 1.0 if detected_lang else 0.0
            island_results: dict[int, tuple[list[WordEvent], str]] = {}

            def _transcribe_island(idx: int, lang_opt: Optional[str]):
                t0_sec, t1_sec = islands[idx]
                i0 = max(0, int(round(t0_sec * 16000)))
                i1 = min(len(y16), int(round(t1_sec * 16000)))
                clip16 = y16[i0:i1]
                if len(clip16) < 1600:
                    return [], "", None
                segs_gen, seg_info = model.transcribe(
                    clip16,
                    language=lang_opt,
                    initial_prompt=self.cfg.initial_prompt,
                    word_timestamps=True,
                    beam_size=self.cfg.beam_size,
                    temperature=self.cfg.temperature,
                    condition_on_previous_text=self.cfg.condition_on_previous_text,
                    no_speech_threshold=self.cfg.no_speech_threshold,
                    log_prob_threshold=self.cfg.log_prob_threshold,
                    compression_ratio_threshold=self.cfg.compression_ratio_threshold,
                    vad_filter=False,
                )
                isl_words, isl_text = self._consume_segments(segs_gen)
                shifted = [
                    WordEvent(
                        start_time=round(w.start_time + t0_sec, 4),
                        end_time=round(w.end_time + t0_sec, 4),
                        text=w.text,
                        probability=w.probability,
                    )
                    for w in isl_words
                ]
                return shifted, isl_text, seg_info

            # Se auto-detection, blocca la lingua sull'isola vocale più lunga per coerenza
            if detected_lang is None:
                probe_idx = max(range(len(islands)), key=lambda i: islands[i][1] - islands[i][0])
                p_words, p_text, p_info = _transcribe_island(probe_idx, None)
                island_results[probe_idx] = (p_words, p_text)
                if p_info is not None:
                    detected_lang = getattr(p_info, "language", None) or "en"
                    detected_lang_prob = float(getattr(p_info, "language_probability", 0.0))

            all_words: list[WordEvent] = []
            all_texts: list[str] = []
            for idx in range(len(islands)):
                if cancel_check is not None and cancel_check():
                    logger.info("Vocal-Island VAD interrotto su richiesta di annullamento.")
                    return [], "", SimpleNamespace(
                        language=detected_lang or "en",
                        language_probability=detected_lang_prob,
                        duration=total_dur,
                    )
                if idx in island_results:
                    isl_words, isl_text = island_results[idx]
                else:
                    isl_words, isl_text, seg_info = _transcribe_island(idx, detected_lang)
                    if detected_lang is None and seg_info is not None:
                        detected_lang = getattr(seg_info, "language", None)
                        detected_lang_prob = float(getattr(seg_info, "language_probability", 0.0))
                all_words.extend(isl_words)
                if isl_text:
                    all_texts.append(isl_text)

            all_words, n_loop_removed = self._filter_hallucination_loops(all_words)
            if n_loop_removed > 0:
                raw_text = " ".join(w.text for w in all_words)
            else:
                raw_text = " ".join(all_texts) if all_texts else " ".join(w.text for w in all_words)

            words = all_words
            info = SimpleNamespace(
                language=detected_lang or "en",
                language_probability=detected_lang_prob,
                duration=total_dur,
            )
        else:
            # ── Invocazione faster-whisper (percorso standard) ─────────────
            segments_generator, info = model.transcribe(
                str(vocals_path),
                language=self.cfg.language,
                initial_prompt=self.cfg.initial_prompt,
                word_timestamps=True,           # OBBLIGATORIO per l'allineatore
                beam_size=self.cfg.beam_size,
                temperature=self.cfg.temperature,
                condition_on_previous_text=self.cfg.condition_on_previous_text,
                # ── Filtri qualità segmento ────────────────────────────────
                no_speech_threshold=self.cfg.no_speech_threshold,
                log_prob_threshold=self.cfg.log_prob_threshold,
                compression_ratio_threshold=self.cfg.compression_ratio_threshold,
                # ── VAD ───────────────────────────────────────────────────
                vad_filter=self.cfg.vad_filter,
                vad_parameters={
                    "min_silence_duration_ms": self.cfg.vad_min_silence_ms,
                    "speech_pad_ms":           self.cfg.vad_speech_pad_ms,
                },
            )

            # ── Consumo del generator ──────────────────────────────────────
            words, raw_text = self._consume_segments(segments_generator)

        # ── Controllo Fallback VAD automatico ──────────────────────────────
        # Se il VAD era attivo, la canzone dura più di 120 secondi e Whisper
        # ha rilevato meno di 60 parole, è estremamente probabile che il VAD
        # abbia filtrato erroneamente il cantato (es. voce rock/distorta).
        # In tal caso, rieseguiamo la trascrizione disabilitando il VAD.
        if self.cfg.vad_filter and info.duration > 120.0 and len(words) < 60:
            logger.warning(
                "⚠ Rilevate solo %d parole su %.1fs di audio con VAD attivo. "
                "Possibile falso positivo del Voice Activity Detection su voce graffiata/distorta. "
                "Eseguo il fallback automatico rieseguendo la trascrizione a VAD disattivato (no-vad)...",
                len(words),
                info.duration,
            )
            # Rieseguiamo senza VAD
            segments_generator, info = model.transcribe(
                str(vocals_path),
                language=self.cfg.language,
                initial_prompt=self.cfg.initial_prompt,
                word_timestamps=True,
                beam_size=self.cfg.beam_size,
                temperature=self.cfg.temperature,
                condition_on_previous_text=self.cfg.condition_on_previous_text,
                no_speech_threshold=self.cfg.no_speech_threshold,
                log_prob_threshold=self.cfg.log_prob_threshold,
                compression_ratio_threshold=self.cfg.compression_ratio_threshold,
                vad_filter=False,
            )
            words, raw_text = self._consume_segments(segments_generator)

        return words, raw_text, info

    def clear_model(self) -> None:
        """
        Libera il modello dalla RAM.

        faster-whisper non espone un metodo di cleanup esplicito, quindi
        cancelliamo il riferimento e invochiamo il garbage collector.
        Il modello da ~1.5 GB (int8) viene rilasciato quasi istantaneamente.
        """
        if self._model is not None:
            if self.cfg.device == "mlx":
                self._model.close()
            del self._model
            self._model = None
            gc.collect()
            logger.info("Modello Whisper scaricato dalla RAM.")

    @property
    def is_model_loaded(self) -> bool:
        """True se il modello è già caricato in memoria."""
        return self._model is not None

    # ── Lazy loading ───────────────────────────────────────────────────────

    def _get_model(self):
        """
        Restituisce il modello faster-whisper, caricandolo se necessario.
        Thread-safe per utilizzo singolo (non condiviso tra thread).
        """
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        """
        Carica WhisperModel con la configurazione hardware AMD/CPU.

        Il modello large-v3-turbo in int8 occupa ~1.5 GB RAM e richiede
        ~30–60 secondi di caricamento a freddo su CPU (il file da disco
        viene letto, quantizzato e allocato in CTranslate2).
        Al secondo accesso (hot) il SO tiene il file in page cache → ~5s.

        Returns:
            Istanza di faster_whisper.WhisperModel pronta per l'inferenza.

        Raises:
            RuntimeError: Se faster-whisper non è installato o il download
                          del modello fallisce.
        """
        if self.cfg.device == "mlx":
            from .mlx_adapter import MetalWhisper

            return MetalWhisper(self.cfg.download_root)
        try:
            import faster_whisper.audio as _fw_audio  # type: ignore[import]
            import faster_whisper.transcribe as _fw_transcribe  # type: ignore[import]
            from faster_whisper import WhisperModel  # type: ignore[import]

            if not getattr(_fw_audio, "_ghepensai_patched", False):
                _orig_decode = _fw_audio.decode_audio

                def _safe_decode_audio(input_file, sampling_rate: int = 16000, split_stereo: bool = False):
                    try:
                        return _orig_decode(input_file, sampling_rate=sampling_rate, split_stereo=split_stereo)
                    except TypeError:
                        import librosa
                        y, _ = librosa.load(str(input_file), sr=sampling_rate, mono=not split_stereo)
                        return y.astype("float32")

                _fw_audio.decode_audio = _safe_decode_audio
                _fw_transcribe.decode_audio = _safe_decode_audio
                _fw_audio._ghepensai_patched = True
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper non installato. "
                "Esegui: pip install faster-whisper"
            ) from exc

        logger.info(
            "Caricamento modello Whisper '%s' [%s/%s]  cpu_threads=%d  "
            "download_root=%s ...",
            self.cfg.model_name,
            self.cfg.device,
            self.cfg.compute_type,
            self.cfg.cpu_threads,
            self.cfg.download_root,
        )
        t0 = time.perf_counter()

        from ghepensai.download_progress import (
            ensure_hf_windows_symlink_safety,
            progress_sink,
            whisper_snapshot,
        )

        ensure_hf_windows_symlink_safety()

        model_source = self.cfg.model_size
        if progress_sink.get() is not None and not Path(model_source).is_dir():
            model_source = whisper_snapshot(model_source, self.cfg.download_root)
        model = WhisperModel(
            model_source,
            device=self.cfg.device,
            compute_type=self.cfg.compute_type,
            cpu_threads=self.cfg.cpu_threads,
            num_workers=self.cfg.num_workers,
            download_root=self.cfg.download_root,
        )

        elapsed = time.perf_counter() - t0
        logger.info("✓ Modello Whisper caricato in %.1fs", elapsed)
        return model

    # ── Consumo del generator di segmenti ─────────────────────────────────

    def _consume_segments(
        self,
        segments_generator,
    ) -> tuple[list[WordEvent], str]:
        """
        Consuma il generator di segmenti faster-whisper raccogliendo
        tutti i WordEvent, filtrando eventuali loop di allucinazione su
        assoli strumentali e ricostruendo il testo grezzo.
        """
        words:          list[WordEvent] = []
        text_segments:  list[str]       = []
        n_segments      = 0
        n_filtered      = 0
        pending = 0

        for segment in segments_generator:
            n_segments += 1
            seg_text = segment.text.strip()

            logger.debug(
                "  Segmento %d  [%.2f–%.2f]  '%s'",
                n_segments,
                segment.start,
                segment.end,
                seg_text[:60] + ("…" if len(seg_text) > 60 else ""),
            )

            if not seg_text:
                continue

            text_segments.append(seg_text)

            # ── Raccolta WordEvent ────────────────────────────────────────
            if segment.words:
                for word in segment.words:
                    cleaned = self._clean_word_text(word.word)
                    if not cleaned:
                        continue   # parola vuota dopo pulizia

                    prob = round(float(word.probability), 4)

                    # Filtro probabilità minima: parole "fantasma"
                    # (rumore di fondo interpretato come fonema)
                    if prob < self.cfg.min_word_probability:
                        n_filtered += 1
                        logger.debug(
                            "    Parola filtrata (p=%.3f < %.3f): '%s'",
                            prob,
                            self.cfg.min_word_probability,
                            cleaned,
                        )
                        continue

                    # Validazione timestamp: end > start
                    w_start = round(float(word.start), 4)
                    w_end   = round(float(word.end),   4)
                    if w_end <= w_start:
                        # Durata provvisoria finché non arriva il successivo tempo valido.
                        if pending and words[-1].start_time != w_start:
                            pending = 0
                        pending += 1
                        w_end = round(w_start + 0.05, 4)
                    elif pending:
                        # Whisper può assegnare lo stesso attacco a più parole.
                        # Riserva fino a 50 ms a ciascuna senza spostare la fine del gruppo.
                        if words[-1].start_time == w_start:
                            step = min(0.05, (w_end - w_start) / (pending + 1))
                            if step >= 0.0001:
                                for i, prev in enumerate(words[-pending:]):
                                    prev.start_time = round(w_start + i * step, 4)
                                    prev.end_time = round(w_start + (i + 1) * step, 4)
                                w_start = words[-1].end_time
                        pending = 0

                    words.append(WordEvent(
                        start_time=w_start,
                        end_time=w_end,
                        text=cleaned,
                        probability=prob,
                    ))

        if n_filtered > 0:
            logger.info(
                "Parole filtrate per bassa probabilità (< %.2f): %d",
                self.cfg.min_word_probability,
                n_filtered,
            )

        # Filtro anti-loop allucinazioni (es. "Firstborn unicorns" x50 su assolo strumentale)
        words, n_loop_removed = self._filter_hallucination_loops(words)
        if n_loop_removed > 0:
            logger.warning(
                "⚠ Rimosse %d parole duplicate da loop di allucinazione strumentale.",
                n_loop_removed,
            )
            raw_text = " ".join(w.text for w in words)
        else:
            raw_text = " ".join(text_segments)

        logger.debug(
            "Segmenti processati: %d  Parole raccolte: %d",
            n_segments,
            len(words),
        )

        return words, raw_text

    @staticmethod
    def _filter_hallucination_loops(
        words: list[WordEvent],
        max_consecutive_repeats: int = 6,
    ) -> tuple[list[WordEvent], int]:
        """
        Rileva e rimuove i loop di allucinazione tipici di Whisper durante gli
        assoli di chitarra/outro (es. la stessa frase di 1–4 parole ripetuta
        più di `max_consecutive_repeats` volte consecutive).
        """
        if len(words) < 6:
            return words, 0

        kept: list[WordEvent] = []
        removed = 0
        i = 0
        n = len(words)

        while i < n:
            loop_found = False
            # Controlla pattern di lunghezza k = 1, 2, 3, 4 parole
            for k in (2, 3, 4, 1):
                min_reps_needed = 3 if k == 1 else (max_consecutive_repeats + 1)
                if i + k * min_reps_needed > n:
                    continue
                pattern = tuple(w.text.lower().strip(".,!?") for w in words[i : i + k])
                # Evita di filtrare singoli monosillabi brevi in test sintetici se k==1
                if k == 1 and len(pattern[0]) <= 2:
                    continue
                reps = 1
                pos = i + k
                while pos + k <= n:
                    candidate = tuple(w.text.lower().strip(".,!?") for w in words[pos : pos + k])
                    if candidate == pattern:
                        reps += 1
                        pos += k
                    else:
                        break
                if reps > max_consecutive_repeats:
                    # Conserva fino a 4 occorrenze legittime (o max_consecutive_repeats se minore)
                    keep_count = min(4, max_consecutive_repeats) * k
                    kept.extend(words[i : i + keep_count])
                    removed += (reps * k) - keep_count
                    i = pos
                    loop_found = True
                    break
                # Caso particolare: stessa parola ripetuta >= 3 volte di seguito con
                # pause lunghe (> 2.5s) tra una e l'altra (classica allucinazione su fade-out/outro)
                if k == 1 and reps >= 3:
                    gaps = [
                        words[i + r].start_time - words[i + r - 1].end_time
                        for r in range(1, reps)
                    ]
                    if all(g >= 2.2 for g in gaps):
                        removed += reps
                        i = pos
                        loop_found = True
                        break
            if not loop_found:
                kept.append(words[i])
                i += 1

        return kept, removed

    # ── Pulizia testo ──────────────────────────────────────────────────────

    @staticmethod
    def _clean_word_text(raw: str) -> str:
        """
        Normalizza il testo grezzo di una parola restituita da Whisper.
        """
        if not raw:
            return ""

        # 1. Strip spazi e caratteri di controllo
        cleaned = raw.strip()

        # 2. Rimuovi caratteri di controllo Unicode non stampabili
        cleaned = "".join(
            ch for ch in cleaned
            if ch.isprintable() or ch == "'"
        )

        # 3. Normalizzazione trattini multipli → trattino singolo
        cleaned = re.sub(r"-{2,}", "-", cleaned)

        # 3b. Limita lettere ripetute patologicamente (es. "meeeeeeeee..." su note tenute -> "mee")
        cleaned = re.sub(r"([A-Za-zÀ-ÿ])\1{3,}", r"\1\1", cleaned)

        # 4. Scarta stringhe che sono solo punteggiatura o simboli
        if cleaned and not any(ch.isalpha() or ch.isdigit() for ch in cleaned):
            return ""

        return cleaned


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def transcribe_vocals(
    vocals_path: str | Path,
    initial_prompt: Optional[str] = None,
    language: Optional[str] = None,
    vad_filter: bool = True,
    min_word_probability: float = 0.10,
    condition_on_previous_text: bool = False,
    dialect_glossary: Optional[str] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Transcript:
    """
    Entry point semplificato per la trascrizione vocale (v3.0).

    Nota v3.0: `language=None` abilita l'auto-rilevamento reale multilingua senza
    forzare l'italiano o il prompt milanese su brani in altre lingue.
    `condition_on_previous_text=False` di default previene i loop autoregressivi.
    """
    cfg = TranscriptConfig(
        language=language,
        initial_prompt=initial_prompt,
        dialect_glossary=dialect_glossary,
        vad_filter=vad_filter,
        min_word_probability=min_word_probability,
        condition_on_previous_text=condition_on_previous_text,
    )

    transcriber = WhisperTranscriber(cfg)
    try:
        return transcriber.transcribe(vocals_path, cancel_check=cancel_check)
    finally:
        transcriber.clear_model()

