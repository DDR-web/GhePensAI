"""
GhePensAI Studio v3.0 — Sequential Pipeline Job Runner
======================================================
Esegue i job di analisi audio con **un solo worker (`max_workers=1`)** e
fasi **strettamente sequenziali** liberando RAM/VRAM fra una fase e l'altra:
  1. Separazione 2-stem (Mel-Band RoFormer Studio / Kim_Vocal_2 ONNX Portable)
  2. Beat & Downbeat Tracking (Beat This!)
  3. Riconoscimento Neurale Accordi BTC 170+ (con Top-3 candidati)
  4. Trascrizione Cantato Multilingua (Whisper di default, Qwen3-ASR opzionale)
  5. Allineamento Sillabico + Struttura + Esportazione MD/PDF/ChordPro + Project JSON
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ghepensai import config
from ghepensai.download_progress import progress_sink
from ghepensai.hardware import HardwareBackendManager
from ghepensai.model_manager import ModelManager
from ghepensai.models import MixerSession, SongProject
from ghepensai.server.store import MixerStore, ProjectStore

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Sollevata quando l'utente annulla volontariamente un job in esecuzione."""


@dataclass
class JobStatus:
    job_id: str
    kind: str  # "score_transcribe" | "analyze" | "model_download" | "mixer_separate" | "mixer_dereverb"
    status: str = "queued"  # queued | running | completed | failed | cancelled
    phase: str = "init"
    progress: float = 0.0
    message: str = "In coda..."
    started_at: float = field(default_factory=time.perf_counter)
    elapsed_sec: float = 0.0
    logs: list[str] = field(default_factory=list)
    project_id: Optional[str] = None
    session_id: Optional[str] = None
    model_id: Optional[str] = None
    error: Optional[str] = None
    cancel_requested: bool = False
    download: dict | None = None

    def to_dict(self) -> dict:
        elapsed = (
            self.elapsed_sec
            if self.status in ("completed", "failed", "cancelled")
            else round(time.perf_counter() - self.started_at, 1)
        )
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "phase": self.phase,
            "progress": round(self.progress, 3),
            "message": self.message,
            "elapsed_sec": elapsed,
            "logs": self.logs[-120:],
            "project_id": self.project_id,
            "session_id": self.session_id,
            "model_id": self.model_id,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "download": self.download,
        }


class PipelineJobManager:
    """Orchestratore thread-safe a singolo worker per analisi audio, mixer 6-stem e download modelli."""

    def __init__(
        self,
        store: Optional[ProjectStore] = None,
        model_manager: Optional[ModelManager] = None,
        mixer_store: Optional[MixerStore] = None,
    ) -> None:
        self.store = store or ProjectStore()
        self.mixer_store = mixer_store or MixerStore()
        self.model_manager = model_manager or ModelManager()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ghepensai_job")
        self._dl_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ghepensai_dl")
        self._jobs: dict[str, JobStatus] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._edits = set()

    def submit_edit(self, operation, cancel):
        """Condivide il worker audio. La risposta HTTP attende il risultato."""
        with self._lock:
            self._edits.add(cancel)
            future = self._executor.submit(operation, cancel)

        def finished(_):
            with self._lock:
                self._edits.discard(cancel)

        future.add_done_callback(finished)
        return future

    def _run_with_download_progress(self, job_id, work, /, *args, **kwargs):
        def publish(state):
            with self._lock:
                self._jobs[job_id].download = state

        token = progress_sink.set(publish)
        try:
            return work(*args, **kwargs)
        finally:
            progress_sink.reset(token)

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            return bool(ev is not None and ev.is_set())

    def _check_cancelled(self, job_id: str) -> None:
        if self.is_cancelled(job_id):
            raise JobCancelledError("Generazione annullata dall'utente.")

    def cancel_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("completed", "failed", "cancelled"):
                return job.to_dict()

            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()

            fut = self._futures.get(job_id)
            cancelled_before_start = bool(fut is not None and fut.cancel())
            job.cancel_requested = True
            ts = datetime.now().strftime("%H:%M:%S")

            if cancelled_before_start or job.status == "queued":
                job.status = "cancelled"
                job.phase = "cancelled"
                job.message = "Generazione annullata."
                job.elapsed_sec = round(time.perf_counter() - job.started_at, 1)
                job.logs.append(f"[{ts}] ⛔ Elaborazione annullata prima dell'avvio.")
            else:
                job.message = "Annullamento in corso..."
                job.logs.append(
                    f"[{ts}] ⛔ Annullamento richiesto dall'utente: arresto al termine dello step corrente..."
                )
            return job.to_dict()

    def has_active_jobs(self) -> bool:
        with self._lock:
            return bool(self._edits) or any(j.status in ("queued", "running") for j in self._jobs.values())

    def shutdown(self) -> None:
        with self._lock:
            for cancel in self._edits:
                cancel.set()
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        try:
            self._dl_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _update(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        log_line: Optional[str] = None,
        project_id: Optional[str] = None,
        session_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.status == "cancelled" and status != "cancelled":
                return
            if status is not None:
                job.status = status
            if phase is not None:
                job.phase = phase
            if progress is not None:
                job.progress = progress
            if message is not None:
                if not (job.cancel_requested and status is None):
                    job.message = message
            if log_line is not None:
                ts = datetime.now().strftime("%H:%M:%S")
                job.logs.append(f"[{ts}] {log_line}")
            if project_id is not None:
                job.project_id = project_id
            if session_id is not None:
                job.session_id = session_id
            if error is not None:
                job.error = error
            if job.status in ("completed", "failed", "cancelled"):
                job.elapsed_sec = round(time.perf_counter() - job.started_at, 1)

    def submit_score(
        self, score_id: str, path: Path, title: str, source: str, tier: str, stage: Path,
        rhythm_path: Path | None = None, neural_beats: bool = True,
        mix_path: Path | None = None,
    ) -> str:
        import shutil
        from ghepensai.server.scores import run_bass

        job = JobStatus(job_id=score_id, kind="score_transcribe", message="Basso in coda…")
        cancel = threading.Event()

        def report(phase: str, progress: float, message: str) -> None:
            self._check_cancelled(score_id)
            previous = self.get_job(score_id)
            self._update(
                score_id, phase=phase, progress=progress, message=message,
                log_line=message if previous and previous["phase"] != phase else None,
            )

        def worker() -> None:
            try:
                self._check_cancelled(score_id)
                self._update(score_id, status="running")
                if source == "mix":
                    plan = self.model_manager.plan("mix", tier, False, "whisper")
                    for model in plan["models"]:
                        if not model["downloaded"]:
                            report("download", .03, f"Download {model['display_name']}…")
                            self.model_manager.download_model(model["id"])
                            self._check_cancelled(score_id)
                run_bass(
                    path, title, source, tier, stage, score_id,
                    lambda: self._check_cancelled(score_id), report, rhythm_path, neural_beats, mix_path,
                )
                # Non accettare un annullamento tra la pubblicazione e lo stato finale.
                with self._lock:
                    if cancel.is_set():
                        raise JobCancelledError()
                    stage.rename(stage.parent / score_id)
                    job.status, job.phase, job.progress = "completed", "done", 1.0
                    job.message = "Trascrizione completata"
                    job.elapsed_sec = round(time.perf_counter() - job.started_at, 1)
            except Exception as exc:
                if cancel.is_set() or isinstance(exc, JobCancelledError):
                    self._update(score_id, status="cancelled", phase="cancelled",
                                 message="Trascrizione annullata.")
                else:
                    logger.exception("Trascrizione basso fallita")
                    self._update(score_id, status="failed", phase="error",
                                 message=f"Trascrizione fallita: {exc}", error=str(exc))

        with self._lock:
            self._jobs[score_id] = job
            self._cancel_events[score_id] = cancel
            future = self._executor.submit(self._run_with_download_progress, score_id, worker)
            self._futures[score_id] = future
        future.add_done_callback(lambda _: shutil.rmtree(stage, ignore_errors=True))
        return score_id

    def submit_analysis(
        self,
        *,
        audio_path: Path,
        title: str,
        language: Optional[str] = None,
        tier: Optional[str] = None,
        chord_vocab_mode: str = "full",
        snap_tolerance_ms: int = config.SNAP_TOLERANCE_MS,
        custom_lyrics: Optional[str] = None,
        dialect_glossary: Optional[str] = None,
        use_lrclib: bool = False,
        asr_engine: Optional[str] = None,
        neural_beats: bool = True,
        project_id: Optional[str] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        pid = project_id or uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = JobStatus(
                job_id=job_id,
                kind="analyze",
                status="queued",
                phase="init",
                progress=0.0,
                message="Analisi in coda...",
                project_id=pid,
            )
            self._cancel_events[job_id] = threading.Event()

        fut = self._executor.submit(
            self._run_with_download_progress, job_id, self._run_analysis_pipeline,
            job_id=job_id,
            project_id=pid,
            audio_path=Path(audio_path),
            title=title,
            language=language,
            tier=tier,
            chord_vocab_mode=chord_vocab_mode,
            snap_tolerance_ms=snap_tolerance_ms,
            custom_lyrics=custom_lyrics,
            dialect_glossary=dialect_glossary,
            use_lrclib=use_lrclib,
            asr_engine=asr_engine,
            neural_beats=neural_beats,
        )
        with self._lock:
            self._futures[job_id] = fut
        return job_id

    def model_downloads(self) -> list[dict]:
        """Restituisce solo i trasferimenti ancora attivi in ordine di richiesta."""
        with self._lock:
            return [
                job.to_dict() for job in self._jobs.values()
                if job.kind == "model_download" and job.status in ("queued", "running")
            ]

    def submit_model_download(self, model_id: str) -> str:
        # Verifica validità prima di accodare
        spec = self.model_manager.get_spec(model_id)
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            for job in self._jobs.values():
                if job.model_id == model_id and job.status in ("queued", "running"):
                    return job.job_id
            self._jobs[job_id] = JobStatus(
                job_id=job_id,
                kind="model_download",
                status="queued",
                phase="download",
                progress=0.05,
                message=f"Download {spec.display_name} in coda...",
                model_id=model_id,
            )
            self._cancel_events[job_id] = threading.Event()

        def _worker() -> None:
            try:
                self._update(
                    job_id,
                    status="running",
                    progress=0.2,
                    message=f"Download {spec.display_name} (~{spec.size_mb_approx} MB)...",
                    log_line=f"Avvio download modello '{spec.display_name}' ({spec.source})",
                )
                self._check_cancelled(job_id)
                out_path = self.model_manager.download_model(model_id)
                self._check_cancelled(job_id)
                if not self.model_manager.is_model_downloaded(model_id):
                    raise RuntimeError(f"{spec.display_name}: cache incompleta. Riprova il download.")
                self._update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message=f"✓ {spec.display_name} pronto in locale!",
                    log_line=f"Download completato: {out_path}",
                )
            except JobCancelledError:
                self._update(job_id, status="cancelled", message="Download annullato.")
            except Exception as exc:
                logger.exception("Download modello %s fallito:", model_id)
                self._update(
                    job_id,
                    status="failed",
                    message=f"Errore download: {exc}",
                    log_line=f"ERRORE: {exc}",
                    error=str(exc),
                )

        fut = self._dl_executor.submit(self._run_with_download_progress, job_id, _worker)
        with self._lock:
            self._futures[job_id] = fut
        return job_id

    def _run_analysis_pipeline(
        self,
        *,
        job_id: str,
        project_id: str,
        audio_path: Path,
        title: str,
        language: Optional[str],
        tier: Optional[str],
        chord_vocab_mode: str,
        snap_tolerance_ms: int,
        custom_lyrics: Optional[str],
        dialect_glossary: Optional[str] = None,
        use_lrclib: bool = False,
        asr_engine: Optional[str] = None,
        neural_beats: bool = True,
    ) -> None:
        t_start = time.perf_counter()
        resolved_tier = HardwareBackendManager.resolve_tier(tier)

        try:
            self._check_cancelled(job_id)
            self._update(
                job_id,
                status="running",
                phase="separation",
                progress=0.05,
                message="Fase 1/5 — Caricamento audio e separazione 2-stem AI...",
                log_line=f"Avvio GhePensAI {config.VERSION} [Tier={resolved_tier.value.upper()}] su {audio_path.name}",
            )

            # ── FASE 1: Load Audio + Smart 2-Stem Separation ──────────────
            from ghepensai.separator.audio_io import load_audio
            from ghepensai.separator.roformer_adapter import SmartAudioSeparator

            t0 = time.perf_counter()
            audio_info = load_audio(audio_path)
            self._check_cancelled(job_id)
            separated = SmartAudioSeparator().separate_for_songbook(audio_info, tier=resolved_tier)
            sep_engine = "Mel-Band RoFormer / MDX" if "stems_v3" in str(separated.vocals_path) else "HTDemucs fallback"
            HardwareBackendManager.clear_memory()
            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="beats",
                progress=0.28,
                message="Fase 2/5 — Analisi del ritmo e delle battute...",
                log_line=f"✓ Separazione 2-stem ({sep_engine}) completata in {time.perf_counter() - t0:.1f}s (durata audio: {audio_info.duration_seconds:.1f}s)",
            )

            # ── FASE 2: Beat This! (BPM + Downbeat) ───────────────────────
            from ghepensai.chord_detector.bpm import BPMAnalyzer

            t0 = time.perf_counter()
            bpm_result = BPMAnalyzer(use_beat_this=None if neural_beats else False).analyze(separated)
            HardwareBackendManager.clear_memory()
            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="chords",
                progress=0.45,
                message="Fase 3/5 — Riconoscimento Neurale Accordi (BTC Transformer 170+)...",
                log_line=f"✓ Ritmo: {bpm_result.bpm:.1f} BPM, {len(bpm_result.downbeat_times)} battute ({time.perf_counter() - t0:.1f}s)",
            )

            # ── FASE 3: Neural BTC Transformer Chord Recognition ──────────
            from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer

            t0 = time.perf_counter()
            frame_embeddings = None
            frame_times = None
            chord_engine = "Neural BTC (170+)"
            btc_rec = NeuralBTCChordRecognizer()
            try:
                btc_out = btc_rec.recognize_audio(
                    separated.accompaniment_path,
                    bpm=bpm_result.bpm,
                    beat_times=bpm_result.beat_times,
                    downbeat_times=bpm_result.downbeat_times,
                    vocab_mode=chord_vocab_mode,
                    snap_tolerance_ms=snap_tolerance_ms,
                )
                chord_timeline = btc_out.timeline
                frame_embeddings = btc_out.frame_embeddings
                frame_times = btc_out.frame_times
            except Exception as btc_exc:
                chord_engine = "CQT Fallback"
                logger.warning(
                    "Neural BTC non disponibile (%s), fallback al riconoscitore CQT locale.",
                    btc_exc,
                )
                from ghepensai.chord_detector.chroma import ChromaExtractor
                from ghepensai.chord_detector.chord_recognizer import recognize_chords

                chroma_res = ChromaExtractor().extract(separated)
                chord_timeline = recognize_chords(
                    chroma_res,
                    bpm=bpm_result.bpm,
                    beat_times=bpm_result.beat_times,
                    downbeat_times=bpm_result.downbeat_times,
                    vocab_mode=chord_vocab_mode,
                )
            finally:
                btc_rec.clear_model()
                HardwareBackendManager.clear_memory()

            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="lyrics",
                progress=0.62,
                message="Fase 4/5 — Trascrizione Cantato & Allineamento Sillabico...",
                log_line=f"✓ Accordi {chord_engine}: {len(chord_timeline.events)} eventi, tonalità {chord_timeline.estimated_key or '?'} ({time.perf_counter() - t0:.1f}s)",
            )

            # ── FASE 4: Local Multilingual Singing ASR & Forced Alignment ─
            from ghepensai.transcriber.qwen_asr_adapter import transcribe_hybrid

            t0 = time.perf_counter()
            resolved_asr = (asr_engine or config.TRANSCRIBER_ENGINE).strip().lower()
            asr_tier = resolved_tier
            if resolved_asr in ("qwen3-1.7b", "qwen3-0.6b"):
                asr_tier = HardwareBackendManager.resolve_tier(
                    "studio" if resolved_asr == "qwen3-1.7b" else "portable"
                )
                resolved_asr = "qwen3"
            transcript = transcribe_hybrid(
                vocals_path=separated.vocals_path,
                source_audio_path=audio_path,
                duration_seconds=audio_info.duration_seconds,
                language=language,
                enable_lrclib=use_lrclib,
                custom_lyrics=custom_lyrics,
                dialect_glossary=dialect_glossary,
                engine=resolved_asr,
                tier=asr_tier,
                cancel_check=lambda: self.is_cancelled(job_id),
            )
            HardwareBackendManager.clear_memory()
            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="structure",
                progress=0.88,
                message="Fase 5/5 — Allineamento Sillabe & Struttura Canzoniere...",
                log_line=(
                    f"✓ Testo ({transcript.lyrics_source.upper()}, lingua={transcript.language.upper()}): "
                    f"{len(transcript.words)} parole ({time.perf_counter() - t0:.1f}s)"
                ),
            )

            # ── FASE 5: Alignment + Structure + Persist Project (PDF/MD/CHO on-demand) ──
            from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner
            from ghepensai.aggregator.structure import StructureConfig, StructureDetector

            aligner = ChordTextAligner(AlignerConfig(snap_tolerance_ms=snap_tolerance_ms))
            aligned_lines = aligner.align(
                chord_timeline,
                transcript,
                beat_times=list(bpm_result.beat_times),
            )
            song_sheet = StructureDetector(StructureConfig()).detect(
                aligned_lines=aligned_lines,
                chord_timeline=chord_timeline,
                bpm=bpm_result.bpm,
                title=title,
                duration_seconds=audio_info.duration_seconds,
                source_audio=str(audio_path),
                language=transcript.language or (language or "en"),
                frame_embeddings=frame_embeddings,
                frame_times=frame_times,
            )
            self._check_cancelled(job_id)

            project = SongProject(
                snap_tolerance_ms=snap_tolerance_ms,
                project_id=project_id,
                title=title,
                created_at=datetime.now().isoformat(),
                tier_used=resolved_tier.value,
                separated_tracks=separated,
                chord_timeline=chord_timeline,
                transcript=transcript,
                song_sheet=song_sheet,
            )
            self.store.save(project)

            total_elapsed = time.perf_counter() - t_start
            self._update(
                job_id,
                status="completed",
                phase="done",
                progress=1.0,
                message=f"✓ Canzoniere completato in {total_elapsed:.1f}s!",
                log_line=f"🚀 Progetto '{title}' salvato ({project_id}) in {total_elapsed:.1f}s.",
                project_id=project_id,
            )
        except JobCancelledError:
            logger.info("Job analisi %s annullato dall'utente.", job_id)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                status="cancelled",
                phase="cancelled",
                message="Generazione annullata.",
                log_line="⛔ Elaborazione annullata dall'utente e memoria RAM/VRAM liberata.",
            )
        except Exception as exc:
            logger.exception("Errore fatale nella pipeline Studio job %s:", job_id)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                status="failed",
                phase="error",
                message=f"Errore: {exc}",
                log_line=f"✗ ERRORE PIPELINE: {type(exc).__name__}: {exc}",
                error=str(exc),
            )

    # ── FASE 2: Mixer (6-Stem Separation & AI De-Reverb) ──

    def submit_mixer_separation(
        self,
        *,
        audio_path: Path,
        title: str,
        tier: Optional[str] = None,
        auto_dereverb: bool = False,
        preset: str = "raw",
        session_id: Optional[str] = None,
        linked_project_id: Optional[str] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        sid = session_id or uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = JobStatus(
                job_id=job_id,
                kind="mixer_separate",
                status="queued",
                phase="init",
                progress=0.0,
                message="Separazione 6-stem in coda...",
                session_id=sid,
            )
            self._cancel_events[job_id] = threading.Event()

        fut = self._executor.submit(
            self._run_with_download_progress, job_id, self._run_mixer_separation,
            job_id=job_id,
            session_id=sid,
            audio_path=Path(audio_path),
            title=title,
            tier=tier,
            auto_dereverb=auto_dereverb,
            preset=preset,
            linked_project_id=linked_project_id,
        )
        with self._lock:
            self._futures[job_id] = fut
        return job_id

    def _run_mixer_separation(
        self,
        *,
        job_id: str,
        session_id: str,
        audio_path: Path,
        title: str,
        tier: Optional[str],
        auto_dereverb: bool,
        preset: str,
        linked_project_id: Optional[str],
    ) -> None:
        t_start = time.perf_counter()
        resolved_tier = HardwareBackendManager.resolve_tier(tier)

        try:
            self._check_cancelled(job_id)
            self._update(
                job_id,
                status="running",
                phase="load",
                progress=0.08,
                message="Caricamento traccia sala prove...",
                log_line=f"Avvio Mixer [Tier={resolved_tier.value.upper()}] su {audio_path.name}",
            )

            from ghepensai.mixer.engine import build_preset_state
            from ghepensai.separator.audio_io import load_audio
            from ghepensai.separator.roformer_adapter import SmartAudioSeparator

            audio_info = load_audio(audio_path)
            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="separation",
                progress=0.22,
                message="Separazione 6-stem AI (Voce, Chitarra, Basso, Batteria, Tastiere, Altro)...",
                log_line=f"Durata audio: {audio_info.duration_seconds:.1f}s @ {audio_info.sample_rate}Hz",
            )

            sep = SmartAudioSeparator()
            t0 = time.perf_counter()
            stems_map, sep_engine = sep.separate_6stems(audio_info, tier=resolved_tier)
            HardwareBackendManager.clear_memory()
            self._check_cancelled(job_id)
            self._update(
                job_id,
                phase="dereverb" if auto_dereverb else "finalize",
                progress=0.72 if auto_dereverb else 0.90,
                message=(
                    "AI De-Reverb sala prove (asciugatura rimbombo)..."
                    if auto_dereverb
                    else "Salvataggio sessione Mixer..."
                ),
                log_line=f"✓ Separazione 6-stem ({sep_engine}) completata in {time.perf_counter() - t0:.1f}s: {', '.join(stems_map.keys())}",
            )

            dereverbed_map: dict[str, str] = {}
            dereverb_stats: dict[str, float] = {}
            if auto_dereverb:
                derev_dir = self.mixer_store.renders_dir / session_id / "dereverb"
                target_stems = [k for k in ("vocals", "guitar", "drums") if k in stems_map]
                for idx, sname in enumerate(target_stems):
                    self._check_cancelled(job_id)
                    self._update(
                        job_id,
                        progress=0.72 + 0.22 * (idx / max(1, len(target_stems))),
                        message=f"Asciugatura rimbombo AI su '{sname}'...",
                    )
                    dry_path, drv_engine = sep.dereverb_stem(
                        stems_map[sname], output_dir=derev_dir, tier=resolved_tier
                    )
                    dereverbed_map[sname] = str(dry_path)
                    pct = SmartAudioSeparator.measure_dereverb_pct(stems_map[sname], dry_path)
                    dereverb_stats[sname] = pct
                    self._update(
                        job_id,
                        log_line=f"✓ De-Reverb ({drv_engine}) su {sname}: {dry_path.name} (-{pct:.1f}% eco)",
                    )
                HardwareBackendManager.clear_memory()

            self._check_cancelled(job_id)
            initial_preset = "rehearsal_fix" if auto_dereverb and preset == "raw" else preset
            m_state = build_preset_state(initial_preset, available_stems=list(stems_map.keys()))
            if auto_dereverb:
                m_state.room_cleanup = True
                for sname in dereverbed_map:
                    if sname in m_state.channels:
                        m_state.channels[sname].dereverb = True

            session = MixerSession(
                session_id=session_id,
                title=title,
                created_at=datetime.now().isoformat(),
                source_audio=str(audio_path),
                duration_seconds=audio_info.duration_seconds,
                sample_rate=audio_info.sample_rate,
                tier_used=resolved_tier.value,
                separation_engine=sep_engine,
                stems=stems_map,
                dereverbed_stems=dereverbed_map,
                dereverb_stats=dereverb_stats,
                mixer_state=m_state,
                linked_project_id=linked_project_id,
            )
            self.mixer_store.save(session)

            elapsed = time.perf_counter() - t_start
            self._update(
                job_id,
                status="completed",
                phase="done",
                progress=1.0,
                message=f"✓ 6 tracce pronte nel Mixer in {elapsed:.1f}s!",
                log_line=f"🎚️ Sessione Mixer '{title}' salvata ({session_id}) in {elapsed:.1f}s.",
                session_id=session_id,
            )
        except JobCancelledError:
            logger.info("Job Mixer %s annullato dall'utente.", job_id)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                status="cancelled",
                phase="cancelled",
                message="Separazione annullata.",
                log_line="⛔ Separazione Mixer annullata dall'utente e memoria RAM/VRAM liberata.",
            )
        except Exception as exc:
            logger.exception("Errore separazione 6-stem Mixer job %s:", job_id)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                status="failed",
                phase="error",
                message=f"Errore separazione Mixer: {exc}",
                log_line=f"✗ ERRORE MIXER: {type(exc).__name__}: {exc}",
                error=str(exc),
            )

    def submit_mixer_dereverb(
        self,
        *,
        session_id: str,
        stems_to_clean: Optional[list[str]] = None,
        tier: Optional[str] = None,
    ) -> str:
        session = self.mixer_store.get(session_id)
        if session is None:
            raise KeyError(f"Sessione mixer non trovata: {session_id}")

        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = JobStatus(
                job_id=job_id,
                kind="mixer_dereverb",
                status="queued",
                phase="dereverb",
                progress=0.05,
                message="AI De-Reverb sala prove in coda...",
                session_id=session_id,
            )
            self._cancel_events[job_id] = threading.Event()

        def _worker() -> None:
            t_start = time.perf_counter()
            resolved_tier = HardwareBackendManager.resolve_tier(tier or session.tier_used)
            try:
                self._check_cancelled(job_id)
                from ghepensai.separator.roformer_adapter import SmartAudioSeparator

                sep = SmartAudioSeparator()
                derev_dir = self.mixer_store.renders_dir / session_id / "dereverb"
                targets = (
                    [s for s in stems_to_clean if s in session.stems]
                    if stems_to_clean
                    else [s for s in ("vocals", "guitar", "drums", "piano", "other") if s in session.stems]
                )
                if not targets:
                    targets = list(session.stems.keys())

                self._update(
                    job_id,
                    status="running",
                    progress=0.1,
                    message="Asciugatura rimbombo sala prove (AI De-Reverb)...",
                    log_line=f"Avvio De-Reverb AI su {len(targets)} tracce: {', '.join(targets)}",
                )

                updated_derev = dict(session.dereverbed_stems)
                updated_stats = dict(getattr(session, "dereverb_stats", {}) or {})
                for idx, sname in enumerate(targets):
                    self._check_cancelled(job_id)
                    self._update(
                        job_id,
                        progress=0.12 + 0.80 * (idx / max(1, len(targets))),
                        message=f"AI De-Reverb ({idx + 1}/{len(targets)}): {sname}...",
                    )
                    dry_path, engine = sep.dereverb_stem(
                        session.stems[sname], output_dir=derev_dir, tier=resolved_tier
                    )
                    updated_derev[sname] = str(dry_path)
                    pct = SmartAudioSeparator.measure_dereverb_pct(session.stems[sname], dry_path)
                    updated_stats[sname] = pct
                    self._update(
                        job_id,
                        log_line=f"✓ De-Reverb ({engine}) completato su '{sname}' (-{pct:.1f}% eco)",
                    )

                self._check_cancelled(job_id)
                latest = self.mixer_store.get(session_id) or session
                latest.dereverbed_stems = updated_derev
                latest.dereverb_stats = updated_stats
                latest.mixer_state.room_cleanup = True
                for sname in targets:
                    if sname in latest.mixer_state.channels:
                        latest.mixer_state.channels[sname].dereverb = True
                self.mixer_store.save(latest)
                HardwareBackendManager.clear_memory()

                elapsed = time.perf_counter() - t_start
                self._update(
                    job_id,
                    status="completed",
                    phase="done",
                    progress=1.0,
                    message=f"✓ Rimbombo sala prove asciugato in {elapsed:.1f}s!",
                    log_line=f"✨ De-Reverb completato su {len(targets)} tracce in {elapsed:.1f}s.",
                    session_id=session_id,
                )
            except JobCancelledError:
                logger.info("Job De-Reverb %s annullato dall'utente.", job_id)
                HardwareBackendManager.clear_memory()
                self._update(
                    job_id,
                    status="cancelled",
                    phase="cancelled",
                    message="De-Reverb annullato.",
                    log_line="⛔ De-Reverb annullato dall'utente e memoria RAM/VRAM liberata.",
                )
            except Exception as exc:
                logger.exception("Errore De-Reverb Mixer job %s:", job_id)
                HardwareBackendManager.clear_memory()
                self._update(
                    job_id,
                    status="failed",
                    phase="error",
                    message=f"Errore De-Reverb: {exc}",
                    log_line=f"✗ ERRORE DE-REVERB: {exc}",
                    error=str(exc),
                )

        fut = self._executor.submit(self._run_with_download_progress, job_id, _worker)
        with self._lock:
            self._futures[job_id] = fut
        return job_id
