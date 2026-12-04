"""
GhePensAI Studio v3.0 — Sequential Pipeline Job Runner
======================================================
Esegue i job di analisi audio con **un solo worker (`max_workers=1`)** e
fasi **strettamente sequenziali** liberando RAM/VRAM fra una fase e l'altra:
  1. Separazione 2-stem (Mel-Band RoFormer Studio / Kim_Vocal_2 ONNX Portable)
  2. Beat & Downbeat Tracking (Beat This!)
  3. Riconoscimento Neurale Accordi BTC 170+ (con Top-3 candidati)
  4. Trascrizione Cantato Multilingua (Qwen3-ASR + ForcedAligner, 100% offline default)
  5. Allineamento Sillabico + Struttura + Esportazione MD/PDF/ChordPro + Project JSON
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from ghepensai import config
from ghepensai.hardware import HardwareBackendManager
from ghepensai.model_manager import ModelManager
from ghepensai.models import SongProject
from ghepensai.server.store import ProjectStore

logger = logging.getLogger(__name__)


@dataclass
class JobStatus:
    job_id: str
    kind: str  # "analyze" | "model_download"
    status: str = "queued"  # queued | running | completed | failed
    phase: str = "init"
    progress: float = 0.0
    message: str = "In coda..."
    started_at: float = field(default_factory=time.perf_counter)
    elapsed_sec: float = 0.0
    logs: list[str] = field(default_factory=list)
    project_id: Optional[str] = None
    model_id: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        elapsed = (
            self.elapsed_sec
            if self.status in ("completed", "failed")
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
            "model_id": self.model_id,
            "error": self.error,
        }


class PipelineJobManager:
    """Orchestratore thread-safe a singolo worker per analisi audio e download modelli."""

    def __init__(
        self,
        store: Optional[ProjectStore] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.store = store or ProjectStore()
        self.model_manager = model_manager or ModelManager()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ghepensai_job")
        self._dl_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ghepensai_dl")
        self._jobs: dict[str, JobStatus] = {}
        self._lock = threading.Lock()

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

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
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if status is not None:
                job.status = status
            if phase is not None:
                job.phase = phase
            if progress is not None:
                job.progress = progress
            if message is not None:
                job.message = message
            if log_line is not None:
                ts = datetime.now().strftime("%H:%M:%S")
                job.logs.append(f"[{ts}] {log_line}")
            if project_id is not None:
                job.project_id = project_id
            if error is not None:
                job.error = error
            if job.status in ("completed", "failed"):
                job.elapsed_sec = round(time.perf_counter() - job.started_at, 1)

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
        use_lrclib: bool = False,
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

        self._executor.submit(
            self._run_analysis_pipeline,
            job_id=job_id,
            project_id=pid,
            audio_path=Path(audio_path),
            title=title,
            language=language,
            tier=tier,
            chord_vocab_mode=chord_vocab_mode,
            snap_tolerance_ms=snap_tolerance_ms,
            custom_lyrics=custom_lyrics,
            use_lrclib=use_lrclib,
        )
        return job_id

    def submit_model_download(self, model_id: str) -> str:
        # Verifica validità prima di accodare
        spec = self.model_manager.get_spec(model_id)
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = JobStatus(
                job_id=job_id,
                kind="model_download",
                status="queued",
                phase="download",
                progress=0.05,
                message=f"Download {spec.display_name} in coda...",
                model_id=model_id,
            )

        def _worker() -> None:
            try:
                self._update(
                    job_id,
                    status="running",
                    progress=0.2,
                    message=f"Download {spec.display_name} (~{spec.size_mb_approx} MB)...",
                    log_line=f"Avvio download modello '{spec.display_name}' ({spec.source})",
                )
                out_path = self.model_manager.download_model(model_id)
                self._update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message=f"✓ {spec.display_name} pronto in locale!",
                    log_line=f"Download completato: {out_path}",
                )
            except Exception as exc:
                logger.exception("Download modello %s fallito:", model_id)
                self._update(
                    job_id,
                    status="failed",
                    message=f"Errore download: {exc}",
                    log_line=f"ERRORE: {exc}",
                    error=str(exc),
                )

        self._dl_executor.submit(_worker)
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
        use_lrclib: bool,
    ) -> None:
        t_start = time.perf_counter()
        resolved_tier = HardwareBackendManager.resolve_tier(tier)

        try:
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
            separated = SmartAudioSeparator().separate_for_songbook(audio_info, tier=resolved_tier)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                phase="beats",
                progress=0.28,
                message="Fase 2/5 — Analisi BPM & Downbeat (Beat This!)...",
                log_line=f"✓ Separazione 2-stem completata in {time.perf_counter() - t0:.1f}s (durata audio: {audio_info.duration_seconds:.1f}s)",
            )

            # ── FASE 2: Beat This! (BPM + Downbeat) ───────────────────────
            from ghepensai.chord_detector.bpm import BPMAnalyzer

            t0 = time.perf_counter()
            bpm_result = BPMAnalyzer().analyze(separated)
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                phase="chords",
                progress=0.45,
                message="Fase 3/5 — Riconoscimento Neurale Accordi (BTC Transformer 170+)...",
                log_line=f"✓ Beat This!: {bpm_result.bpm:.1f} BPM, {len(bpm_result.downbeat_times)} battute ({time.perf_counter() - t0:.1f}s)",
            )

            # ── FASE 3: Neural BTC Transformer Chord Recognition ──────────
            from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer

            t0 = time.perf_counter()
            frame_embeddings = None
            frame_times = None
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

            self._update(
                job_id,
                phase="lyrics",
                progress=0.62,
                message="Fase 4/5 — Trascrizione Cantato & Allineamento Sillabico (Qwen3-ASR)...",
                log_line=f"✓ Accordi BTC: {len(chord_timeline.events)} eventi, tonalità {chord_timeline.estimated_key or '?'} ({time.perf_counter() - t0:.1f}s)",
            )

            # ── FASE 4: Local Multilingual Singing ASR & Forced Alignment ─
            from ghepensai.transcriber.qwen_asr_adapter import transcribe_hybrid

            t0 = time.perf_counter()
            transcript = transcribe_hybrid(
                vocals_path=separated.vocals_path,
                source_audio_path=audio_path,
                duration_seconds=audio_info.duration_seconds,
                language=language,
                enable_lrclib=use_lrclib,
                custom_lyrics=custom_lyrics,
                tier=resolved_tier,
            )
            HardwareBackendManager.clear_memory()
            self._update(
                job_id,
                phase="structure",
                progress=0.88,
                message="Fase 5/5 — Allineamento Sillabe, Struttura & Esportazione...",
                log_line=(
                    f"✓ Testo ({transcript.lyrics_source.upper()}, lingua={transcript.language.upper()}): "
                    f"{len(transcript.words)} parole ({time.perf_counter() - t0:.1f}s)"
                ),
            )

            # ── FASE 5: Alignment + Structure + Render + Persist Project ──
            from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner
            from ghepensai.aggregator.chordpro_renderer import ChordProRenderer
            from ghepensai.aggregator.pdf_renderer import PDFRenderer
            from ghepensai.aggregator.renderer import MarkdownRenderer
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

            project = SongProject(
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

            # Esportazioni pronte in output/
            safe_stem = "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in title).strip() or project_id
            out_dir = config.OUTPUT_DIR
            MarkdownRenderer().save(song_sheet, out_dir / f"{safe_stem}.md")
            PDFRenderer().render(song_sheet, out_dir / f"{safe_stem}.pdf")
            ChordProRenderer().save(song_sheet, out_dir / f"{safe_stem}.cho")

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
