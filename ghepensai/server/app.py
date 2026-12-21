"""
GhePensAI Studio v3.0 — Local FastAPI Backend
=============================================
Espone l'API REST locale per:
  - Telemetria Hardware & Auto-Tier (`/api/system/info`)
  - Local Model Manager (`/api/models`)
  - Analisi Audio & Progress Streaming (`/api/projects/analyze`, `/api/jobs/{job_id}`)
  - Gestione Progetti & Audio Range Streaming 206 (`/api/projects/{id}/audio/{stem}`)
  - Editing Interattivo <10ms degli Accordi Top-3 / Sillaba (`PATCH /api/projects/{id}/chord`)
  - Ri-allineamento Testo <1s & LRCLIB Opt-In (`/realign-lyrics`, `/fetch-lrclib`)
  - Export Dinamico con Notazione IT/EN, Trasposizione e Semplificazione (`/export/{fmt}`)
  - Setlist PDF Compiler (`/api/setlist/compile`)
  - Servizio statico del Frontend React compilato (`frontend/dist`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Literal, Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from ghepensai import config
from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner, apply_chord_edit
from ghepensai.aggregator.chordpro_renderer import ChordProRenderer
from ghepensai.aggregator.pdf_renderer import PDFRenderer
from ghepensai.aggregator.renderer import MarkdownRenderer
from ghepensai.aggregator.setlist_compiler import SetlistCompiler
from ghepensai.aggregator.structure import StructureConfig, StructureDetector
from ghepensai.chord_detector.theory import suggest_capo, transform_song_sheet
from ghepensai.hardware import HardwareBackendManager
from ghepensai.mixer.engine import (
    MIXER_PRESETS,
    build_preset_state,
    export_single_stem,
    export_stems_zip,
    render_mix,
)
from ghepensai.model_manager import ModelManager
from ghepensai.models import MixerState, SongProject
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.montage import register_montage
from ghepensai.server.preferences import register_preferences
from ghepensai.server.scores import register_scores
from ghepensai.server.storage import register_storage
from ghepensai.server.store import MixerStore, ProjectStore
from ghepensai.transcriber.lyrics_fetcher import LyricsFetcher
from ghepensai.transcriber.qwen_asr_adapter import realign_transcript_with_custom_lyrics
from ghepensai.updater import apply_update, check_for_updates, schedule_self_restart

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ChordEditRequest(BaseModel):
    chord_id: str
    new_label: Optional[str] = None
    new_char_position: Optional[int] = None
    delete: bool = False


class RealignLyricsRequest(BaseModel):
    custom_lyrics: str


class FetchLrclibRequest(BaseModel):
    query: Optional[str] = None


class SetlistCompileRequest(BaseModel):
    project_ids: list[str]
    title: str = "Setlist GhePensAI"
    artist_name: Optional[str] = None
    notation: str = "en"
    vocab_mode: str = "full"


class MixerDereverbRequest(BaseModel):
    stems: Optional[list[str]] = None
    tier: Optional[str] = None


class MixerExportRequest(BaseModel):
    mode: Literal["mix", "minus_one", "stems_zip", "single_stem"] = "mix"
    audio_format: str = "mp3"  # "wav" | "mp3" | "flac"
    bitrate: Literal[128, 192, 256, 320] = 320
    exclude_stem: Optional[str] = None
    target_stem: Optional[str] = None
    apply_dsp: bool = True
    mixer_state: Optional[MixerState] = None


class MixerToSongbookRequest(BaseModel):
    title: Optional[str] = None
    language: Optional[str] = None
    tier: Optional[str] = None
    chord_vocab_mode: str = "full"
    snap_tolerance_ms: int = config.SNAP_TOLERANCE_MS
    custom_lyrics: Optional[str] = None
    use_lrclib: bool = False
    asr_engine: Optional[str] = None
    neural_beats: bool = True
    mixer_state: Optional[MixerState] = None


# ---------------------------------------------------------------------------
# Client Lifecycle Manager (Auto-free RAM/VRAM & clean shutdown on tab close)
# ---------------------------------------------------------------------------


class ClientLifecycleManager:
    """
    Traccia le schede browser attive tramite WebSocket live + heartbeat/beacon HTTP:
      - Alla chiusura della finestra/scheda il WebSocket riceve `WebSocketDisconnect`
        in <5ms (impossibile da perdere come `sendBeacon`), libera RAM/VRAM e avvia
        un timer di grazia di `grace_sec` secondi (così F5 annulla l'arresto).
      - Allo scadere a 0 schede attive, chiude gli executor, libera RAM/VRAM, invia
        SIGTERM e attiva un failsafe `os._exit(0)` dopo 2.5s → 0 MB RAM / 0 MB VRAM.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        grace_sec: float = 4.0,
        stale_timeout_sec: float = 90.0,
        startup_orphan_sec: float = 120.0,
        has_active_jobs: Optional[Callable[[], bool]] = None,
        on_pre_shutdown: Optional[Callable[[], None]] = None,
        on_shutdown: Optional[Callable[[], None]] = None,
    ) -> None:
        self.enabled = enabled
        self.grace_sec = max(0.05, float(grace_sec))
        self.stale_timeout_sec = max(10.0, float(stale_timeout_sec))
        self.startup_orphan_sec = max(15.0, float(startup_orphan_sec))
        self._has_active_jobs = has_active_jobs or (lambda: False)
        self._on_pre_shutdown = on_pre_shutdown
        self._on_shutdown = on_shutdown or self._default_shutdown
        self._lock = threading.Lock()
        self._active_clients: dict[str, float] = {}
        self._ws_clients: set[str] = set()
        self._had_client = False
        self._started_at = time.monotonic()
        self._shutdown_timer: Optional[threading.Timer] = None
        self._shutdown_triggered = False

        # Watchdog di sicurezza per crash del browser o lancio orfano (solo runtime reale)
        if self.enabled and on_shutdown is None:
            threading.Thread(
                target=self._stale_watchdog_loop,
                name="ghepensai_lifecycle_watchdog",
                daemon=True,
            ).start()

    @staticmethod
    def _default_shutdown() -> None:
        def _failsafe_hard_exit() -> None:
            time.sleep(2.5)
            os._exit(0)

        threading.Thread(target=_failsafe_hard_exit, daemon=True).start()
        os.kill(os.getpid(), signal.SIGTERM)

    def _active_count_locked(self) -> int:
        return len(self._ws_clients | set(self._active_clients.keys()))

    def _schedule_shutdown_locked(self) -> bool:
        if not self.enabled or self._shutdown_triggered:
            return False
        if self._shutdown_timer is not None:
            self._shutdown_timer.cancel()
        t = threading.Timer(self.grace_sec, self._execute_shutdown_if_empty)
        t.daemon = True
        t.start()
        self._shutdown_timer = t
        return True

    def register_ws(self, client_id: str) -> int:
        cid = (client_id or "default").strip() or "default"
        with self._lock:
            self._ws_clients.add(cid)
            self._active_clients[cid] = time.monotonic()
            self._had_client = True
            if self._shutdown_timer is not None:
                self._shutdown_timer.cancel()
                self._shutdown_timer = None
            return self._active_count_locked()

    def unregister_ws(self, client_id: str) -> tuple[int, bool]:
        cid = (client_id or "default").strip() or "default"
        HardwareBackendManager.clear_memory()
        scheduled = False
        with self._lock:
            self._ws_clients.discard(cid)
            self._active_clients.pop(cid, None)
            remaining = self._active_count_locked()
            if remaining == 0:
                scheduled = self._schedule_shutdown_locked()
        return remaining, scheduled

    def heartbeat(self, client_id: str) -> int:
        cid = (client_id or "default").strip() or "default"
        with self._lock:
            self._active_clients[cid] = time.monotonic()
            self._had_client = True
            if self._shutdown_timer is not None:
                self._shutdown_timer.cancel()
                self._shutdown_timer = None
            return self._active_count_locked()

    def client_closed(self, client_id: str) -> tuple[int, bool]:
        cid = (client_id or "default").strip() or "default"
        # Libera memoria PRIMA di avviare il timer di grazia così la finestra grace_sec è esatta
        HardwareBackendManager.clear_memory()
        scheduled = False
        with self._lock:
            self._ws_clients.discard(cid)
            self._active_clients.pop(cid, None)
            remaining = self._active_count_locked()
            if remaining == 0:
                scheduled = self._schedule_shutdown_locked()
        return remaining, scheduled

    def force_shutdown(self, delay_sec: float = 0.25) -> None:
        with self._lock:
            if self._shutdown_triggered:
                return
            self._ws_clients.clear()
            self._active_clients.clear()
            if self._shutdown_timer is not None:
                self._shutdown_timer.cancel()
            t = threading.Timer(max(0.05, delay_sec), self._execute_shutdown_force)
            t.daemon = True
            t.start()
            self._shutdown_timer = t

    def _execute_shutdown_force(self) -> None:
        with self._lock:
            if self._shutdown_triggered:
                return
            self._shutdown_triggered = True
            self._shutdown_timer = None
        logger.info("Arresto manuale richiesto: rilascio RAM/VRAM e spegnimento di GhePensAI Studio.")
        if self._on_pre_shutdown is not None:
            try:
                self._on_pre_shutdown()
            except Exception:
                pass
        HardwareBackendManager.clear_memory()
        self._on_shutdown()

    def _execute_shutdown_if_empty(self) -> None:
        with self._lock:
            if self._shutdown_triggered or self._active_count_locked() > 0:
                return
            self._shutdown_triggered = True
            self._shutdown_timer = None
        logger.info(
            "Nessuna finestra browser attiva: rilascio RAM/VRAM e arresto pulito di GhePensAI Studio."
        )
        if self._on_pre_shutdown is not None:
            try:
                self._on_pre_shutdown()
            except Exception:
                pass
        HardwareBackendManager.clear_memory()
        self._on_shutdown()

    def _stale_watchdog_loop(self) -> None:
        while not self._shutdown_triggered:
            time.sleep(15.0)
            now = time.monotonic()
            should_shutdown = False
            with self._lock:
                if self._shutdown_triggered:
                    return
                if not self._had_client:
                    if (now - self._started_at) > self.startup_orphan_sec and not self._has_active_jobs():
                        should_shutdown = True
                else:
                    # Non sfrattare mai client che hanno un WebSocket live aperto
                    stale = [
                        cid for cid, ts in self._active_clients.items()
                        if cid not in self._ws_clients and (now - ts) > self.stale_timeout_sec
                    ]
                    for cid in stale:
                        self._active_clients.pop(cid, None)
                    if self._active_count_locked() == 0 and not self._has_active_jobs():
                        should_shutdown = True
            if should_shutdown:
                self._execute_shutdown_if_empty()
                return


# ---------------------------------------------------------------------------
# App Factory (testabile con progetti/modelli isolati)
# ---------------------------------------------------------------------------


def create_app(
    store: Optional[ProjectStore] = None,
    model_manager: Optional[ModelManager] = None,
    job_manager: Optional[PipelineJobManager] = None,
    mixer_store: Optional[MixerStore] = None,
    *,
    auto_shutdown: Optional[bool] = None,
    shutdown_grace_sec: float = 4.0,
    on_shutdown: Optional[Callable[[], None]] = None,
    on_restart: Optional[Callable[[], None]] = None,
) -> FastAPI:
    _store = store or ProjectStore()
    _mixer_store = mixer_store or MixerStore()
    _model_manager = model_manager or ModelManager()
    _job_manager = job_manager or PipelineJobManager(
        store=_store,
        model_manager=_model_manager,
        mixer_store=_mixer_store,
    )
    _auto_shutdown = (
        auto_shutdown
        if auto_shutdown is not None
        else os.getenv("GHEPENSAI_AUTO_SHUTDOWN", "0").strip().lower() in ("1", "true", "yes")
    )
    _lifecycle = ClientLifecycleManager(
        enabled=_auto_shutdown,
        grace_sec=shutdown_grace_sec,
        has_active_jobs=_job_manager.has_active_jobs,
        on_pre_shutdown=_job_manager.shutdown,
        on_shutdown=on_shutdown,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if sys.platform == "win32":
            loop = asyncio.get_running_loop()
            prev_handler = loop.get_exception_handler()

            def _win_loop_exception_handler(cur_loop, context):
                exc = context.get("exception")
                if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
                    return
                if prev_handler is not None:
                    prev_handler(cur_loop, context)
                else:
                    cur_loop.default_exception_handler(context)

            loop.set_exception_handler(_win_loop_exception_handler)
        try:
            yield
        finally:
            if sys.platform == "win32":
                loop.set_exception_handler(prev_handler)

    app = FastAPI(
        lifespan=_lifespan,
        title="GhePensAI Studio API",
        version=config.VERSION,
        docs_url="/api/docs",
        redoc_url=None,
    )

    app.state.window_loaded = threading.Event()
    instance_id = uuid.uuid4().hex
    settings_root = config.PROJECT_ROOT if _store.projects_dir == config.PROJECTS_DIR else _store.projects_dir
    register_preferences(app, settings_root / "settings" / "preferences.json")
    register_scores(app, _job_manager)
    register_storage(app, _job_manager, _store, _mixer_store)
    register_montage(app, _job_manager, _store.projects_dir / "_edits")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8420",
            "http://127.0.0.1:8420",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Helper: arricchisce risposta progetto con Smart Capo ──────────────
    def _serialize_project_with_capo(project: SongProject) -> dict:
        data = project.model_dump()
        all_chords: list[str] = []
        for sec in project.song_sheet.sections:
            for ln in sec.lines:
                all_chords.extend(ln.chords_above)
        data["capo_suggestion"] = suggest_capo(all_chords)
        return data

    # ── 1. System Info & Hardware Profile ─────────────────────────────────

    @app.get("/api/system/info")
    def get_system_info() -> dict:
        hw = HardwareBackendManager.detect_profile()
        return {
            "instance_id": instance_id,
            "app_name": config.APP_NAME,
            "version": config.VERSION,
            "accelerator": hw.accelerator.value,
            "device_name": hw.device_name,
            "vram_gb": hw.vram_gb,
            "physical_cores": hw.physical_cores,
            "logical_cores": hw.logical_cores,
            "tier": (hw.tier.value if hw.tier else "portable"),
            "short_badge": hw.short_badge,
            "is_gpu": hw.is_gpu,
        }

    async def _extract_client_id(request: Request, client_id: Optional[str] = None) -> str:
        if client_id:
            return client_id
        try:
            raw = await request.body()
            if raw:
                parsed = json.loads(raw.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict) and parsed.get("client_id"):
                    return str(parsed["client_id"])
        except Exception:
            pass
        return "default"

    @app.post("/api/system/heartbeat")
    async def system_heartbeat(
        request: Request,
        client_id: Optional[str] = Query(None),
    ) -> dict:
        cid = await _extract_client_id(request, client_id)
        active_count = _lifecycle.heartbeat(cid)
        return {"ok": True, "active_clients": active_count}

    @app.post("/api/system/client-close")
    async def system_client_close(
        request: Request,
        client_id: Optional[str] = Query(None),
    ) -> dict:
        cid = await _extract_client_id(request, client_id)
        remaining, scheduled = _lifecycle.client_closed(cid)
        return {
            "ok": True,
            "active_clients": remaining,
            "auto_shutdown_scheduled": scheduled,
        }

    @app.post("/api/system/free-memory")
    def system_free_memory() -> dict:
        HardwareBackendManager.clear_memory()
        return {"ok": True}

    @app.post("/api/system/shutdown")
    def system_shutdown() -> dict:
        _lifecycle.force_shutdown(delay_sec=0.25)
        return {"ok": True, "shutting_down": True}

    @app.get("/api/system/update-check")
    def system_update_check(force: bool = Query(False)) -> dict:
        return check_for_updates(current_version=config.VERSION, force=force)

    @app.post("/api/system/update-apply")
    def system_update_apply() -> dict:
        if _job_manager.has_active_jobs():
            raise HTTPException(
                status_code=409,
                detail="Impossibile aggiornare mentre un'elaborazione è in corso. Annullala o attendi il completamento.",
            )
        try:
            result = {**apply_update(), "previous_instance": instance_id}
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        # Disattiva lo shutdown automatico da chiusura tab mentre il server si riavvia
        _lifecycle.enabled = False
        if on_restart is not None:
            on_restart()
        else:
            schedule_self_restart(delay_sec=0.65, on_before_exec=_job_manager.shutdown)
        return result

    @app.websocket("/api/system/ws/{client_id}")
    async def system_ws(websocket: WebSocket, client_id: str):
        await websocket.accept()
        _lifecycle.register_ws(client_id)
        try:
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    _lifecycle.heartbeat(client_id)
                    await websocket.send_text("pong")
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            _lifecycle.unregister_ws(client_id)

    # ── 2. Local Model Manager ────────────────────────────────────────────

    @app.get("/api/models/plan")
    def model_plan(
        operation: Literal["mix", "bass", "session", "rhythm", "mixer", "songbook", "dereverb"],
        tier: Literal["auto", "studio", "portable"] = "auto",
        dereverb: bool = False,
        neural_beats: bool = True,
        asr: Literal["whisper", "qwen3", "qwen3-0.6b", "qwen3-1.7b"] = "whisper",
    ) -> dict:
        return _model_manager.plan(operation, tier, dereverb, asr, neural_beats)

    @app.get("/api/models")
    def list_models() -> dict:
        return {"models": _model_manager.list_models(), "downloads": _job_manager.model_downloads()}

    @app.post("/api/models/{model_id}/download")
    def start_model_download(model_id: str) -> dict:
        try:
            job_id = _job_manager.submit_model_download(model_id)
            return {"job_id": job_id, "model_id": model_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/models/{model_id}")
    def delete_model(model_id: str) -> dict:
        try:
            if any(job["model_id"] == model_id for job in _job_manager.model_downloads()):
                raise HTTPException(409, "Modello in coda o in download")
            removed = _model_manager.delete_model(model_id)
            return {"model_id": model_id, "deleted": removed}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── 3. Analysis Pipeline & Job Polling ────────────────────────────────

    @app.post("/api/projects/analyze")
    async def analyze_audio(
        file: UploadFile = File(...),
        title: Optional[str] = Form(None),
        language: Optional[str] = Form(None),
        tier: Optional[str] = Form(None),
        chord_vocab_mode: str = Form("full"),
        snap_tolerance_ms: int = Form(config.SNAP_TOLERANCE_MS),
        custom_lyrics: Optional[str] = Form(None),
        dialect_glossary: Optional[str] = Form(None),
        use_lrclib: bool = Form(False),
        asr_engine: Optional[str] = Form(None),
        neural_beats: bool = Form(True),
    ) -> dict:
        filename = Path(file.filename or "audio.wav").name
        ext = Path(filename).suffix.lower()
        allowed = {".mp3", ".wav", ".m4a", ".mp4", ".flac", ".ogg", ".aac", ".wma", ".aiff"}
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"Formato audio non supportato: {ext}")

        project_id = uuid.uuid4().hex[:12]
        upload_dir = _store.uploads_dir / project_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / filename

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="File audio vuoto.")
        dest_path.write_bytes(content)

        clean_lang = (language or "").strip().lower()
        if clean_lang in ("", "auto", "auto-detection"):
            clean_lang_opt = None
        else:
            clean_lang_opt = clean_lang

        song_title = (title or "").strip() or Path(filename).stem.replace("_", " ").replace("-", " ").title()

        job_id = _job_manager.submit_analysis(
            audio_path=dest_path,
            title=song_title,
            language=clean_lang_opt,
            tier=tier,
            chord_vocab_mode=chord_vocab_mode,
            snap_tolerance_ms=snap_tolerance_ms,
            custom_lyrics=custom_lyrics,
            dialect_glossary=dialect_glossary,
            use_lrclib=use_lrclib,
            asr_engine=asr_engine,
            neural_beats=neural_beats,
            project_id=project_id,
        )
        return {"job_id": job_id, "project_id": project_id}

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict:
        status = _job_manager.get_job(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job non trovato: {job_id}")
        return status

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        status = _job_manager.cancel_job(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job non trovato: {job_id}")
        return status

    # ── 4. Projects CRUD & HTTP Range Audio Streaming (206) ───────────────

    @app.get("/api/projects")
    def list_projects() -> dict:
        return {"projects": _store.list_summaries()}

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict:
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail=f"Progetto non trovato: {project_id}")
        return _serialize_project_with_capo(project)

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict:
        ok = _store.delete(project_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Progetto non trovato: {project_id}")
        return {"deleted": True, "project_id": project_id}

    @app.get("/api/projects/{project_id}/audio/{stem}")
    def stream_project_audio(project_id: str, stem: str):
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Progetto non trovato")

        tracks = project.separated_tracks
        stem_map: dict[str, Optional[str]] = {
            "original": tracks.source_path,
            "vocals": tracks.vocals_path,
            "instrumental": tracks.accompaniment_path,
            "bass": tracks.bass_path,
            "drums": tracks.drums_path,
            "guitar": tracks.guitar_path,
            "piano": tracks.piano_path,
        }
        target_str = stem_map.get(stem.lower())
        if not target_str:
            raise HTTPException(status_code=404, detail=f"Traccia stem '{stem}' non disponibile")
        target = Path(target_str)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"File audio non trovato su disco: {target.name}")

        media_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
        }
        media_type = media_map.get(target.suffix.lower(), "application/octet-stream")
        # Starlette FileResponse gestisce nativamente Range -> 206 Partial Content!
        return FileResponse(path=str(target), media_type=media_type, filename=target.name)

    # ── 5. Interactive Chord Editing (<10ms) & Lyric Re-Alignment (<1s) ───

    @app.patch("/api/projects/{project_id}/chord")
    def patch_project_chord(project_id: str, req: ChordEditRequest) -> dict:
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Progetto non trovato")
        try:
            from ghepensai.aggregator.corrections import remember
            remember(project, req.chord_id, req.new_label, req.new_char_position, req.delete)
            apply_chord_edit(
                project.song_sheet,
                req.chord_id,
                new_label=req.new_label,
                new_char_position=req.new_char_position,
                delete=req.delete,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        _store.save(project)
        return _serialize_project_with_capo(project)

    def _rebuild_sheet_with_transcript(project: SongProject, new_transcript) -> SongProject:
        project.transcript = new_transcript
        aligned_lines = ChordTextAligner(AlignerConfig(
            snap_tolerance_ms=project.snap_tolerance_ms
        )).align(
            project.chord_timeline,
            new_transcript,
            beat_times=list(project.chord_timeline.beat_times),
        )
        project.song_sheet = StructureDetector(StructureConfig()).detect(
            aligned_lines=aligned_lines,
            chord_timeline=project.chord_timeline,
            bpm=project.chord_timeline.bpm,
            title=project.title,
            duration_seconds=project.separated_tracks.duration_seconds,
            source_audio=project.separated_tracks.source_path,
            language=new_transcript.language or project.song_sheet.language,
        )
        from ghepensai.aggregator.corrections import restore
        try:
            restore(project)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        _store.save(project)
        return project

    @app.post("/api/projects/{project_id}/realign-lyrics")
    def realign_project_lyrics(project_id: str, req: RealignLyricsRequest) -> dict:
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Progetto non trovato")
        if not req.custom_lyrics.strip():
            raise HTTPException(status_code=400, detail="Testo vuoto.")

        new_tr = realign_transcript_with_custom_lyrics(
            req.custom_lyrics,
            project.transcript,
            duration_seconds=project.separated_tracks.duration_seconds,
        )
        updated = _rebuild_sheet_with_transcript(project, new_tr)
        return _serialize_project_with_capo(updated)

    @app.post("/api/projects/{project_id}/fetch-lrclib")
    def fetch_project_lrclib(project_id: str, req: Optional[FetchLrclibRequest] = None) -> dict:
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Progetto non trovato")

        query = (req.query.strip() if req and req.query else None) or project.title
        fetcher = LyricsFetcher()
        fetched = fetcher.search_lrclib(
            query=query,
            target_duration=project.separated_tracks.duration_seconds,
        )
        if fetched is None or fetched.is_empty:
            raise HTTPException(
                status_code=404,
                detail=f"Nessun testo trovato su LRCLIB per '{query}'.",
            )

        if fetched.is_synced:
            raw_lrc = "\n".join(
                f"[{int(l.start_time // 60):02d}:{l.start_time % 60:05.2f}] {l.text}"
                for l in fetched.synced_lines
            )
            new_tr = realign_transcript_with_custom_lyrics(
                raw_lrc,
                project.transcript,
                duration_seconds=project.separated_tracks.duration_seconds,
            )
            new_tr.lyrics_source = "lrclib_synced"
        else:
            new_tr = realign_transcript_with_custom_lyrics(
                fetched.plain_lyrics,
                project.transcript,
                duration_seconds=project.separated_tracks.duration_seconds,
            )
            new_tr.lyrics_source = "lrclib_plain"

        updated = _rebuild_sheet_with_transcript(project, new_tr)
        return _serialize_project_with_capo(updated)

    # ── 6. Dynamic Export (PDF / Markdown / ChordPro) ─────────────────────

    @app.get("/api/projects/{project_id}/export/{fmt}")
    def export_project(
        project_id: str,
        fmt: str,
        notation: str = Query("en", pattern="^(en|it)$"),
        semitones: int = Query(0, ge=-12, le=12),
        vocab_mode: str = Query("full", pattern="^(full|simplified)$"),
    ):
        project = _store.get(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Progetto non trovato")

        fmt_low = fmt.lower()
        if fmt_low not in ("pdf", "md", "cho"):
            raise HTTPException(status_code=400, detail="Formato export non valido (usa pdf, md, cho)")

        sheet = transform_song_sheet(
            project.song_sheet,
            semitones=semitones,
            notation=notation,
            vocab_mode=vocab_mode,
        )
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in project.title) or project_id

        if fmt_low == "md":
            md_text = MarkdownRenderer().render(sheet)
            return PlainTextResponse(
                content=md_text,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'},
            )

        if fmt_low == "cho":
            cho_text = ChordProRenderer().render(sheet)
            return PlainTextResponse(
                content=cho_text,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.cho"'},
            )

        # PDF A4 dinamico
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            PDFRenderer().render(sheet, tmp_path)
            pdf_bytes = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
        )

    # ── 7. Setlist PDF Compiler ───────────────────────────────────────────

    @app.post("/api/setlist/compile")
    def compile_setlist(req: SetlistCompileRequest):
        if not req.project_ids:
            raise HTTPException(status_code=400, detail="Seleziona almeno un brano per il Setlist.")

        with tempfile.TemporaryDirectory(prefix="ghepensai_setlist_") as tmpdir:
            tmp_root = Path(tmpdir)
            pdf_paths: list[Path] = []
            for idx, pid in enumerate(req.project_ids):
                proj = _store.get(pid)
                if proj is None:
                    raise HTTPException(status_code=404, detail=f"Progetto '{pid}' non trovato.")
                sheet = transform_song_sheet(
                    proj.song_sheet,
                    notation=req.notation if req.notation in ("en", "it") else "en",
                    vocab_mode=req.vocab_mode if req.vocab_mode in ("full", "simplified") else "full",
                )
                safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in proj.title) or pid
                p_out = tmp_root / f"{idx:02d}_{safe}.pdf"
                PDFRenderer().render(sheet, p_out)
                pdf_paths.append(p_out)

            final_pdf = tmp_root / "setlist.pdf"
            SetlistCompiler().compile(
                pdf_paths=pdf_paths,
                output_path=final_pdf,
                setlist_title=req.title,
                artist_name=req.artist_name,
            )
            pdf_bytes = final_pdf.read_bytes()

        safe_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in req.title) or "setlist"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_title}.pdf"'},
        )

    # ── 7B. FASE 2 — Mixer (6-Stem + De-Reverb + Pedalboard) ─

    @app.get("/api/mixer/presets")
    def list_mixer_presets() -> dict:
        presets = [
            {
                "id": p["id"],
                "name": p["name"],
                "description": p["description"],
                "state": build_preset_state(p["id"]).model_dump(),
            }
            for p in MIXER_PRESETS.values()
        ]
        return {"presets": presets}

    @app.get("/api/mixer/sessions")
    def list_mixer_sessions() -> dict:
        return {"sessions": _mixer_store.list_summaries()}

    @app.get("/api/mixer/sessions/{session_id}")
    def get_mixer_session(session_id: str) -> dict:
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Sessione mixer non trovata: {session_id}")
        return sess.model_dump()

    @app.delete("/api/mixer/sessions/{session_id}")
    def delete_mixer_session(session_id: str) -> dict:
        ok = _mixer_store.delete(session_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Sessione mixer non trovata: {session_id}")
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/mixer/separate")
    async def mixer_separate_audio(
        file: UploadFile = File(...),
        title: Optional[str] = Form(None),
        tier: Optional[str] = Form(None),
        auto_dereverb: bool = Form(False),
        preset: str = Form("raw"),
    ) -> dict:
        filename = Path(file.filename or "audio.wav").name
        ext = Path(filename).suffix.lower()
        allowed = {".mp3", ".wav", ".m4a", ".mp4", ".flac", ".ogg", ".aac", ".wma", ".aiff"}
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"Formato audio non supportato: {ext}")

        session_id = uuid.uuid4().hex[:12]
        upload_dir = _mixer_store.uploads_dir / session_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / filename

        with dest_path.open("wb") as stream:
            while chunk := await file.read(1024 * 1024):
                stream.write(chunk)
        if not dest_path.stat().st_size:
            dest_path.unlink()
            raise HTTPException(status_code=400, detail="File audio vuoto.")

        song_title = (title or "").strip() or Path(filename).stem.replace("_", " ").replace("-", " ").title()
        job_id = _job_manager.submit_mixer_separation(
            audio_path=dest_path,
            title=song_title,
            tier=tier,
            auto_dereverb=auto_dereverb,
            preset=preset,
            session_id=session_id,
        )
        return {"job_id": job_id, "session_id": session_id}

    @app.post("/api/mixer/from-project/{project_id}")
    def mixer_from_project(
        project_id: str,
        tier: Optional[str] = Query(None),
        auto_dereverb: bool = Query(False),
    ) -> dict:
        proj = _store.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Progetto '{project_id}' non trovato.")
        src = Path(proj.separated_tracks.source_path)
        if not src.exists():
            raise HTTPException(status_code=404, detail="File audio sorgente del progetto non trovato su disco.")

        session_id = uuid.uuid4().hex[:12]
        job_id = _job_manager.submit_mixer_separation(
            audio_path=src,
            title=proj.title,
            tier=tier or proj.tier_used,
            auto_dereverb=auto_dereverb,
            preset="clean_demo",
            session_id=session_id,
            linked_project_id=project_id,
        )
        return {"job_id": job_id, "session_id": session_id}

    @app.patch("/api/mixer/sessions/{session_id}/state")
    def patch_mixer_state(session_id: str, state: MixerState) -> dict:
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Sessione mixer non trovata")
        sess.mixer_state = state
        _mixer_store.save(sess)
        return sess.model_dump()

    @app.post("/api/mixer/sessions/{session_id}/dereverb")
    def trigger_mixer_dereverb(
        session_id: str,
        req: Optional[MixerDereverbRequest] = None,
    ) -> dict:
        try:
            job_id = _job_manager.submit_mixer_dereverb(
                session_id=session_id,
                stems_to_clean=req.stems if req else None,
                tier=req.tier if req else None,
            )
            return {"job_id": job_id, "session_id": session_id}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/mixer/sessions/{session_id}/stem/{stem_name}")
    def stream_mixer_stem(
        session_id: str,
        stem_name: str,
        dereverb: bool = Query(False),
    ):
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Sessione mixer non trovata")
        key = stem_name.lower()
        target_str: Optional[str] = None
        if key == "original":
            target_str = sess.source_audio
        elif dereverb and key in sess.dereverbed_stems:
            target_str = sess.dereverbed_stems[key]
        else:
            target_str = sess.stems.get(key)

        if not target_str:
            raise HTTPException(status_code=404, detail=f"Stem '{stem_name}' non disponibile")
        target = Path(target_str)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"File stem non trovato su disco: {target.name}")
        media_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        return FileResponse(
            path=str(target),
            media_type=media_map.get(target.suffix.lower(), "audio/wav"),
            filename=target.name,
        )

    @app.post("/api/mixer/sessions/{session_id}/render-preview")
    def render_mixer_preview(
        session_id: str,
        state: Optional[MixerState] = None,
    ) -> dict:
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Sessione mixer non trovata")
        active_state = state or sess.mixer_state
        if state is not None:
            sess.mixer_state = state
            _mixer_store.save(sess)

        preview_path = _mixer_store.renders_dir / session_id / "preview_master.wav"
        meta = render_mix(
            stems=sess.stems,
            mixer_state=active_state,
            output_path=preview_path,
            dereverbed_stems=sess.dereverbed_stems,
            audio_format="wav",
            sample_rate=sess.sample_rate,
        )
        meta["preview_url"] = f"/api/mixer/sessions/{session_id}/preview-audio"
        return meta

    @app.get("/api/mixer/sessions/{session_id}/preview-audio")
    def stream_mixer_preview_audio(session_id: str):
        preview_path = _mixer_store.renders_dir / session_id / "preview_master.wav"
        if not preview_path.exists():
            raise HTTPException(status_code=404, detail="Anteprima master non ancora renderizzata")
        return FileResponse(path=str(preview_path), media_type="audio/wav", filename="preview_master.wav")

    @app.post("/api/mixer/sessions/{session_id}/export")
    def export_mixer_audio(session_id: str, req: MixerExportRequest):
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Sessione mixer non trovata")
        fmt = req.audio_format.lower().lstrip(".")
        media = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}
        if fmt not in media:
            raise HTTPException(400, "Formato export non valido (usa wav, mp3, flac)")
        stem = (req.target_stem or "").strip().lower()
        exclude = req.exclude_stem if req.mode == "minus_one" else None
        if req.mode == "single_stem" and stem not in sess.stems:
            raise HTTPException(400, "Strumento non disponibile nella sessione")
        if req.mode == "minus_one" and exclude not in sess.stems:
            raise HTTPException(400, "Seleziona uno strumento presente nella sessione")
        active_state = req.mixer_state or sess.mixer_state
        if req.mixer_state is not None:
            sess.mixer_state = req.mixer_state
            _mixer_store.save(sess)

        title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in sess.title)
        safe_name = title[:48] or session_id
        temp = tempfile.TemporaryDirectory(prefix="ghepensai_mix_export_")
        try:
            root = Path(temp.name)
            common = dict(dereverbed_stems=sess.dereverbed_stems, audio_format=fmt, bitrate=req.bitrate,
                          sample_rate=sess.sample_rate)
            if req.mode == "stems_zip":
                path = root / f"{safe_name}_stems.zip"
                export_stems_zip(sess.stems, active_state, path, apply_dsp=req.apply_dsp, **common)
            elif req.mode == "single_stem":
                path = root / f"{safe_name}_{stem}.{fmt}"
                export_single_stem(sess.stems, stem, active_state, path, apply_dsp=req.apply_dsp, **common)
            else:
                suffix = f"_no_{exclude}" if exclude else "_mix"
                path = root / f"{safe_name}{suffix}.{fmt}"
                render_mix(sess.stems, active_state, path, exclude_stem=exclude, **common)
            return FileResponse(
                path, filename=path.name, media_type="application/zip" if req.mode == "stems_zip" else media[fmt],
                background=BackgroundTask(temp.cleanup),
            )
        except Exception:
            temp.cleanup()
            raise

    @app.post("/api/mixer/sessions/{session_id}/send-to-songbook")
    def send_mixer_to_songbook(
        session_id: str,
        req: Optional[MixerToSongbookRequest] = None,
    ) -> dict:
        """
        Flusso naturale Fase 1 (Mixer) -> Fase 2 (Canzoniere AI):
        Renderizza il mix pulito/bilanciato in WAV (-14 LUFS) e avvia subito
        la pipeline Canzoniere AI sul mix pulito!
        """
        sess = _mixer_store.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Sessione mixer non trovata")

        r = req or MixerToSongbookRequest()
        active_state = r.mixer_state or sess.mixer_state
        if r.mixer_state is not None:
            sess.mixer_state = r.mixer_state

        project_id = uuid.uuid4().hex[:12]
        upload_dir = _store.uploads_dir / project_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (r.title or sess.title)) or session_id
        mixed_wav = upload_dir / f"{safe_name}_mixed.wav"

        render_mix(
            stems=sess.stems,
            mixer_state=active_state,
            output_path=mixed_wav,
            dereverbed_stems=sess.dereverbed_stems,
            audio_format="wav",
            sample_rate=sess.sample_rate,
        )

        clean_lang = (r.language or "").strip().lower()
        clean_lang_opt = None if clean_lang in ("", "auto", "auto-detection") else clean_lang

        job_id = _job_manager.submit_analysis(
            audio_path=mixed_wav,
            title=(r.title or "").strip() or sess.title,
            language=clean_lang_opt,
            tier=r.tier or sess.tier_used,
            chord_vocab_mode=r.chord_vocab_mode,
            snap_tolerance_ms=r.snap_tolerance_ms,
            custom_lyrics=r.custom_lyrics,
            use_lrclib=r.use_lrclib,
            asr_engine=r.asr_engine,
            neural_beats=r.neural_beats,
            project_id=project_id,
        )
        sess.linked_project_id = project_id
        _mixer_store.save(sess)
        return {"job_id": job_id, "project_id": project_id, "session_id": session_id}

    # ── 8. Serve Compiled React SPA (`frontend/dist`) ─────────────────────

    frontend_dist = config.PROJECT_ROOT / "frontend" / "dist"
    _no_cache_headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    }
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root():
            app.state.window_loaded.set()
            return FileResponse(str(frontend_dist / "index.html"), headers=_no_cache_headers)

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint API non trovato")
            candidate = frontend_dist / full_path
            if candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(frontend_dist / "index.html"), headers=_no_cache_headers)

    return app


app = create_app()
