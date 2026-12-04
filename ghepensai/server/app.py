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

import logging
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ghepensai import config
from ghepensai.aggregator.aligner import AlignerConfig, ChordTextAligner, apply_chord_edit
from ghepensai.aggregator.chordpro_renderer import ChordProRenderer
from ghepensai.aggregator.pdf_renderer import PDFRenderer
from ghepensai.aggregator.renderer import MarkdownRenderer
from ghepensai.aggregator.setlist_compiler import SetlistCompiler
from ghepensai.aggregator.structure import StructureConfig, StructureDetector
from ghepensai.chord_detector.theory import suggest_capo, transform_song_sheet
from ghepensai.hardware import HardwareBackendManager
from ghepensai.model_manager import ModelManager
from ghepensai.models import SongProject
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.store import ProjectStore
from ghepensai.transcriber.lyrics_fetcher import LyricsFetcher
from ghepensai.transcriber.qwen_asr_adapter import realign_transcript_with_custom_lyrics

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


# ---------------------------------------------------------------------------
# App Factory (testabile con progetti/modelli isolati)
# ---------------------------------------------------------------------------


def create_app(
    store: Optional[ProjectStore] = None,
    model_manager: Optional[ModelManager] = None,
    job_manager: Optional[PipelineJobManager] = None,
) -> FastAPI:
    _store = store or ProjectStore()
    _model_manager = model_manager or ModelManager()
    _job_manager = job_manager or PipelineJobManager(store=_store, model_manager=_model_manager)

    app = FastAPI(
        title="GhePensAI Studio API",
        version=config.VERSION,
        docs_url="/api/docs",
        redoc_url=None,
    )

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

    # ── 2. Local Model Manager ────────────────────────────────────────────

    @app.get("/api/models")
    def list_models() -> dict:
        return {"models": _model_manager.list_models()}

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
        use_lrclib: bool = Form(False),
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
            use_lrclib=use_lrclib,
            project_id=project_id,
        )
        return {"job_id": job_id, "project_id": project_id}

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict:
        status = _job_manager.get_job(job_id)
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
        aligned_lines = ChordTextAligner(AlignerConfig()).align(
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

    # ── 8. Serve Compiled React SPA (`frontend/dist`) ─────────────────────

    frontend_dist = config.PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root():
            return FileResponse(str(frontend_dist / "index.html"))

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint API non trovato")
            candidate = frontend_dist / full_path
            if candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(frontend_dist / "index.html"))

    return app


app = create_app()
