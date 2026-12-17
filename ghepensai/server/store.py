"""
GhePensAI Studio v3.0 — Project Persistence Store
=================================================
Salva, elenca, carica ed elimina i `SongProject` JSON su disco in
`config.PROJECTS_DIR`, mantenendo ordinati file caricati ed esportazioni.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

from ghepensai import config
from ghepensai.models import MixerSession, SongProject

logger = logging.getLogger(__name__)


class ProjectStore:
    """Gestore su filesystem dei progetti analizzati da GhePensAI Studio."""

    def __init__(self, projects_dir: Path = config.PROJECTS_DIR) -> None:
        self.projects_dir = Path(projects_dir)
        self.uploads_dir = self.projects_dir / "_uploads"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _project_json_path(self, project_id: str) -> Path:
        safe_id = "".join(c for c in project_id if c.isalnum() or c in ("-", "_"))
        return self.projects_dir / f"{safe_id}.json"

    def save(self, project: SongProject) -> Path:
        path = self._project_json_path(project.project_id)
        path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
        return path

    def get(self, project_id: str) -> Optional[SongProject]:
        path = self._project_json_path(project_id)
        if not path.exists():
            return None
        try:
            return SongProject.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Progetto corrotto '%s': %s", project_id, exc)
            return None

    def list_summaries(self) -> list[dict]:
        """Restituisce l'elenco compatto dei progetti salvati ordinati dal più recente."""
        items: list[dict] = []
        for p in sorted(self.projects_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                proj = SongProject.model_validate_json(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "project_id": proj.project_id,
                        "title": proj.title,
                        "created_at": proj.created_at,
                        "tier_used": proj.tier_used,
                        "bpm": round(proj.song_sheet.bpm, 1),
                        "estimated_key": proj.song_sheet.estimated_key or "?",
                        "language": proj.song_sheet.language,
                        "duration_seconds": round(proj.song_sheet.duration_seconds, 1),
                        "lyrics_source": proj.transcript.lyrics_source,
                        "sections_count": len(proj.song_sheet.sections),
                    }
                )
            except Exception as exc:
                logger.debug("Salto file progetto non valido %s: %s", p.name, exc)
        return items

    def delete(self, project_id: str) -> bool:
        path = self._project_json_path(project_id)
        if not path.exists():
            return False
        proj = self.get(project_id)
        path.unlink(missing_ok=True)
        # Rimuovi eventuale file upload privato del progetto
        if proj is not None:
            src = Path(proj.separated_tracks.source_path)
            if self.uploads_dir in src.parents and src.exists():
                src.unlink(missing_ok=True)
        proj_upload_dir = self.uploads_dir / project_id
        if proj_upload_dir.exists() and proj_upload_dir.is_dir():
            shutil.rmtree(proj_upload_dir, ignore_errors=True)
        return True


class MixerStore:
    """Gestore su filesystem delle sessioni del Sala Prove Mini-Mixer (Fase 2)."""

    def __init__(self, mixer_dir: Path = config.MIXER_DIR) -> None:
        self.mixer_dir = Path(mixer_dir)
        self.uploads_dir = self.mixer_dir / "_uploads"
        self.renders_dir = self.mixer_dir / "_renders"
        for d in (self.mixer_dir, self.uploads_dir, self.renders_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _session_json_path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        return self.mixer_dir / f"{safe_id}.json"

    def save(self, session: MixerSession) -> Path:
        path = self._session_json_path(session.session_id)
        path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
        return path

    def get(self, session_id: str) -> Optional[MixerSession]:
        path = self._session_json_path(session_id)
        if not path.exists():
            return None
        try:
            return MixerSession.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Sessione mixer corrotta '%s': %s", session_id, exc)
            return None

    def list_summaries(self) -> list[dict]:
        items: list[dict] = []
        for p in sorted(self.mixer_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                sess = MixerSession.model_validate_json(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "session_id": sess.session_id,
                        "title": sess.title,
                        "created_at": sess.created_at,
                        "duration_seconds": round(sess.duration_seconds, 1),
                        "tier_used": sess.tier_used,
                        "separation_engine": sess.separation_engine,
                        "stems_count": len(sess.stems),
                        "has_bass": Path(sess.stems.get("bass", "")).is_file(),
                        "has_dereverb": len(sess.dereverbed_stems) > 0,
                        "preset": sess.mixer_state.preset,
                        "linked_project_id": sess.linked_project_id,
                    }
                )
            except Exception as exc:
                logger.debug("Salto sessione mixer non valida %s: %s", p.name, exc)
        return items

    def delete(self, session_id: str) -> bool:
        path = self._session_json_path(session_id)
        if not path.exists():
            return False
        path.unlink(missing_ok=True)
        for sub in (self.uploads_dir / session_id, self.renders_dir / session_id):
            if sub.exists() and sub.is_dir():
                shutil.rmtree(sub, ignore_errors=True)
        return True
