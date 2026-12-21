"""Anteprima e salvataggio separati. Nessun documento originale conservato."""

import base64
import json
import shutil
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from subprocess import SubprocessError

from fastapi import HTTPException, Query, Request, UploadFile
from PIL import Image

from ghepensai.notation.midi import write_midi
from ghepensai.notation.omr import pdf_preview, recognize
from ghepensai.notation.sheet import (
    ImportScore,
    SequenceEdit,
    convert,
    edit_sequence,
    read_musicxml,
    synthesize,
)

from .montage import run_edit


def register_import(app, jobs, root):
    @app.post("/api/scores/read")
    async def read(
        request: Request,
        file: UploadFile,
        manual: bool = False,
        handwritten: bool = False,
        meter: int = Query(4, ge=2, le=4),
    ):
        suffix = Path(file.filename or "").suffix.lower()
        optical = suffix in {".pdf", ".jpg", ".jpeg", ".png"}
        if not optical and suffix not in {".xml", ".musicxml", ".mxl"}:
            raise HTTPException(400, "Scegli un PDF, JPG, PNG, MusicXML o MXL.")
        data = await file.read(32_000_001)
        if not data or len(data) > 32_000_000:
            raise HTTPException(400, "Scegli un file non vuoto entro 32 MB.")

        def task(stop):
            try:
                pages = pdf_preview(data, stop) if suffix == ".pdf" else []
                if manual and optical:
                    return {"pages": pages, "parts": [], "warnings": []}
                if not optical:
                    return {**read_musicxml(data, suffix == ".mxl"), "pages": pages}

                def manuscript():
                    from ghepensai.notation.handwritten import read_handwritten

                    images = (base64.b64decode(p) for p in pages) if pages else [data]
                    return read_handwritten(images, meter, stop, automatic=not handwritten)

                if handwritten:
                    result = manuscript()
                    if not result:
                        return {
                            "pages": pages,
                            "parts": [],
                            "warnings": [
                                "Nessuna linea di basso riconosciuta. Prova a raddrizzare la pagina."
                            ],
                        }
                else:
                    try:
                        content = recognize(data, suffix, stop)
                        result = read_musicxml(content, True, fallback_meter=meter)
                    except (ValueError, OSError, SubprocessError) as exc:
                        if stop.is_set():
                            raise ValueError("Importazione annullata.") from exc
                        try:
                            result = manuscript()
                        except (OSError, ValueError):
                            result = None
                        if not result:
                            if not isinstance(exc, ValueError):
                                raise
                            return {
                                "pages": pages,
                                "parts": [],
                                "warnings": [f"Lettura automatica non riuscita. {exc}"],
                            }
                        result["warnings"].insert(
                            0, "Lettura standard non riuscita. Verifica la bozza da manoscritto."
                        )
                return {**result, "pages": pages}
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            except (OSError, SubprocessError, Image.DecompressionBombError) as exc:
                raise HTTPException(
                    400,
                    "Lettura fallita. Controlla il documento e l’installazione locale di Audiveris.",
                ) from exc

        return await run_edit(jobs, request, task)

    @app.post("/api/scores/import")
    async def save(request: Request, sheet: ImportScore | SequenceEdit):
        def task(stop):
            recording = None
            if sheet.parent_id:
                parent = root / sheet.parent_id
                if not (parent / "score.json").is_file():
                    raise HTTPException(404, "Spartito originale non trovato.")
                original = json.loads((parent / "score.json").read_text(encoding="utf-8"))
                if original["separation_engine"] != "sheet":
                    recording = original
            try:
                if isinstance(sheet, SequenceEdit):
                    performance, rhythm = edit_sequence(sheet, recording)
                else:
                    performance, rhythm = convert(sheet, recording)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            key = uuid.uuid4().hex
            stage = root / ("." + key)
            stage.mkdir(parents=True)
            try:
                summary = dict(
                    score_id=key,
                    title=sheet.title,
                    instrument="bass",
                    parent_id=sheet.parent_id,
                    source=recording["source"] if recording else "sheet",
                    tier_used=recording.get("tier_used") if recording else None,
                    separation_engine=recording["separation_engine"] if recording else "sheet",
                    duration=performance.duration,
                    note_count=len(performance.notes),
                    created_at=datetime.now(timezone.utc).isoformat(),
                    tuning=sheet.tuning,
                )
                score = {**summary, **asdict(performance), "rhythm": rhythm}
                for name, result in (("summary", summary), ("score", score)):
                    (stage / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")
                write_midi(performance, stage / "bass.mid")
                try:
                    if recording:
                        for name in ("bass.wav", "mix.wav"):
                            if name == "bass.wav" or (parent / name).is_file():
                                shutil.copyfile(parent / name, stage / name)
                    else:
                        synthesize(performance, stage / "bass.wav", stop)
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
                if stop.is_set():
                    raise HTTPException(409, "Importazione annullata.")
                stage.rename(root / key)
                return {"score_id": key}
            finally:
                shutil.rmtree(stage, ignore_errors=True)

        return await run_edit(jobs, request, task)
