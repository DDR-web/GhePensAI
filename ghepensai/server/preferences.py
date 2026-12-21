"""Preferenze condivise dai browser che aprono la stessa installazione di Studio."""

import tempfile
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
Tier = Literal["auto", "studio", "portable"]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    accent: Color = "#ffd300"
    base: Color = "#101011"
    panel: Color = "#19191b"
    reduce: bool = False
    songLight: bool = False
    vocabMode: Literal["full", "simplified"] = "full"
    large: bool = False
    start: Literal["montage", "mixer", "scores", "songbook"] = "montage"
    advanced: bool = False
    mixerTier: Tier = "auto"
    scoreTier: Tier = "auto"
    songTier: Tier = "auto"
    neural: bool = True
    songNeural: bool = True
    snapMs: int = Field(default=140, ge=50, le=250)
    asr: Literal["whisper", "qwen3", "qwen3-0.6b", "qwen3-1.7b"] = "whisper"
    notation: Literal["en", "it"] = "en"
    language: Literal[
        "auto", "it", "it-lmo", "en", "es", "fr", "de", "pt", "ja", "ko", "zh", "ru"
    ] = "auto"
    beatSnap: bool = True


def register_preferences(app, path: Path):
    lock = Lock()

    def read():
        try:
            return Preferences.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, ValidationError) as exc:
            raise HTTPException(
                500, "File delle preferenze illeggibile. Controlla settings/preferences.json."
            ) from exc

    @app.get("/api/preferences")
    def preferences():
        with lock:
            return read()

    @app.patch("/api/preferences")
    def save(patch: Preferences, initialize: bool = False):
        with lock:
            current = read()
            if initialize and current is not None:
                return current
            changes = patch.model_dump(exclude_unset=True)
            result = (current or Preferences()).model_copy(update=changes)
            if result == current:
                return result
            pending = None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False, mode="w", encoding="utf-8"
                ) as f:
                    pending = Path(f.name)
                    f.write(result.model_dump_json(indent=2) + "\n")
                pending.replace(path)
            except OSError as exc:
                raise HTTPException(500, "Impossibile salvare le preferenze locali.") from exc
            finally:
                if pending:
                    pending.unlink(missing_ok=True)
            return result
