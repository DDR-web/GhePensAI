"""Inventario locale. Il client può selezionare solo elementi censiti dal server."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from fastapi import HTTPException, Request
from pydantic import BaseModel

from .montage import run_edit

STEMS = {
    "bass": "Basso",
    "guitar": "Chitarra",
    "drums": "Batteria",
    "piano": "Piano",
    "vocals": "Voce",
    "vocals_roformer": "Voce RoFormer",
    "other": "Altri strumenti",
    "instrumental": "Accompagnamento",
}


class Selection(BaseModel):
    ids: list[str]
    confirm: bool = False


def regular(path):
    # Esclude anche le junction di Windows, compresi i collegamenti negli antenati.
    return not path.is_symlink() and path.resolve() == path.absolute()


def files_in(folder):
    if not folder.exists():
        return []
    if not regular(folder) or not folder.is_dir():
        raise ValueError
    files = []
    for child in folder.iterdir():
        if not regular(child):
            raise ValueError
        if child.is_dir():
            files.extend(files_in(child))
        elif child.is_file():
            files.append(child)
    return files


def inventory(projects, mixer):
    cache = projects.parent
    entries = {}
    refs = defaultdict(set)
    sources = defaultdict(set)
    records = []
    incomplete = False

    def add(kind, title, paths, used_by=()):
        stats = [(p, p.stat()) for p in sorted(paths)]
        fingerprint = [(str(p), st.st_size, st.st_mtime_ns, st.st_ino) for p, st in stats]
        owners = sorted(used_by)
        key = hashlib.sha256(repr((kind, fingerprint, owners)).encode()).hexdigest()
        entries[key] = (
            dict(
                id=key,
                kind=kind,
                title=title,
                used_by=owners,
                size=sum(st.st_size for _, st in stats),
                modified=max(st.st_mtime for _, st in stats),
            ),
            paths,
        )

    for root, kind in ((projects, "Canzoniere"), (mixer, "Mixer")):
        if not regular(root):
            incomplete = True
            continue
        for meta in root.glob("*.json"):
            if not re.fullmatch(r"[a-f0-9]{12}", meta.stem) or not regular(meta):
                incomplete = True
                continue
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                title = str(data["title"])
                tracks = data["stems"] if kind == "Mixer" else data["separated_tracks"]
                for name, value in tracks.items():
                    if isinstance(value, str) and value:
                        if name == "source_path":
                            sources[Path(value)].add(meta)
                        else:
                            refs[Path(value)].add(f"{kind} · {title}")
                source = data.get("source_audio") or data.get("song_sheet", {}).get("source_audio")
                if source:
                    sources[Path(source)].add(meta)
                paths = [meta, *files_in(root / "_uploads" / meta.stem)]
                if kind == "Mixer":
                    paths.extend(files_in(root / "_renders" / meta.stem))
                records.append((kind, title, paths))
            except (ValueError, KeyError, TypeError, AttributeError, OSError):
                incomplete = True

    for kind, title, paths in records:
        # Una sessione Mixer può usare la copia audio di un altro progetto.
        add(kind, title, [paths[0], *(p for p in paths[1:] if not sources[p] - {paths[0]})])

    for folder, filename, kind in (
        ("_edits", "state.json", "Montaggi"),
        ("_scores", "score.json", "Spartiti"),
    ):
        root = projects / folder
        if not regular(root):
            continue
        for meta in root.glob("*/" + filename):
            if not re.fullmatch("[a-f0-9]{32}", meta.parent.name) or not regular(meta):
                continue
            try:
                title = json.loads(meta.read_text(encoding="utf-8"))["title"]
                add(kind, str(title), [meta, *(p for p in files_in(meta.parent) if p != meta)])
            except (ValueError, KeyError, TypeError, OSError):
                incomplete = True

    if not incomplete and regular(cache):
        for wav in cache.glob("*.wav"):
            match = re.fullmatch(r"(.+)_[a-f0-9]{8}_sr\d+_n[01]_m[01]\.wav", wav.name)
            if match and wav.is_file() and regular(wav) and not sources[wav] and not refs[wav]:
                add("Temporanei", match[1], [wav])
        for engine in ("stems_v3", "demucs"):
            root = cache / engine
            if not regular(root):
                continue
            for wav in root.glob("*/*.wav"):
                match = re.fullmatch(r"(.+)_[0-9a-f]{10}", wav.parent.name)
                if (
                    match
                    and wav.stem in STEMS
                    and regular(wav)
                    and wav.is_file()
                    and not sources[wav]
                ):
                    add("Tracce", f"{match[1]} · {STEMS[wav.stem]}", [wav], refs[wav])
    return entries, incomplete


def register_storage(app, jobs, store, mixer):
    def scan():
        return inventory(store.projects_dir, mixer.mixer_dir)

    @app.get("/api/storage")
    def list_storage():
        items, incomplete = scan()
        return dict(items=[row for row, _ in items.values()], incomplete=incomplete)

    @app.post("/api/storage/delete")
    async def delete_storage(selection: Selection, request: Request):
        if not selection.confirm or not selection.ids:
            raise HTTPException(400, "Conferma gli elementi da eliminare.")
        if jobs.has_active_jobs():
            raise HTTPException(409, "Attendi la fine delle elaborazioni e dei download.")

        def remove(_):
            items, _ = scan()
            ids = set(selection.ids)
            if not ids.issubset(items):
                raise HTTPException(409, "La selezione è cambiata. Aggiorna l’elenco e riprova.")
            try:
                for key in ids:
                    _, paths = items[key]
                    # I metadati restano disponibili se un file audio è ancora aperto.
                    for path in reversed(paths):
                        if not regular(path):
                            raise OSError
                        path.unlink()
                        if path.parent not in (
                            store.projects_dir,
                            mixer.mixer_dir,
                            store.projects_dir.parent,
                        ):
                            try:
                                path.parent.rmdir()
                            except OSError:
                                pass
            except OSError as exc:
                raise HTTPException(
                    409,
                    "Pulizia interrotta. Alcuni file potrebbero essere già stati eliminati. Chiudi i file in uso e aggiorna l’elenco.",
                ) from exc
            return {"removed": len(ids)}

        return await run_edit(jobs, request, remove)
