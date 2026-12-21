"""Montaggio non distruttivo. Tempi in campioni stereo a 44,1 kHz."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from ghepensai.utils import ensure_ffmpeg_in_path

RATE = 44100
BLOCK = RATE * 4
MAX_FRAMES = RATE * 4 * 3600


class Clip(BaseModel):
    source: str = Field(pattern=r"^[a-f0-9]{32}$")
    start: int = Field(ge=0)
    length: int = Field(gt=0, le=MAX_FRAMES)
    reverse: bool = False
    gain: float = Field(1, ge=0, le=16)
    endGain: float = Field(1, ge=0, le=16)


class Edit(BaseModel):
    clips: list[Clip] = Field(min_length=1, max_length=5000)
    pitch: int = Field(0, ge=-12, le=12)
    cuts: list[int] = Field(default_factory=list, max_length=1000)


def check(stop):
    if stop.is_set():
        raise HTTPException(409, "Montaggio annullato.")


def ffmpeg(args, stop):
    try:
        with subprocess.Popen(
            [ensure_ffmpeg_in_path() or "ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            while process.poll() is None:
                if stop.wait(0.1):
                    process.kill()
                    check(stop)
            return process.returncode == 0
    except FileNotFoundError as e:
        raise HTTPException(400, "FFmpeg non trovato nel PATH.") from e


def decode(upload, folder, stop):
    token = uuid.uuid4().hex
    target = folder / f"{token}.wav"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        src = Path(tmp) / "input"
        with src.open("wb") as file:
            while data := upload.file.read(1024 * 1024):
                check(stop)
                file.write(data)
        if not ffmpeg(
            [
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "wav,mp3,flac,mov,ogg,aac,asf,aiff,matroska,mp4,m4a",
                "-i",
                src,
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(RATE),
                "-t",
                "14401",
                "-c:a",
                "pcm_s16le",
                Path(tmp) / "source.wav",
            ],
            stop,
        ):
            raise HTTPException(400, "Impossibile decodificare l’audio con FFmpeg.")
        (Path(tmp) / "source.wav").replace(target)
    size = sf.info(target).frames
    if not 0 < size <= MAX_FRAMES:
        target.unlink(missing_ok=True)
        raise HTTPException(400, "Scegli una registrazione non vuota di massimo quattro ore.")
    return Clip(source=token, start=0, length=size)


def join(clips, folder, target, stop):
    with sf.SoundFile(target, "w", RATE, 2, subtype="PCM_16") as out:
        for i, clip in enumerate(clips):
            path = folder / f"{clip.source}.wav"
            if not path.is_file():
                raise HTTPException(400, "Audio sorgente mancante.")
            with sf.SoundFile(path) as src:
                if clip.start + clip.length > len(src):
                    raise HTTPException(400, "Intervallo fuori traccia.")
                for pos in range(0, clip.length, BLOCK):
                    check(stop)
                    n = min(BLOCK, clip.length - pos)
                    src.seek(clip.start + (clip.length - pos - n if clip.reverse else pos))
                    block = src.read(n, dtype="float32", always_2d=True)
                    if clip.reverse:
                        block = block[::-1]
                    x = np.arange(pos, pos + n)
                    gains = clip.gain + (clip.endGain - clip.gain) * x / max(1, clip.length - 1)
                    # Rampe di 3 ms sulle giunzioni discontinue, senza accorciare la timeline.
                    fade = min(132, clip.length // 2)
                    if fade and i and not continuous(clips[i - 1], clip):
                        gains *= np.minimum(1, x / fade)
                    if fade and i + 1 < len(clips) and not continuous(clip, clips[i + 1]):
                        gains *= np.minimum(1, (clip.length - 1 - x) / fade)
                    out.write(np.clip(block * gains[:, None], -1, 1))


def continuous(a, b):
    return (
        a.source == b.source
        and a.reverse == b.reverse
        and a.endGain == b.gain
        and (b.start + b.length == a.start if a.reverse else a.start + a.length == b.start)
    )


def transpose(src, dest, steps, frames, stop):
    ratio = 2 ** (steps / 12)
    # Alcune distribuzioni di FFmpeg non includono librubberband.
    for effect in (
        f"rubberband=pitch={ratio}:channels=together",
        f"asetrate={round(RATE * ratio)},aresample={RATE},atempo={1 / ratio}",
    ):
        if ffmpeg(
            [
                "-i",
                src,
                "-af",
                effect + f",apad,atrim=end_sample={frames}",
                "-c:a",
                "pcm_s16le",
                dest,
            ],
            stop,
        ):
            return
    raise HTTPException(400, "Trasposizione non riuscita. Controlla FFmpeg.")


def envelope(path, stop):
    peaks = []
    levels = []
    with sf.SoundFile(path) as audio:
        hop = max(220, (len(audio) + 39999) // 40000)
        for block in audio.blocks(hop * 128, dtype="float32", always_2d=True):
            check(stop)
            samples = np.abs(block).max(axis=1)
            samples = np.pad(samples, (0, -len(samples) % hop)).reshape(-1, hop)
            peaks.extend(np.rint(samples.max(axis=1) * 1000).astype(int).tolist())
            levels.extend(
                np.rint(10 * np.log10(1e-10 + (samples**2).mean(axis=1))).astype(int).tolist()
            )
    return dict(hop=hop, peaks=peaks, levels=levels)


def render(folder, edit, title, stop, previous=None):
    size = sum(c.length for c in edit.clips)
    if (
        size > MAX_FRAMES
        or edit.cuts != sorted(set(edit.cuts))
        or any(not 0 < x < size for x in edit.cuts)
    ):
        raise HTTPException(400, "Controlla le divisioni e la durata massima di quattro ore.")
    rev = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        raw = Path(tmp) / "mix.wav"
        audio = Path(tmp) / "audio.wav"
        # Dividere per lo ZIP cambia solo i confini. Non ricalcolare l'audio trasposto.
        data = edit.model_dump()
        same = previous and all(previous["edit"][key] == data[key] for key in ("clips", "pitch"))
        if same:
            source = folder / f"mix-{previous['rev']}.wav"
            shape = {k: previous[k] for k in ("peaks", "levels", "hop")}
        elif (
            len(edit.clips) == 1
            and not edit.pitch
            and edit.clips[0] == Clip(source=edit.clips[0].source, start=0, length=size)
            and (folder / f"{edit.clips[0].source}.wav").is_file()
            and sf.info(folder / f"{edit.clips[0].source}.wav").frames == size
        ):
            source = folder / f"{edit.clips[0].source}.wav"
            shape = envelope(source, stop)
        else:
            join(edit.clips, folder, raw, stop)
            if edit.pitch:
                transpose(raw, audio, edit.pitch, size, stop)
            else:
                raw.rename(audio)
            source = audio
            shape = envelope(audio, stop)
        if source != audio:
            try:
                audio.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, audio)
        state = dict(
            id=folder.name,
            title=title,
            rev=rev,
            edit=data,
            original=previous.get("original") if previous else data,
            **shape,
        )
        metadata = Path(tmp) / "state.json"
        metadata.write_text(json.dumps(state), encoding="utf-8")
        check(stop)
        audio.replace(folder / f"mix-{rev}.wav")
        metadata.replace(folder / "state.json")
    for old in folder.glob("mix-*.wav"):
        if old.name != f"mix-{rev}.wav":
            try:
                old.unlink()
            except OSError:
                pass  # In riproduzione su Windows, riprovare al prossimo salvataggio.
    return state


AudioFormat = Literal["wav", "flac", "mp3"]
MEDIA = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}


def encode(wav, fmt, bitrate, stop):
    if fmt == "wav":
        return wav
    if bitrate not in (128, 192, 256, 320):
        raise HTTPException(400, "Bitrate MP3 non valido.")
    target = wav.with_suffix("." + fmt)
    codec = ["-c:a", "flac"] if fmt == "flac" else ["-c:a", "libmp3lame", "-b:a", f"{bitrate}k"]
    if not ffmpeg(["-i", wav, *codec, target], stop):
        raise HTTPException(400, "Conversione audio non riuscita. Controlla FFmpeg.")
    wav.unlink()
    return target


def archive(path, cuts, stop, fmt="wav", bitrate=320):
    tmp = Path(tempfile.mkdtemp(dir=path.parent))
    try:
        result = tmp / "brani.zip"
        with sf.SoundFile(path) as src, zipfile.ZipFile(result, "w") as bundle:
            for i, end in enumerate([*cuts, len(src)], 1):
                wav = tmp / f"Brano {i:02}.wav"
                with sf.SoundFile(wav, "w", RATE, 2, subtype="PCM_16") as out:
                    while src.tell() < end:
                        check(stop)
                        out.write(src.read(min(BLOCK, end - src.tell()), dtype="int16"))
                track = encode(wav, fmt, bitrate, stop)
                bundle.write(track, track.name)
                track.unlink()
        return FileResponse(
            result, filename=result.name, background=BackgroundTask(shutil.rmtree, tmp, True)
        )
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


async def run_edit(jobs, request, fn):
    stop = threading.Event()

    def checked(cancel):
        check(cancel)
        return fn(cancel)

    future = asyncio.wrap_future(jobs.submit_edit(checked, stop))
    try:
        while not future.done():
            await asyncio.wait([future], timeout=0.2)
            if not future.done() and await request.is_disconnected():
                stop.set()
                if future.cancel():
                    raise HTTPException(409, "Operazione annullata.")
        return future.result()
    finally:
        stop.set()


def register_montage(app, jobs, root):
    def folder(key):
        if not re.fullmatch("[a-f0-9]{32}", key) or not (root / key / "state.json").is_file():
            raise HTTPException(404, "Montaggio non trovato.")
        return root / key

    def state(key):
        return json.loads((folder(key) / "state.json").read_text(encoding="utf-8"))

    @app.get("/api/edits")
    def library():
        items = []
        for path in sorted(
            root.glob("*/state.json"), key=lambda x: x.stat().st_mtime, reverse=True
        ):
            item = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                dict(
                    id=item["id"],
                    title=item["title"],
                    pitch=item["edit"]["pitch"],
                    frames=sum(c["length"] for c in item["edit"]["clips"]),
                )
            )
        return items

    @app.get("/api/edits/{key}")
    def load(key: str):
        return state(key)

    @app.post("/api/edits")
    async def create(request: Request, file: UploadFile):
        def task(stop):
            dest = root / uuid.uuid4().hex
            dest.mkdir(parents=True)
            try:
                clip = decode(file, dest, stop)
                return render(dest, Edit(clips=[clip]), Path(file.filename or "Prova").stem, stop)
            except BaseException:
                shutil.rmtree(dest, ignore_errors=True)
                raise

        return await run_edit(jobs, request, task)

    @app.post("/api/edits/{key}/append")
    async def append(key: str, rev: str, request: Request, file: UploadFile):
        def task(stop):
            current = latest(key, rev)
            dest = folder(key)
            if len(current["edit"]["clips"]) >= 5000:
                raise HTTPException(400, "Troppi frammenti nel montaggio.")
            clip = decode(file, dest, stop)
            try:
                edit = Edit.model_validate(current["edit"])
                edit.clips.append(clip)
                return render(dest, edit, current["title"], stop, current)
            except BaseException:
                (dest / f"{clip.source}.wav").unlink(missing_ok=True)
                raise

        return await run_edit(jobs, request, task)

    def latest(key, rev):
        current = state(key)
        if current["rev"] != rev:
            raise HTTPException(409, "Montaggio aggiornato altrove. Riaprilo dalla libreria.")
        return current

    @app.put("/api/edits/{key}")
    async def save(key: str, rev: str, edit: Edit, request: Request):
        def task(stop):
            current = latest(key, rev)
            return render(folder(key), edit, current["title"], stop, current)

        return await run_edit(jobs, request, task)

    @app.get("/api/edits/{key}/beats")
    async def beats(key: str, rev: str, request: Request):
        def task(stop):
            import librosa

            latest(key, rev)
            path = folder(key) / f"mix-{rev}.wav"
            # Limit peak memory even on long rehearsal recordings.
            frames = []
            with sf.SoundFile(path) as audio:
                sample_rate = 22050
                block = RATE * 120
                for start in range(0, len(audio), block):
                    check(stop)
                    origin = max(0, start - 5 * RATE)
                    audio.seek(origin)
                    samples = audio.read(block + 10 * RATE, dtype="float32", always_2d=True)
                    mono = samples.mean(axis=1)
                    if len(mono) < RATE or not mono.any():
                        continue
                    onset = librosa.onset.onset_strength(
                        y=librosa.resample(mono, orig_sr=RATE, target_sr=sample_rate),
                        sr=sample_rate, hop_length=256, aggregate=np.mean,
                    )
                    times = librosa.beat.beat_track(
                        onset_envelope=onset, sr=sample_rate, hop_length=256, units="time",
                    )[1]
                    for t in times:
                        frame = origin + round(float(t) * RATE)
                        if start <= frame < min(start + block, len(audio)) and (
                            not frames or frame - frames[-1] > RATE * 0.15
                        ):
                            frames.append(frame)
            if len(frames) < 3:
                raise HTTPException(400, "Pulsazione non rilevata. Prova con un tratto più ritmico.")
            return {"frames": frames, "bpm": round(60 * RATE / float(np.median(np.diff(frames))), 1)}

        return await run_edit(jobs, request, task)

    @app.get("/api/edits/{key}/peaks")
    def peaks(key: str, rev: str, start: int, end: int, hop: int | None = None):
        latest(key, rev)
        with sf.SoundFile(folder(key) / f"mix-{rev}.wav") as audio:
            if not 0 <= start < end <= len(audio) or end - start > 4_000_000:
                raise HTTPException(400, "Intervallo audio non valido.")
            if hop is not None and not 1 <= hop <= 4_000_000:
                raise HTTPException(400, "Passo non valido.")
            if hop and end - start > hop * 150_000:
                raise HTTPException(400, "Troppi campioni richiesti.")
            audio.seek(start)
            values = np.abs(audio.read(end - start, dtype="float32", always_2d=True)).max(axis=1)
            if hop:
                # Fixed sample boundaries let adjacent views reuse the same peaks.
                peaks = np.maximum.reduceat(values, np.arange(0, len(values), hop))
                return Response(peaks.astype("<f4").tobytes(), media_type="application/octet-stream")
            bins = min(len(values), 2400)
            return np.maximum.reduceat(values, np.arange(bins) * len(values) // bins).tolist()

    @app.get("/api/edits/{key}/audio")
    def listen(key: str, rev: str):
        latest(key, rev)
        return FileResponse(
            folder(key) / f"mix-{rev}.wav",
            media_type="audio/wav",
        )

    @app.get("/api/edits/{key}/selection")
    async def selection(key: str, rev: str, start: int, end: int, request: Request,
                        fmt: AudioFormat = "wav", bitrate: int = 320):
        def task(stop):
            latest(key, rev)
            dest = folder(key)
            with sf.SoundFile(dest / f"mix-{rev}.wav") as audio:
                if not 0 <= start < end <= len(audio):
                    raise HTTPException(400, "Selezione fuori traccia.")
                tmp = Path(tempfile.mkdtemp(dir=dest))
                try:
                    path = tmp / "selezione.wav"
                    audio.seek(start)
                    with sf.SoundFile(path, "w", RATE, 2, subtype="PCM_16") as out:
                        while audio.tell() < end:
                            check(stop)
                            out.write(audio.read(min(BLOCK, end - audio.tell()), dtype="int16"))
                    return FileResponse(
                        encode(path, fmt, bitrate, stop),
                        media_type=MEDIA[fmt],
                        background=BackgroundTask(shutil.rmtree, tmp, True),
                    )
                except BaseException:
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise

        return await run_edit(jobs, request, task)

    @app.get("/api/edits/{key}/zip")
    async def zip_parts(key: str, rev: str, request: Request,
                        fmt: AudioFormat = "wav", bitrate: int = 320):
        def task(stop):
            current = latest(key, rev)
            return archive(folder(key) / f"mix-{rev}.wav", current["edit"]["cuts"], stop, fmt, bitrate)

        return await run_edit(jobs, request, task)

    @app.delete("/api/edits/{key}")
    async def delete(key: str, request: Request):
        return await run_edit(jobs, request, lambda _: shutil.rmtree(folder(key)))
