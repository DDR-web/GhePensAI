"""Trascrizioni locali. Solo il worker pubblica cartelle complete."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response

from ghepensai.hardware import HardwareBackendManager
from ghepensai.notation.tablature import TUNINGS, detect_tuning, fingering, text_tab
from ghepensai.separator.audio_io import SUPPORTED_FORMATS
from ghepensai.server.jobs import PipelineJobManager


def _focus_preview(mix_path: Path, stem_path: Path, target: Path, db: int = 6) -> None:
    """Rinforza lo strumento già presente nel mix, senza alterare gli originali."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    # Mantieni il raddoppio esatto per le anteprime +6 dB già salvate.
    extra = 1.0 if db == 6 else 10 ** (db / 20) - 1
    with sf.SoundFile(mix_path) as mix, sf.SoundFile(stem_path) as stem:
        rate = mix.samplerate

        def blocks():
            mix.seek(0)
            # Blocchi di secondi interi: stessa origine temporale anche a rate diversi.
            for second, audio in enumerate(mix.blocks(4 * rate, dtype="float32", always_2d=True)):
                start = second * 4
                pad = int(rate != stem.samplerate)
                first = max(0, start - pad)
                if first * stem.samplerate < len(stem):
                    stem.seek(first * stem.samplerate)
                    part = stem.read((4 + 2 * pad) * stem.samplerate, dtype="float32", always_2d=True)
                    if pad:
                        # Margine su entrambi i lati per il filtro di ricampionamento.
                        part = resample_poly(part, rate, stem.samplerate, axis=0)
                    offset = (start - first) * rate
                    part = part[offset:offset + len(audio)]
                    if part.shape[1] != mix.channels:
                        part = part.mean(axis=1, keepdims=True)
                    audio[:len(part)] += part * extra
                yield audio

        # Un solo guadagno per tutto il brano evita salti di livello tra blocchi.
        peak = max((float(np.max(np.abs(block))) for block in blocks()), default=0)
        ceiling = 10 ** (-0.5 / 20)
        gain = ceiling / max(ceiling, peak)
        with sf.SoundFile(target, "w", rate, mix.channels, subtype="PCM_16") as out:
            for block in blocks():
                out.write(block * gain)


def register_scores(app: FastAPI, jobs: PipelineJobManager) -> None:
    root = jobs.store.projects_dir / "_scores"
    from .sheet_import import register_import

    register_import(app, jobs, root)
    preview_lock = Lock()

    def folder(score_id: str) -> Path:
        if (
            not re.fullmatch(r"[a-f0-9]{32}", score_id)
            or not (root / score_id / "score.json").is_file()
        ):
            raise HTTPException(404, "Trascrizione non trovata")
        return root / score_id

    @app.get("/api/scores")
    def list_scores():
        items = []
        for path in root.glob("[0-9a-f]*/summary.json"):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return {"scores": sorted(items, key=lambda x: x["created_at"], reverse=True)}

    def read_score(score_id: str):
        return json.loads((folder(score_id) / "score.json").read_text(encoding="utf-8"))

    def resolve_tuning_key(score: dict, tuning: str | None) -> str:
        key = tuning or score.get("tuning") or detect_tuning(score.get("notes", []))
        if key not in TUNINGS:
            raise HTTPException(422, "Accordatura non supportata")
        return key

    @app.get("/api/scores/{score_id}")
    def get_score(score_id: str):
        score = read_score(score_id)
        score["has_mix"] = (folder(score_id) / "mix.wav").is_file()
        if not score.get("tuning"):
            score["tuning"] = detect_tuning(score.get("notes", []))
        score["tabs"] = {
            key: dict(name=t.name, labels=t.labels, positions=fingering(score["notes"], t))
            for key, t in TUNINGS.items()
        }
        return score

    @app.get("/api/scores/{score_id}/tab")
    def tab(score_id: str, tuning: str | None = None):
        score = read_score(score_id)
        key = resolve_tuning_key(score, tuning)
        data = text_tab(score, TUNINGS[key])
        return PlainTextResponse(
            data,
            headers={"Content-Disposition": f'attachment; filename="basso-{score_id[:8]}-{key}.txt"'},
        )

    def measured_score(score_id: str, tuning: str | None):
        score = read_score(score_id)
        key = resolve_tuning_key(score, tuning)
        if not score.get("rhythm"):
            raise HTTPException(409, "Griglia ritmica assente. Ricalcola note e battute.")
        return score, TUNINGS[key], key

    @app.get("/api/scores/{score_id}/gp5")
    def export_gp5(score_id: str, tuning: str | None = None):
        from ghepensai.notation.gp5 import gp5

        score, target, key = measured_score(score_id, tuning)
        return Response(
            gp5(score, target),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="basso-{score_id[:8]}-{key}.gp5"'},
        )

    @app.get("/api/scores/{score_id}/musicxml")
    def export_musicxml(score_id: str, tuning: str | None = None):
        from ghepensai.notation.musicxml import musicxml

        score, target, key = measured_score(score_id, tuning)
        return Response(
            musicxml(score, target),
            media_type="application/vnd.recordare.musicxml+xml",
            headers={"Content-Disposition": f'attachment; filename="basso-{score_id[:8]}-{key}.musicxml"'},
        )

    @app.get("/api/scores/{score_id}/mix")
    def mix(score_id: str, focus: bool = False, db: int = 6):
        path = folder(score_id) / "mix.wav"
        if not path.is_file():
            raise HTTPException(404, "Brano intero non disponibile")
        if focus:
            if db not in (3, 6, 9, 12):
                raise HTTPException(422, "Focus disponibile a +3, +6, +9 o +12 dB")
            preview = path.with_name("focus-bass.wav" if db == 6 else f"focus-bass-{db}.wav")
            # Le richieste Range del player condividono la stessa anteprima completa.
            with preview_lock:
                if not preview.is_file():
                    temp = path.with_name(f".focus-{uuid.uuid4().hex}.wav")
                    try:
                        _focus_preview(path, path.with_name("bass.wav"), temp, db)
                        temp.replace(preview)
                    finally:
                        temp.unlink(missing_ok=True)
            path = preview
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/scores/{score_id}/audio")
    def audio(score_id: str):
        return FileResponse(folder(score_id) / "bass.wav", media_type="audio/wav")

    @app.get("/api/scores/{score_id}/midi")
    def midi(score_id: str):
        return FileResponse(
            folder(score_id) / "bass.mid",
            media_type="audio/midi",
            filename=f"basso-{score_id[:8]}.mid",
        )

    @app.delete("/api/scores/{score_id}")
    def delete_score(score_id: str):
        shutil.rmtree(folder(score_id))
        return {"deleted": True}

    @app.post("/api/scores/transcribe")
    def submit(
        source: Literal["mix", "bass", "mixer", "saved"] = Form(...),
        neural_beats: bool = Form(True),
        instrument: Literal["bass"] = Form("bass"),
        tier: Literal["auto", "studio", "portable"] = Form("auto"),
        session_id: str = Form(""),
        file: UploadFile | None = File(None),
    ):
        score_id = uuid.uuid4().hex
        stage = root / f".{score_id}"
        rhythm_path = mix_path = None
        if source == "saved":
            if file:
                raise HTTPException(400, "Seleziona solo una trascrizione")
            path = folder(session_id) / "bass.wav"
            mix_path = path.with_name("mix.wav")
            if mix_path.is_file():
                rhythm_path = mix_path
            title = read_score(session_id)["title"]
            tier_used = None
        elif source == "mixer":
            if file or not re.fullmatch(r"[\w-]+", session_id):
                raise HTTPException(400, "Seleziona una sessione Mixer")
            session = jobs.mixer_store.get(session_id)
            if not session or not Path(session.stems.get("bass", "")).is_file():
                raise HTTPException(404, "Stem di basso non disponibile nella sessione")
            path = Path(session.stems["bass"])
            title = session.title
            if session.source_audio:
                mix_path = Path(session.source_audio)
            for candidate in (session.source_audio, session.stems.get("drums")):
                if candidate and Path(candidate).is_file() and Path(candidate).suffix.lower() == ".wav":
                    rhythm_path = Path(candidate)
                    break
            tier_used = session.tier_used
        else:
            if not file or session_id:
                raise HTTPException(400, "Seleziona un file audio")
            name = Path(file.filename or "")
            if name.suffix.lower() not in SUPPORTED_FORMATS or not file.size:
                raise HTTPException(400, "Formato audio non supportato o file vuoto")
            path = stage / ("input" + name.suffix.lower())
            title = name.stem
            tier_used = HardwareBackendManager.resolve_tier(tier).value
        stage.mkdir(parents=True)
        try:
            if file:
                with path.open("wb") as stream:
                    shutil.copyfileobj(file.file, stream)
            job_id = jobs.submit_score(score_id, path, title, source, tier_used, stage,
                                       rhythm_path, neural_beats, mix_path)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return {"job_id": job_id, "score_id": score_id}


def run_bass(path, title, source, tier, stage, score_id, check, report,
             rhythm_path=None, neural_beats=True, mix_path=None):
    from datetime import datetime, timezone

    import soundfile as sf

    from ghepensai.chord_detector.bpm import BPMAnalyzer
    from ghepensai.notation.rhythm import quantize
    from ghepensai.notation.bass import transcribe
    from ghepensai.notation.midi import write_midi
    from ghepensai.separator.audio_io import load_audio
    from ghepensai.separator.roformer_adapter import SmartAudioSeparator

    work = stage / "work"
    work.mkdir()
    engine = "mixer" if source == "mixer" else "isolated"
    report("load", 0.05, "Preparazione audio…")
    if source == "mix":
        info = load_audio(path, cache_dir=work)
        check()
        report("separation", 0.12, "Separazione del basso · " + tier.upper())
        try:
            stems, engine = SmartAudioSeparator(
                cache_dir=work, allow_fallback=False
            ).separate_6stems(info, tier=tier)
        finally:
            HardwareBackendManager.clear_memory()
        check()
        if "bass" not in stems:
            raise ValueError("Il separatore non ha prodotto lo stem di basso")
        stem = Path(stems["bass"])
        rhythm_path = mix_path = info.wav_path
    elif path.suffix.lower() == ".wav":
        stem = path
    else:
        stem = load_audio(path, cache_dir=work, normalize=False).wav_path
    check()
    if mix_path and mix_path.is_file() and mix_path.suffix.lower() in SUPPORTED_FORMATS:
        if mix_path.suffix.lower() != ".wav":
            mix_path = load_audio(mix_path, cache_dir=work, normalize=False).wav_path
        shutil.copyfile(mix_path, stage / "mix.wav")
        check()
    start = 0.60 if source == "mix" else 0.10
    analyzer = BPMAnalyzer()
    analyzer.use_beat_this &= neural_beats
    report("beats", start, "Analisi delle pulsazioni e degli inizi di battuta…")
    try:
        tempo = analyzer.analyze_file(str(rhythm_path or stem))
    finally:
        HardwareBackendManager.clear_memory()
    check()
    start += 0.13

    def progress(fraction):
        report(
            "pitch", start + (0.94 - start) * fraction, f"Trascrizione basso · pYIN {fraction:.0%}"
        )

    progress(0)
    audio, rate = sf.read(stem, dtype="float32")
    check()
    sf.write(stage / "bass.wav", audio, rate, subtype="PCM_16")
    performance = transcribe(audio, rate, check=check, progress=progress)
    check()
    report("export", 0.96, "Quantizzazione della TAB e salvataggio MIDI…")
    rhythm = quantize(performance, tempo.beat_times, tempo.downbeat_times, tempo.engine)
    check()
    if rhythm is None and tempo.engine == "Beat This!":
        report("export", 0.97, "Griglia incerta, verifica del ritmo con librosa…")
        fallback = BPMAnalyzer(use_beat_this=False).analyze_file(str(rhythm_path or stem))
        check()
        rhythm = quantize(performance, fallback.beat_times, fallback.downbeat_times, fallback.engine)
    write_midi(performance, stage / "bass.mid")
    detected_tuning = detect_tuning(performance.notes)
    summary = dict(
        score_id=score_id,
        title=title,
        instrument="bass",
        source=source,
        tier_used=tier if source != "bass" else None,
        separation_engine=engine,
        tuning=detected_tuning,
        duration=performance.duration,
        note_count=len(performance.notes),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    for name, result in (("summary", summary), ("score", {**summary, **asdict(performance), "rhythm": rhythm})):
        (stage / f"{name}.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    if source in ("mix", "bass"):
        path.unlink()
    shutil.rmtree(work)
    check()
