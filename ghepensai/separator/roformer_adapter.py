"""
GhePensAI Studio v3.0 — Smart Audio Separator (2-Stem SOTA & 6-Stem On-Demand)
==============================================================================
Ottimizzazione architetturale v3.0:
  - Per il **Canzoniere (Fase 1)** esegue un solo passaggio 2-stem (`vocals` + `instrumental`):
      * Tier STUDIO:   `Mel-Band RoFormer` (isolamento vocale SOTA, zero bleeding).
      * Tier PORTABLE: `Kim_Vocal_2.onnx` (ONNX veloce, leggero su CPU/DirectML).
  - Per il **Mini-Mixer (Fase 2) e Spartiti (Fase 3)** espone `separate_6stems()`
    on-demand (`BS-Roformer-SW.ckpt` su GPU Studio / `htdemucs_6s` fallback).
  - Fallback trasparente su `DemucsAdapter("htdemucs")` se `audio-separator` non
    è disponibile o i pesi non sono scaricabili offline.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from ghepensai import config
from ghepensai.hardware import (
    AcceleratorType,
    HardwareBackendManager,
    PerformanceTier,
)
from ghepensai.models import SeparatedTracks
from ghepensai.separator.audio_io import AudioInfo

logger = logging.getLogger(__name__)


class SmartAudioSeparator:
    """Separatore audio adattivo 2-stem (Canzoniere) e 6-stem (Mixer/Spartiti)."""

    def __init__(
        self,
        cache_dir: Path = config.CACHE_DIR,
        models_dir: Path = config.MODELS_DIR / "audio_separator",
    ) -> None:
        self.cache_dir = Path(cache_dir) / "stems_v3"
        self.models_dir = Path(models_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    # ── Fase 1: 2-Stem Veloce & Pulitissimo per il Canzoniere ─────────────

    def separate_for_songbook(
        self,
        audio_info: AudioInfo,
        tier: Optional[str | PerformanceTier] = None,
    ) -> SeparatedTracks:
        """
        Estrae `vocals.wav` e `instrumental.wav` in un singolo passaggio SOTA.
        """
        resolved_tier = HardwareBackendManager.resolve_tier(tier)
        model_filename = (
            config.ROFORMER_STUDIO_2STEM
            if resolved_tier == PerformanceTier.STUDIO
            else config.MDX_PORTABLE_2STEM
        )
        model_tag = "roformer2s" if resolved_tier == PerformanceTier.STUDIO else "mdx2s"
        stem_dir = self._stem_cache_dir(audio_info, model_tag)

        cached = self._check_2stem_cache(stem_dir, audio_info)
        if cached is not None:
            logger.info("✓ Cache hit 2-stem (%s): %s", model_tag, stem_dir.name)
            return cached

        t0 = time.perf_counter()
        logger.info(
            "━━━━ Smart 2-Stem Separation (%s | tier=%s) ━━━━  File: %s",
            model_filename,
            resolved_tier.value,
            audio_info.original_path.name,
        )

        try:
            vocals_path, inst_path = self._run_audio_separator_2stem(
                audio_info=audio_info,
                model_filename=model_filename,
                stem_dir=stem_dir,
            )
            elapsed = time.perf_counter() - t0
            logger.info("✓ Separazione 2-stem completata in %.1fs", elapsed)
            return SeparatedTracks(
                vocals_path=str(vocals_path),
                accompaniment_path=str(inst_path),
                sample_rate=audio_info.sample_rate,
                duration_seconds=audio_info.duration_seconds,
                source_path=str(audio_info.original_path),
            )
        except Exception as exc:
            logger.warning(
                "⚠ audio-separator (%s) fallito (%s) — fallback a HTDemucs 4-stem...",
                model_filename,
                exc,
            )
            return self._fallback_demucs_4stem(audio_info)

    # ── Fase 2 / Fase 3 Hook: 6-Stem On-Demand ────────────────────────────

    def separate_6stems(
        self,
        audio_info: AudioInfo,
        tier: Optional[str | PerformanceTier] = None,
    ) -> SeparatedTracks:
        """
        Estrae 6 tracce (vocals, drums, bass, guitar, piano, other) on-demand
        per il Mini-Mixer da Sala Prove (Fase 2) e gli Spartiti/Tab (Fase 3).
        """
        resolved_tier = HardwareBackendManager.resolve_tier(tier)
        if resolved_tier == PerformanceTier.STUDIO:
            stem_dir = self._stem_cache_dir(audio_info, "roformer6s")
            expected_names = ("vocals", "drums", "bass", "guitar", "piano", "other")
            if all((stem_dir / f"{n}.wav").exists() for n in expected_names):
                return self._build_6stem_tracks(stem_dir, audio_info)
            try:
                self._run_audio_separator_6stem(
                    audio_info=audio_info,
                    model_filename=config.ROFORMER_STUDIO_6STEM,
                    stem_dir=stem_dir,
                )
                return self._build_6stem_tracks(stem_dir, audio_info)
            except Exception as exc:
                logger.warning("BS-RoFormer-SW 6-stem fallito (%s), fallback htdemucs_6s.", exc)

        from ghepensai.separator.demucs_adapter import DemucsAdapter

        adapter = DemucsAdapter(model_name="htdemucs_6s", cache_dir=config.CACHE_DIR)
        try:
            return adapter.separate(audio_info)
        finally:
            adapter.clear_model()

    # ── Esecuzione `audio-separator` ──────────────────────────────────────

    def _run_audio_separator_2stem(
        self,
        audio_info: AudioInfo,
        model_filename: str,
        stem_dir: Path,
    ) -> tuple[Path, Path]:
        from audio_separator.separator import Separator  # type: ignore[import]

        stem_dir.mkdir(parents=True, exist_ok=True)
        hw = HardwareBackendManager.detect_profile()

        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(self.models_dir),
            output_dir=str(stem_dir),
            output_format="WAV",
            output_single_stem=None,
            sample_rate=audio_info.sample_rate,
            use_soundfile=True,
            use_autocast=(hw.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA)),
            use_directml=(hw.accelerator == AcceleratorType.DIRECTML),
        )
        try:
            sep.load_model(model_filename=model_filename)
            out_files = sep.separate(str(audio_info.wav_path))
        finally:
            del sep
            HardwareBackendManager.clear_memory()

        vocals_out = stem_dir / "vocals.wav"
        inst_out = stem_dir / "instrumental.wav"

        produced_paths: list[Path] = []
        for f in out_files or []:
            p = Path(f)
            if not p.is_absolute():
                p = stem_dir / p
            if p.exists():
                produced_paths.append(p)

        for p in produced_paths:
            low = p.name.lower()
            if "(vocals)" in low or "vocal" in low and "no_vocal" not in low and "instrumental" not in low:
                p.replace(vocals_out)
            elif "(instrumental)" in low or "no_vocal" in low or "inst" in low or "(other)" in low:
                p.replace(inst_out)

        if not vocals_out.exists() or not inst_out.exists():
            raise RuntimeError(
                f"audio-separator non ha prodotto entrambe le stem 2-stem attese: {produced_paths}"
            )

        return vocals_out, inst_out

    def _run_audio_separator_6stem(
        self,
        audio_info: AudioInfo,
        model_filename: str,
        stem_dir: Path,
    ) -> None:
        from audio_separator.separator import Separator  # type: ignore[import]

        stem_dir.mkdir(parents=True, exist_ok=True)
        hw = HardwareBackendManager.detect_profile()

        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(self.models_dir),
            output_dir=str(stem_dir),
            output_format="WAV",
            output_single_stem=None,
            sample_rate=audio_info.sample_rate,
            use_soundfile=True,
            use_autocast=(hw.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA)),
            use_directml=(hw.accelerator == AcceleratorType.DIRECTML),
        )
        try:
            sep.load_model(model_filename=model_filename)
            out_files = sep.separate(str(audio_info.wav_path))
        finally:
            del sep
            HardwareBackendManager.clear_memory()

        for f in out_files or []:
            p = Path(f)
            if not p.is_absolute():
                p = stem_dir / p
            if not p.exists():
                continue
            low = p.name.lower()
            for stem_key in ("vocals", "drums", "bass", "guitar", "piano", "other"):
                if f"({stem_key})" in low or low.endswith(f"_{stem_key}.wav"):
                    p.replace(stem_dir / f"{stem_key}.wav")
                    break

    def _fallback_demucs_4stem(self, audio_info: AudioInfo) -> SeparatedTracks:
        """Fallback pulito su HTDemucs 4-stem costruendo un instrumental.wav (bass+other+drums)."""
        from ghepensai.separator.demucs_adapter import DemucsAdapter

        adapter = DemucsAdapter(model_name="htdemucs", cache_dir=config.CACHE_DIR)
        try:
            tracks = adapter.separate(audio_info)
        finally:
            adapter.clear_model()

        # Costruisce un mix armonico pulito (bass + other) come accompaniment_path
        # se bass_path è presente, per massimizzare la qualità degli accordi nel fallback.
        try:
            other_p = Path(tracks.accompaniment_path)
            inst_p = other_p.parent / "instrumental_harmonic.wav"
            if not inst_p.exists() and tracks.bass_path and Path(tracks.bass_path).exists():
                o_sig, sr = sf.read(str(other_p), dtype="float32", always_2d=True)
                b_sig, _ = sf.read(str(tracks.bass_path), dtype="float32", always_2d=True)
                n = min(len(o_sig), len(b_sig))
                mix = o_sig[:n] + b_sig[:n]
                peak = float(np.abs(mix).max())
                if peak > 0.98:
                    mix = mix * (0.98 / peak)
                sf.write(str(inst_p), mix, samplerate=sr, subtype="PCM_16")
            if inst_p.exists():
                tracks.accompaniment_path = str(inst_p)
        except Exception as exc:
            logger.debug("Impossibile creare instrumental_harmonic.wav nel fallback: %s", exc)

        return tracks

    # ── Cache & Builders ──────────────────────────────────────────────────

    def _stem_cache_dir(self, audio_info: AudioInfo, model_tag: str) -> Path:
        hash_input = f"{audio_info.original_path}_{model_tag}"
        path_hash = hashlib.md5(hash_input.encode()).hexdigest()[:10]
        stem_name = audio_info.original_path.stem[:24]
        return self.cache_dir / f"{stem_name}_{path_hash}"

    def _check_2stem_cache(
        self, stem_dir: Path, audio_info: AudioInfo
    ) -> Optional[SeparatedTracks]:
        vocals_p = stem_dir / "vocals.wav"
        inst_p = stem_dir / "instrumental.wav"
        if (
            vocals_p.exists()
            and vocals_p.stat().st_size > 0
            and inst_p.exists()
            and inst_p.stat().st_size > 0
        ):
            return SeparatedTracks(
                vocals_path=str(vocals_p),
                accompaniment_path=str(inst_p),
                sample_rate=audio_info.sample_rate,
                duration_seconds=audio_info.duration_seconds,
                source_path=str(audio_info.original_path),
            )
        return None

    @staticmethod
    def _build_6stem_tracks(stem_dir: Path, audio_info: AudioInfo) -> SeparatedTracks:
        def _opt(name: str) -> Optional[str]:
            p = stem_dir / f"{name}.wav"
            return str(p) if p.exists() and p.stat().st_size > 0 else None

        return SeparatedTracks(
            vocals_path=str(stem_dir / "vocals.wav"),
            accompaniment_path=str(stem_dir / "other.wav"),
            drums_path=_opt("drums"),
            bass_path=_opt("bass"),
            guitar_path=_opt("guitar"),
            piano_path=_opt("piano"),
            sample_rate=audio_info.sample_rate,
            duration_seconds=audio_info.duration_seconds,
            source_path=str(audio_info.original_path),
        )
