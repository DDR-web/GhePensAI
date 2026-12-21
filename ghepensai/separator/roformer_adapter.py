"""
GhePensAI Studio v3.0 — Smart Audio Separator (2-Stem SOTA & 6-Stem On-Demand)
==============================================================================
Ottimizzazione architetturale v3.0:
  - Per il **Canzoniere (Fase 1)** esegue un solo passaggio 2-stem (`vocals` + `instrumental`):
      * Tier STUDIO:   `Mel-Band RoFormer` (isolamento vocale SOTA, zero bleeding).
      * Tier PORTABLE: `Kim_Vocal_2.onnx` (ONNX veloce, leggero su CPU/DirectML).
  - Per il **Mixer (Fase 2) e Spartiti (Fase 3)** espone `separate_6stems()`
    on-demand (`BS-Roformer-SW.ckpt` su GPU Studio / `htdemucs_6s` fallback).
  - Fallback trasparente su `DemucsAdapter("htdemucs")` se `audio-separator` non
    è disponibile o i pesi non sono scaricabili offline.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from ghepensai import config
from ghepensai.hardware import (
    AcceleratorType,
    HardwareBackendManager,
    PerformanceTier,
)
from ghepensai.models import SeparatedTracks
from ghepensai.separator.audio_io import AudioInfo
from ghepensai.utils import ensure_ffmpeg_in_path

logger = logging.getLogger(__name__)

STUDIO_CUDA_MIN_VRAM_GB = 3.5
STUDIO_FORCE_CPU_ENV = "GHEPENSAI_STUDIO_FORCE_CPU"
EXPERIMENTAL_ROFORMER_CUDA_ENV = "GHEPENSAI_EXPERIMENTAL_ROFORMER_CUDA"

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def _studio_cuda_allowed(hw) -> bool:
    """
    Consente CUDA con autocast + fallback OOM su GPU NVIDIA >= 3.5 GiB (es. RTX 3050 4 GB)
    per tutti i modelli STUDIO RoFormer (6-stem, 2-stem, De-Reverb).
    Reversibile con `GHEPENSAI_STUDIO_FORCE_CPU=1` oppure `GHEPENSAI_EXPERIMENTAL_ROFORMER_CUDA=0`.
    """
    if hw.accelerator != AcceleratorType.CUDA or hw.vram_gb >= 7.5:
        return False
    if os.getenv(STUDIO_FORCE_CPU_ENV, "0").strip().lower() in _TRUTHY:
        return False
    exp_raw = os.getenv(EXPERIMENTAL_ROFORMER_CUDA_ENV, "").strip().lower()
    if exp_raw in _FALSY:
        return False
    return hw.vram_gb >= STUDIO_CUDA_MIN_VRAM_GB


def _is_cuda_oom(exc: BaseException | None) -> bool:
    """Riconosce errori CUDA Out-Of-Memory senza mascherare altri errori."""
    oom_types = tuple(
        t
        for t in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        )
        if isinstance(t, type)
    )
    if oom_types and isinstance(exc, oom_types):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cudnn" in msg)
    return False


def _cuda_vram_snapshot() -> tuple[Optional[float], Optional[float]]:
    """Restituisce (free_gib, total_gib) dalla GPU CUDA attiva, se disponibile."""
    try:
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return free_b / (1024 ** 3), total_b / (1024 ** 3)
    except Exception:
        pass
    return None, None


def _model_param_device(sep) -> str:
    """Legge il device reale dei parametri PyTorch caricati (non il provider ONNX)."""
    model_inst = getattr(sep, "model_instance", None)
    model_run = getattr(model_inst, "model_run", None)
    if model_run is not None and hasattr(model_run, "parameters"):
        try:
            first_param = next(model_run.parameters(), None)
            if first_param is not None:
                return str(first_param.device)
        except Exception:
            pass
    return str(getattr(sep, "torch_device", "unknown"))


def _cleanup_new_files(directory: Path, before: set[Path]) -> None:
    """Rimuove eventuali file parziali creati in `directory` da un tentativo fallito."""
    try:
        for path in list(directory.iterdir()):
            if path not in before and path.is_file():
                path.unlink(missing_ok=True)
    except Exception:
        pass


class SmartAudioSeparator:
    """Separatore audio adattivo 2-stem (Canzoniere) e 6-stem (Mixer/Spartiti)."""

    def __init__(
        self,
        cache_dir: Path = config.CACHE_DIR,
        models_dir: Path = config.MODELS_DIR / "audio_separator",
        *, allow_fallback: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "stems_v3"
        self.models_dir = Path(models_dir)
        self.allow_fallback = allow_fallback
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
    ) -> tuple[dict[str, str], str]:
        """
        Estrae 6 tracce (vocals, drums, bass, guitar, piano, other) on-demand
        per il Mixer (Fase 2) e gli Spartiti/Tab (Fase 3).

        Returns:
            `(stems_dict, engine_tag)` dove `stems_dict` mappa i nomi canonici
            (`vocals`, `guitar`, `bass`, `drums`, `piano`, `other`) ai file WAV su disco.
        """
        resolved_tier = HardwareBackendManager.resolve_tier(tier)
        expected_names = ("vocals", "drums", "bass", "guitar", "piano", "other")
        if resolved_tier == PerformanceTier.STUDIO:
            stem_dir = self._stem_cache_dir(audio_info, "roformer6s")
            if all((stem_dir / f"{n}.wav").exists() and (stem_dir / f"{n}.wav").stat().st_size > 0 for n in expected_names):
                logger.info("✓ Cache hit 6-stem (BS-RoFormer-SW): %s", stem_dir.name)
                return {n: str(stem_dir / f"{n}.wav") for n in expected_names}, "bs_roformer_6s"
            try:
                self._run_audio_separator_6stem(
                    audio_info=audio_info,
                    model_filename=config.ROFORMER_STUDIO_6STEM,
                    stem_dir=stem_dir,
                )
                found = {
                    n: str(stem_dir / f"{n}.wav")
                    for n in expected_names
                    if (stem_dir / f"{n}.wav").exists() and (stem_dir / f"{n}.wav").stat().st_size > 0
                }
                if len(found) >= 4:
                    return found, "bs_roformer_6s"
                raise RuntimeError(f"BS-RoFormer-SW ha prodotto solo {list(found.keys())}")
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(
                        "Separazione STUDIO fallita. Verifica il modello o prova PORTABLE. "
                        + str(exc)
                    ) from exc
                logger.warning("BS-RoFormer-SW 6-stem fallito (%s), fallback htdemucs_6s.", exc)

        from ghepensai.separator.demucs_adapter import DemucsAdapter

        adapter = DemucsAdapter(model_name="htdemucs_6s", cache_dir=self.cache_dir.parent)
        try:
            tracks = adapter.separate(audio_info)
        finally:
            adapter.clear_model()

        stems_map: dict[str, str] = {}
        mapping = {
            "vocals": tracks.vocals_path,
            "guitar": tracks.guitar_path,
            "bass": tracks.bass_path,
            "drums": tracks.drums_path,
            "piano": tracks.piano_path,
            "other": tracks.accompaniment_path,
        }
        for k, p in mapping.items():
            if p and Path(p).exists():
                stems_map[k] = str(p)
        return stems_map, "htdemucs_6s"

    def dereverb_stem(
        self,
        audio_path: str | Path,
        output_dir: Optional[Path] = None,
        tier: Optional[str | PerformanceTier] = None,
    ) -> tuple[Path, str]:
        """
        Asciuga il rimbombo da sala prove su uno stem (o traccia intera) usando
        `Mel-Band RoFormer De-Reverb` su GPU Studio, con fallback pulito su
        Pedalboard Room-Cleanup (highpass + noise gate adattivo) se offline/CPU.
        """
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"File audio per De-Reverb non trovato: {src}")

        resolved_tier = HardwareBackendManager.resolve_tier(tier)
        out_root = Path(output_dir) if output_dir else (src.parent / "dereverb")
        out_root.mkdir(parents=True, exist_ok=True)
        out_wav = out_root / f"{src.stem}_dry.wav"

        if out_wav.exists() and out_wav.stat().st_size > 1024:
            logger.info("✓ Cache hit De-Reverb: %s", out_wav.name)
            return out_wav, "cached"

        if resolved_tier == PerformanceTier.STUDIO:
            try:
                info = sf.info(str(src))
                out_files = self._run_studio_separator(
                    input_wav=src,
                    model_filename=config.ROFORMER_DEREVERB,
                    output_dir=out_root,
                    sample_rate=info.samplerate,
                    task_label="De-Reverb RoFormer",
                )

                dry_candidate: Optional[Path] = None
                extras: list[Path] = []
                for f in out_files or []:
                    p = Path(f)
                    if not p.is_absolute():
                        p = out_root / p
                    if not p.exists():
                        continue
                    low = p.name.lower()
                    if "noreverb" in low or "no_reverb" in low or "no reverb" in low or "(dry)" in low:
                        dry_candidate = p
                    else:
                        extras.append(p)
                if dry_candidate is None and extras:
                    dry_candidate = extras[0]
                    extras = extras[1:]

                if dry_candidate is not None and dry_candidate.exists():
                    dry_candidate.replace(out_wav)
                    for ex in extras:
                        ex.unlink(missing_ok=True)
                    logger.info("✓ AI De-Reverb completato (%s): %s", config.ROFORMER_DEREVERB, out_wav.name)
                    return out_wav, "roformer_dereverb"
            except Exception as exc:
                logger.warning(
                    "⚠ Mel-Band RoFormer De-Reverb fallito (%s), fallback DSP Pedalboard...",
                    exc,
                )

        # Fallback 100% locale via Spotify Pedalboard (Highpass + NoiseGate + transient tighten)
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        stereo = data[:, :2].T if data.shape[1] >= 2 else np.stack([data[:, 0], data[:, 0]], axis=0)
        stereo = np.ascontiguousarray(stereo, dtype=np.float32)
        try:
            from pedalboard import Compressor, HighpassFilter, NoiseGate, Pedalboard

            board = Pedalboard([
                HighpassFilter(cutoff_frequency_hz=90.0),
                NoiseGate(threshold_db=-38.0, ratio=3.0, attack_ms=3.0, release_ms=110.0),
                Compressor(threshold_db=-18.0, ratio=2.0, attack_ms=10.0, release_ms=90.0),
            ])
            cleaned = board(stereo, sr)
        except Exception:
            cleaned = stereo
        sf.write(str(out_wav), cleaned.T, samplerate=sr, subtype="PCM_16")
        return out_wav, "pedalboard_dereverb"

    @staticmethod
    def _studio_device(sep, hw, *, allow_low_vram_cuda: bool = True) -> bool:
        """
        Configura il device STUDIO per GPU con memoria limitata senza cambiare il device globale.
        - NVIDIA CUDA >= 3.5 GiB (es. RTX 3050 4 GB): usa CUDA con autocast e fallback OOM su CPU,
          salvo override `GHEPENSAI_STUDIO_FORCE_CPU=1` o `GHEPENSAI_EXPERIMENTAL_ROFORMER_CUDA=0`.
        - NVIDIA CUDA < 3.5 GiB, ROCm < 7.5 GiB o DirectML: mantiene il fallback su CPU.
        Restituisce True quando è attiva la modalità CUDA < 7.5 GiB con guardia OOM.
        """
        if allow_low_vram_cuda and _studio_cuda_allowed(hw):
            sep.use_autocast = bool(getattr(hw, "supports_fp16", True))
            free_gib, total_gib = _cuda_vram_snapshot()
            vram_detail = (
                f"free={free_gib:.2f} GiB / total={total_gib:.2f} GiB"
                if free_gib is not None and total_gib is not None
                else f"vram={hw.vram_gb:.1f} GiB"
            )
            logger.warning(
                "STUDIO RoFormer su CUDA (<7.5 GiB) con guardia OOM (%s, autocast=%s)",
                vram_detail,
                sep.use_autocast,
            )
            return True

        if hw.accelerator == AcceleratorType.DIRECTML or (
            hw.accelerator in (AcceleratorType.CUDA, AcceleratorType.ROCM) and hw.vram_gb < 7.5
        ):
            sep.torch_device = sep.torch_device_cpu
            sep.onnx_execution_provider = ["CPUExecutionProvider"]
            sep.use_autocast = False
            logger.info(
                "Separazione STUDIO su CPU per memoria o backend GPU limitato "
                "(backend=%s, VRAM=%.1f GiB)",
                hw.accelerator.value,
                hw.vram_gb,
            )
        return False

    @staticmethod
    def _build_mdxc_params(hw) -> dict:
        """
        Configura `mdxc_params` quality-first:
          - `overlap=4` (massima qualità di separazione/de-reverb)
          - `batch_size=4` su GPU >= 10 GB VRAM per parallelizzare 4 finestre senza perdita qualità.
        """
        batch_sz = (
            4
            if hw.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA) and hw.vram_gb >= 10.0
            else 1
        )
        return {
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": batch_sz,
            "overlap": 4,
            "pitch_shift": 0,
        }

    @staticmethod
    def measure_dereverb_pct(raw_path: str | Path, dry_path: str | Path) -> float:
        """Calcola la percentuale di energia riverbero/eco effettivamente rimossa [0..100%]."""
        try:
            raw, _ = sf.read(str(raw_path), dtype="float32", always_2d=True)
            dry, _ = sf.read(str(dry_path), dtype="float32", always_2d=True)
            n = min(len(raw), len(dry))
            if n == 0:
                return 0.0
            raw_rms = float(np.sqrt(np.mean(raw[:n] ** 2)))
            if raw_rms < 1e-6:
                return 0.0
            diff_rms = float(np.sqrt(np.mean((raw[:n] - dry[:n]) ** 2)))
            pct = (diff_rms / raw_rms) * 100.0
            return round(float(np.clip(pct, 0.0, 100.0)), 1)
        except Exception:
            return 0.0

    # ── Esecuzione `audio-separator` ──────────────────────────────────────

    def _run_studio_separator(
        self,
        *,
        input_wav: Path,
        model_filename: str,
        output_dir: Path,
        sample_rate: int,
        task_label: str,
    ) -> list[str]:
        """
        Esegue `audio-separator` per 2-stem, 6-stem o De-Reverb con logging completo
        del device reale e singolo fallback sicuro su CPU in caso di CUDA OOM.
        """
        from ghepensai.download_progress import separator_class
        ensure_ffmpeg_in_path()
        Separator = separator_class()

        output_dir.mkdir(parents=True, exist_ok=True)
        hw = HardwareBackendManager.detect_profile()
        mdxc_params = self._build_mdxc_params(hw)
        is_studio_roformer = model_filename != config.MDX_PORTABLE_2STEM
        low_vram_cuda_guarded = is_studio_roformer and _studio_cuda_allowed(hw)

        def _run_once(*, force_cpu: bool) -> list[str]:
            before_files = set(output_dir.iterdir())
            sep = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(self.models_dir),
                output_dir=str(output_dir),
                output_format="WAV",
                output_single_stem=None,
                sample_rate=sample_rate,
                use_soundfile=True,
                use_autocast=(
                    False
                    if force_cpu
                    else (hw.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA))
                ),
                use_directml=(False if force_cpu else (hw.accelerator == AcceleratorType.DIRECTML)),
                mdxc_params=mdxc_params,
            )
            t0 = time.perf_counter()
            try:
                if force_cpu:
                    sep.torch_device = sep.torch_device_cpu
                    sep.onnx_execution_provider = ["CPUExecutionProvider"]
                    sep.use_autocast = False
                elif is_studio_roformer:
                    self._studio_device(sep, hw, allow_low_vram_cuda=True)
                elif hw.accelerator == AcceleratorType.DIRECTML:
                    sep.torch_device = sep.torch_device_dml = hw.torch_device

                try:
                    sep.load_model(model_filename=model_filename)
                except SystemExit as exc:
                    # MDXC converte RuntimeError in SystemExit durante il caricamento.
                    if low_vram_cuda_guarded and not force_cpu and _is_cuda_oom(exc.__context__):
                        raise exc.__context__ from None
                    raise
                actual_device = _model_param_device(sep)
                free_gib, total_gib = _cuda_vram_snapshot()
                vram_msg = (
                    f"{hw.vram_gb:.1f} GiB (CUDA free={free_gib:.2f}/{total_gib:.2f} GiB)"
                    if free_gib is not None and total_gib is not None
                    else f"{hw.vram_gb:.1f} GiB"
                )
                logger.info(
                    "%s pronto: model=%s device=%s autocast=%s vram=%s params=%s",
                    task_label,
                    model_filename,
                    actual_device,
                    getattr(sep, "use_autocast", False),
                    vram_msg,
                    mdxc_params,
                )
                out = sep.separate(str(input_wav))
                elapsed = time.perf_counter() - t0
                logger.info(
                    "%s completato: model=%s device=%s elapsed=%.2fs",
                    task_label,
                    model_filename,
                    actual_device,
                    elapsed,
                )
                return out
            except Exception:
                _cleanup_new_files(output_dir, before_files)
                raise
            finally:
                del sep
                HardwareBackendManager.clear_memory()

        if low_vram_cuda_guarded:
            # MDXC può chiamare sys.exit se manca memoria durante load_model.
            free, _ = _cuda_vram_snapshot()
            minimum = 1.6 if model_filename == config.ROFORMER_STUDIO_6STEM else 2.3
            if free is not None and free < minimum:
                logger.warning(
                    "%s su CPU, solo %.2f GiB di VRAM libera (richiesti %.1f GiB).",
                    task_label, free, minimum,
                )
                return _run_once(force_cpu=True)
        try:
            return _run_once(force_cpu=False)
        except Exception as exc:
            if not (low_vram_cuda_guarded and _is_cuda_oom(exc)):
                raise
            free_gib, total_gib = _cuda_vram_snapshot()
            vram_msg = (
                f"free={free_gib:.2f}/{total_gib:.2f} GiB"
                if free_gib is not None and total_gib is not None
                else f"vram={hw.vram_gb:.1f} GiB"
            )
            logger.warning(
                "CUDA OOM durante %s (model=%s, %s, params=%s): %s "
                "— risorse liberate, eseguo un solo fallback sicuro su CPU.",
                task_label,
                model_filename,
                vram_msg,
                mdxc_params,
                exc,
            )
        # Uscire dall'except libera i riferimenti ai tensori trattenuti dal traceback.
        HardwareBackendManager.clear_memory()
        return _run_once(force_cpu=True)

    def _run_audio_separator_2stem(
        self,
        audio_info: AudioInfo,
        model_filename: str,
        stem_dir: Path,
    ) -> tuple[Path, Path]:
        out_files = self._run_studio_separator(
            input_wav=audio_info.wav_path,
            model_filename=model_filename,
            output_dir=stem_dir,
            sample_rate=audio_info.sample_rate,
            task_label="RoFormer 2-stem" if model_filename != config.MDX_PORTABLE_2STEM else "MDX 2-stem",
        )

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
        out_files = self._run_studio_separator(
            input_wav=audio_info.wav_path,
            model_filename=model_filename,
            output_dir=stem_dir,
            sample_rate=audio_info.sample_rate,
            task_label="BS-RoFormer 6-stem",
        )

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
