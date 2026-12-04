"""
GhePensAI Studio — Zero-DAW Sala Prove Mini-Mixer DSP Engine
=============================================================
Motore audio C++ (Spotify `pedalboard` JUCE) + normalizzazione loudness `-14 LUFS`
(`pyloudnorm`) progettato per musicisti e band che vogliono ripulire e bilanciare
tracce da sala prove senza dover imparare FL Studio o Reaper.

Controlli per canale (6 stem: vocals, guitar, bass, drums, piano, other):
  - Volume (`-60 .. +12 dB`), Pan stereo (`-1.0 L .. +1.0 R`), Mute (`M`), Solo (`S`)
  - 3 Macro-Manopole Umane (0 .. 100%):
      1. `warmth` (*Corpo / Calore*): Low-shelf analogico + leggera saturazione + smussamento asprezze
      2. `punch`  (*Spinta / Presenza*): Presence EQ + compressore musicale + makeup gain
      3. `space`  (*Spazio / Ambiente*): Riverbero da studio calibrato
  - Toggle `dereverb` (usa lo stem asciugato con Mel-Band RoFormer De-Reverb se presente)
  - Master `room_cleanup`: high-pass + noise gate anti-rimbombo sala prove
  - Master anti-clipping Limiter + normalizzazione `-14 LUFS`
  - Export: Mix Completo, Minus-One (senza 1 strumento), Stems ZIP (WAV / MP3 / FLAC)
"""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from ghepensai.models import MixerState, StemChannelState

logger = logging.getLogger(__name__)

STEM_ORDER: tuple[str, ...] = ("vocals", "guitar", "bass", "drums", "piano", "other")

STEM_LABELS_IT: dict[str, str] = {
    "vocals": "Voce",
    "guitar": "Chitarra",
    "bass": "Basso",
    "drums": "Batteria",
    "piano": "Tastiere",
    "other": "Altro",
}

# ---------------------------------------------------------------------------
# Preset rapidi pensati per la sala prove
# ---------------------------------------------------------------------------

MIXER_PRESETS: dict[str, dict] = {
    "raw": {
        "id": "raw",
        "name": "Originale (Flat)",
        "description": "Bilanciamento neutro 0 dB senza elaborazioni DSP.",
        "room_cleanup": False,
        "target_lufs": -14.0,
        "channels": {},
    },
    "clean_demo": {
        "id": "clean_demo",
        "name": "Demo Pulita",
        "description": "Voce nitida in primo piano, basso caldo e batteria controllata.",
        "room_cleanup": True,
        "target_lufs": -14.0,
        "channels": {
            "vocals": {"volume_db": 1.5, "pan": 0.0, "warmth": 20.0, "punch": 35.0, "space": 18.0},
            "guitar": {"volume_db": -0.5, "pan": -0.22, "warmth": 25.0, "punch": 25.0, "space": 12.0},
            "bass": {"volume_db": 0.5, "pan": 0.0, "warmth": 45.0, "punch": 30.0, "space": 0.0},
            "drums": {"volume_db": -1.0, "pan": 0.0, "warmth": 15.0, "punch": 40.0, "space": 10.0},
            "piano": {"volume_db": -0.5, "pan": 0.22, "warmth": 20.0, "punch": 15.0, "space": 18.0},
            "other": {"volume_db": -1.5, "pan": 0.0, "warmth": 15.0, "punch": 15.0, "space": 15.0},
        },
    },
    "rehearsal_fix": {
        "id": "rehearsal_fix",
        "name": "Salva Sala Prove",
        "description": "Ideale per registrazioni col telefono: asciuga rimbombo, alza la voce e doma batteria/piatti.",
        "room_cleanup": True,
        "target_lufs": -14.0,
        "channels": {
            "vocals": {"volume_db": 3.0, "pan": 0.0, "warmth": 30.0, "punch": 50.0, "space": 14.0, "dereverb": True},
            "guitar": {"volume_db": -1.0, "pan": -0.25, "warmth": 35.0, "punch": 25.0, "space": 8.0, "dereverb": True},
            "bass": {"volume_db": 1.0, "pan": 0.0, "warmth": 50.0, "punch": 35.0, "space": 0.0},
            "drums": {"volume_db": -2.5, "pan": 0.0, "warmth": 20.0, "punch": 35.0, "space": 5.0, "dereverb": True},
            "piano": {"volume_db": 0.0, "pan": 0.25, "warmth": 25.0, "punch": 20.0, "space": 10.0},
            "other": {"volume_db": -2.5, "pan": 0.0, "warmth": 20.0, "punch": 15.0, "space": 5.0},
        },
    },
    "live_punch": {
        "id": "live_punch",
        "name": "Live Rock / Grinta",
        "description": "Suono energico da palco: chitarre larghe, batteria incisiva e compressione studio.",
        "room_cleanup": True,
        "target_lufs": -13.0,
        "channels": {
            "vocals": {"volume_db": 1.5, "pan": 0.0, "warmth": 25.0, "punch": 55.0, "space": 22.0},
            "guitar": {"volume_db": 1.0, "pan": -0.35, "warmth": 35.0, "punch": 50.0, "space": 15.0},
            "bass": {"volume_db": 1.5, "pan": 0.0, "warmth": 55.0, "punch": 45.0, "space": 0.0},
            "drums": {"volume_db": 0.5, "pan": 0.0, "warmth": 25.0, "punch": 65.0, "space": 15.0},
            "piano": {"volume_db": 0.0, "pan": 0.35, "warmth": 20.0, "punch": 30.0, "space": 20.0},
            "other": {"volume_db": -1.0, "pan": 0.0, "warmth": 20.0, "punch": 25.0, "space": 15.0},
        },
    },
    "vocal_focus": {
        "id": "vocal_focus",
        "name": "Focus Voce & Testo",
        "description": "Perfetto prima del Canzoniere AI: mette la voce chiarissima in evidenza riducendo il resto.",
        "room_cleanup": True,
        "target_lufs": -14.0,
        "channels": {
            "vocals": {"volume_db": 4.0, "pan": 0.0, "warmth": 20.0, "punch": 55.0, "space": 10.0, "dereverb": True},
            "guitar": {"volume_db": -2.5, "pan": -0.2, "warmth": 20.0, "punch": 15.0, "space": 8.0},
            "bass": {"volume_db": -1.5, "pan": 0.0, "warmth": 35.0, "punch": 20.0, "space": 0.0},
            "drums": {"volume_db": -3.5, "pan": 0.0, "warmth": 10.0, "punch": 20.0, "space": 0.0},
            "piano": {"volume_db": -2.0, "pan": 0.2, "warmth": 15.0, "punch": 15.0, "space": 10.0},
            "other": {"volume_db": -3.5, "pan": 0.0, "warmth": 10.0, "punch": 10.0, "space": 5.0},
        },
    },
    "acoustic_warm": {
        "id": "acoustic_warm",
        "name": "Caldo & Acustico",
        "description": "Calore valvolare e ambiente naturale per ballad, unplugged e acustico.",
        "room_cleanup": False,
        "target_lufs": -15.0,
        "channels": {
            "vocals": {"volume_db": 1.5, "pan": 0.0, "warmth": 40.0, "punch": 20.0, "space": 32.0},
            "guitar": {"volume_db": 0.5, "pan": -0.18, "warmth": 50.0, "punch": 15.0, "space": 28.0},
            "bass": {"volume_db": 0.0, "pan": 0.0, "warmth": 55.0, "punch": 15.0, "space": 8.0},
            "drums": {"volume_db": -2.0, "pan": 0.0, "warmth": 30.0, "punch": 20.0, "space": 20.0},
            "piano": {"volume_db": 0.5, "pan": 0.18, "warmth": 40.0, "punch": 10.0, "space": 30.0},
            "other": {"volume_db": -1.0, "pan": 0.0, "warmth": 35.0, "punch": 10.0, "space": 25.0},
        },
    },
}


def build_preset_state(
    preset_id: str = "clean_demo",
    available_stems: Optional[list[str] | tuple[str, ...]] = None,
) -> MixerState:
    """Costruisce un `MixerState` completo a partire da un preset noto."""
    spec = MIXER_PRESETS.get(preset_id, MIXER_PRESETS["raw"])
    stem_names = list(available_stems) if available_stems else list(STEM_ORDER)
    channels: dict[str, StemChannelState] = {}
    preset_channels: dict = spec.get("channels", {})
    for name in stem_names:
        overrides = preset_channels.get(name, {})
        channels[name] = StemChannelState(stem_name=name, **overrides)
    return MixerState(
        preset=spec["id"],
        target_lufs=float(spec.get("target_lufs", -14.0)),
        room_cleanup=bool(spec.get("room_cleanup", False)),
        master_gain_db=0.0,
        channels=channels,
    )


def default_mixer_state(
    available_stems: Optional[list[str] | tuple[str, ...]] = None,
) -> MixerState:
    """Stato iniziale flat (0 dB) per non alterare l'audio finché l'utente non tocca un controllo."""
    return build_preset_state("raw", available_stems=available_stems)


# ---------------------------------------------------------------------------
# Elaborazione DSP per Canale (Spotify Pedalboard C++ JUCE)
# ---------------------------------------------------------------------------


def _ensure_stereo_channels_first(audio: np.ndarray) -> np.ndarray:
    """Converte un array `[N]` o `[N, C]` (soundfile) in `[2, N]` float32 per Pedalboard."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    # soundfile restituisce [N, C]
    if arr.shape[1] == 1:
        mono = arr[:, 0]
        return np.stack([mono, mono], axis=0)
    if arr.shape[1] >= 2:
        return np.ascontiguousarray(arr[:, :2].T, dtype=np.float32)
    return np.zeros((2, 0), dtype=np.float32)


def _apply_constant_power_pan(stereo: np.ndarray, pan: float) -> np.ndarray:
    """Applica pan stereo constant-power (`-1.0` sinistra .. `+1.0` destra) su array `[2, N]`."""
    p = float(np.clip(pan, -1.0, 1.0))
    if abs(p) < 1e-4:
        return stereo
    angle = (p + 1.0) * (math.pi / 4.0)
    gain_l = math.cos(angle) * math.sqrt(2.0)
    gain_r = math.sin(angle) * math.sqrt(2.0)
    out = stereo.copy()
    out[0] *= gain_l
    out[1] *= gain_r
    return out


def apply_channel_dsp(
    stereo_cf: np.ndarray,
    sample_rate: int,
    channel: StemChannelState,
    *,
    room_cleanup: bool = False,
) -> np.ndarray:
    """
    Applica la catena DSP zero-DAW al singolo stem `[2, N]` float32 tramite `pedalboard`:
      - Cleanup sala prove opzionale (Highpass anti-rimbombo + NoiseGate morbido)
      - Macro `warmth` (Corpo/Calore)
      - Macro `punch` (Spinta/Presenza)
      - Macro `space` (Spazio/Ambiente)
      - Volume (dB) + Pan constant-power
    """
    if stereo_cf.size == 0 or channel.mute or channel.volume_db <= -59.5:
        return np.zeros_like(stereo_cf, dtype=np.float32)

    out = np.ascontiguousarray(stereo_cf, dtype=np.float32)
    warmth = float(np.clip(channel.warmth, 0.0, 100.0)) / 100.0
    punch = float(np.clip(channel.punch, 0.0, 100.0)) / 100.0
    space = float(np.clip(channel.space, 0.0, 100.0)) / 100.0
    stem = channel.stem_name.lower()

    needs_board = room_cleanup or warmth > 0.005 or punch > 0.005 or space > 0.005

    if needs_board:
        try:
            from pedalboard import (
                Compressor,
                Distortion,
                Gain,
                HighpassFilter,
                HighShelfFilter,
                LowShelfFilter,
                NoiseGate,
                PeakFilter,
                Pedalboard,
                Reverb,
            )

            plugins = []

            # 0. Pulizia sala prove: toglie sub-rimbombo fangoso e bleed nei silenzi
            if room_cleanup:
                hp_hz = 38.0 if stem in ("bass", "drums") else 82.0
                plugins.append(HighpassFilter(cutoff_frequency_hz=hp_hz))
                if stem in ("vocals", "guitar", "drums"):
                    gate_db = -42.0 if stem == "vocals" else -46.0
                    plugins.append(
                        NoiseGate(
                            threshold_db=gate_db,
                            ratio=2.4,
                            attack_ms=4.0,
                            release_ms=140.0,
                        )
                    )

            # 1. Macro CORPO / CALORE (warmth)
            if warmth > 0.005:
                low_hz = 130.0 if stem in ("bass", "drums") else 210.0
                plugins.append(
                    LowShelfFilter(
                        cutoff_frequency_hz=low_hz,
                        gain_db=round(warmth * 6.0, 2),
                        q=0.75,
                    )
                )
                # Leggera saturazione armonica analogica (calore senza distorsione dura)
                if warmth > 0.15:
                    plugins.append(Distortion(drive_db=round(warmth * 4.5, 2)))
                # Smussa leggermente gli acuti metallici del microfono telefono
                plugins.append(
                    HighShelfFilter(
                        cutoff_frequency_hz=9200.0,
                        gain_db=round(-warmth * 2.2, 2),
                        q=0.7,
                    )
                )

            # 2. Macro SPINTA / PRESENZA (punch)
            if punch > 0.005:
                presence_hz = (
                    3200.0 if stem == "vocals"
                    else 2200.0 if stem in ("guitar", "piano")
                    else 900.0 if stem == "bass"
                    else 3800.0
                )
                plugins.append(
                    PeakFilter(
                        cutoff_frequency_hz=presence_hz,
                        gain_db=round(punch * 4.5, 2),
                        q=1.1,
                    )
                )
                plugins.append(
                    Compressor(
                        threshold_db=round(-10.0 - punch * 14.0, 2),
                        ratio=round(1.5 + punch * 3.0, 2),
                        attack_ms=8.0 if stem == "drums" else 14.0,
                        release_ms=110.0,
                    )
                )
                # Auto makeup gain dolce per mantenere energia percepita
                plugins.append(Gain(gain_db=round(punch * 2.8, 2)))

            # 3. Macro SPAZIO / AMBIENTE (space)
            if space > 0.005:
                plugins.append(
                    Reverb(
                        room_size=round(0.32 + space * 0.36, 3),
                        damping=0.55,
                        wet_level=round(space * 0.36, 3),
                        dry_level=round(1.0 - space * 0.12, 3),
                        width=0.88,
                    )
                )

            if plugins:
                board = Pedalboard(plugins)
                out = board(out, sample_rate)
        except Exception as exc:
            logger.warning("Pedalboard DSP fallback sul canale '%s': %s", stem, exc)

    # 4. Volume & Pan stereo constant-power
    lin_gain = 10.0 ** (float(channel.volume_db) / 20.0)
    if abs(lin_gain - 1.0) > 1e-4:
        out = out * lin_gain
    out = _apply_constant_power_pan(out, channel.pan)
    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Master Chain: Loudness Normalization (-14 LUFS) + Anti-Clipping Limiter
# ---------------------------------------------------------------------------


def _apply_master_loudness(
    mix_cf: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
    master_gain_db: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """
    Applica Master Gain, Limiter anti-clipping (`pedalboard`) e normalizzazione
    `-14 LUFS` (`pyloudnorm`) garantendo 0 clipping.
    Restituisce `(audio_cf, integrated_lufs, peak_dbfs)`.
    """
    out = np.ascontiguousarray(mix_cf, dtype=np.float32)
    if abs(master_gain_db) > 1e-4:
        out = out * (10.0 ** (master_gain_db / 20.0))

    peak_pre = float(np.max(np.abs(out))) if out.size else 0.0
    if peak_pre < 1e-6:
        return out, -70.0, -120.0

    # 1. Pre-limiter morbido se la somma degli stem eccede 0 dBFS
    try:
        from pedalboard import Limiter, Pedalboard

        if peak_pre > 0.95:
            out = Pedalboard([Limiter(threshold_db=-1.0, release_ms=80.0)])(out, sample_rate)
    except Exception:
        if peak_pre > 0.98:
            out = out * (0.98 / peak_pre)

    # 2. Misurazione & normalizzazione LUFS (ITU-R BS.1770-4 via pyloudnorm)
    integrated_lufs = -14.0
    try:
        import pyloudnorm as pyln

        # pyloudnorm richiede shape [N, C] e durata >= 0.4s per BS.1770 block size
        if out.shape[1] >= int(sample_rate * 0.5):
            meter = pyln.Meter(sample_rate)
            audio_nc = out.T.astype(np.float64)
            measured = float(meter.integrated_loudness(audio_nc))
            if math.isfinite(measured) and measured > -60.0:
                gain_db = float(np.clip(target_lufs - measured, -18.0, 18.0))
                out = out * (10.0 ** (gain_db / 20.0))
                integrated_lufs = measured + gain_db
    except Exception as exc:
        logger.debug("Normalizzazione pyloudnorm saltata: %s", exc)

    # 3. Final True-Peak Safety Limiter (-0.5 dBFS) -> ZERO CLIPPING GARANTITO
    try:
        from pedalboard import Limiter, Pedalboard

        out = Pedalboard([Limiter(threshold_db=-0.5, release_ms=60.0)])(out, sample_rate)
    except Exception:
        pass

    peak_post = float(np.max(np.abs(out))) if out.size else 0.0
    if peak_post > 0.99:
        out = out * (0.99 / peak_post)
        peak_post = 0.99

    peak_dbfs = round(20.0 * math.log10(max(peak_post, 1e-7)), 2)
    return out.astype(np.float32, copy=False), round(integrated_lufs, 2), peak_dbfs


def _write_audio_file(
    stereo_cf: np.ndarray,
    sample_rate: int,
    output_path: Path,
    audio_format: str = "wav",
) -> Path:
    """Esporta array `[2, N]` float32 in WAV (PCM_16), FLAC o MP3 (320 kbps via FFmpeg)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = audio_format.lower().lstrip(".")
    audio_nc = np.ascontiguousarray(stereo_cf.T, dtype=np.float32)

    if fmt == "wav":
        sf.write(str(output_path), audio_nc, samplerate=sample_rate, subtype="PCM_16")
        return output_path

    if fmt == "flac":
        sf.write(str(output_path), audio_nc, samplerate=sample_rate, format="FLAC", subtype="PCM_16")
        return output_path

    if fmt == "mp3":
        from ghepensai.utils import resolve_ffmpeg_executable

        ffmpeg_bin = resolve_ffmpeg_executable() or "ffmpeg"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            sf.write(str(tmp_wav), audio_nc, samplerate=sample_rate, subtype="PCM_16")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(tmp_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                "-loglevel",
                "error",
                str(output_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
        finally:
            tmp_wav.unlink(missing_ok=True)
        return output_path

    raise ValueError(f"Formato export non supportato: {audio_format} (usa wav, mp3, flac)")


def _load_stem_resampled(path: Path, target_sr: int) -> np.ndarray:
    """Legge uno stem audio come stereo `[2, N]` float32 ricampionando se necessario."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = _ensure_stereo_channels_first(data)
    if sr != target_sr and stereo.shape[1] > 0:
        import librosa

        ch0 = librosa.resample(stereo[0], orig_sr=sr, target_sr=target_sr)
        ch1 = librosa.resample(stereo[1], orig_sr=sr, target_sr=target_sr)
        stereo = np.stack([ch0, ch1], axis=0).astype(np.float32)
    return stereo


# ---------------------------------------------------------------------------
# Entry Point Principali: Render Mix / Minus-One / Stems ZIP
# ---------------------------------------------------------------------------


def render_mix(
    stems: dict[str, str],
    mixer_state: MixerState,
    output_path: Path,
    *,
    dereverbed_stems: Optional[dict[str, str]] = None,
    exclude_stem: Optional[str] = None,
    audio_format: str = "wav",
    sample_rate: int = 44100,
) -> dict:
    """
    Renderizza il mix stereo completo (o Minus-One escludendo `exclude_stem`)
    applicando DSP `pedalboard` per canale e normalizzazione `-14 LUFS`.
    """
    if not stems:
        raise ValueError("Nessuna traccia stem disponibile per il mixing.")

    derev_map = dereverbed_stems or {}
    channels_map = mixer_state.channels or {}

    # Determina se almeno un canale è in SOLO
    any_solo = any(
        (channels_map[k].solo if k in channels_map else False)
        and not (channels_map[k].mute if k in channels_map else False)
        and k != exclude_stem
        for k in stems
    )

    processed_tracks: list[np.ndarray] = []
    active_stems: list[str] = []
    max_len = 0

    for stem_name, raw_path_str in stems.items():
        if exclude_stem and stem_name == exclude_stem:
            continue

        ch = channels_map.get(stem_name) or StemChannelState(stem_name=stem_name)
        if ch.mute:
            continue
        if any_solo and not ch.solo:
            continue

        # Usa versione asciugata (AI De-Reverb) se abilitata e disponibile su disco
        chosen_path = Path(raw_path_str)
        if ch.dereverb and stem_name in derev_map:
            cand = Path(derev_map[stem_name])
            if cand.exists() and cand.stat().st_size > 0:
                chosen_path = cand

        if not chosen_path.exists():
            logger.warning("Stem '%s' non trovato su disco: %s", stem_name, chosen_path)
            continue

        stereo = _load_stem_resampled(chosen_path, target_sr=sample_rate)
        dsp_audio = apply_channel_dsp(
            stereo,
            sample_rate=sample_rate,
            channel=ch,
            room_cleanup=mixer_state.room_cleanup,
        )
        processed_tracks.append(dsp_audio)
        active_stems.append(stem_name)
        max_len = max(max_len, dsp_audio.shape[1])

    if max_len == 0:
        # Tutti mutati -> genera 1 secondo di silenzio valido invece di crashare
        first_existing = next((Path(p) for p in stems.values() if Path(p).exists()), None)
        if first_existing is not None:
            info = sf.info(str(first_existing))
            max_len = max(sample_rate, int(info.duration * sample_rate))
        else:
            max_len = sample_rate
        mix = np.zeros((2, max_len), dtype=np.float32)
    else:
        mix = np.zeros((2, max_len), dtype=np.float32)
        for trk in processed_tracks:
            mix[:, : trk.shape[1]] += trk

    mastered, lufs, peak_dbfs = _apply_master_loudness(
        mix,
        sample_rate=sample_rate,
        target_lufs=mixer_state.target_lufs,
        master_gain_db=mixer_state.master_gain_db,
    )
    final_path = _write_audio_file(mastered, sample_rate, Path(output_path), audio_format=audio_format)
    return {
        "output_path": str(final_path),
        "duration_seconds": round(mastered.shape[1] / sample_rate, 2),
        "integrated_lufs": lufs,
        "peak_dbfs": peak_dbfs,
        "active_stems": active_stems,
        "excluded_stem": exclude_stem,
        "format": audio_format.lower().lstrip("."),
    }


def export_stems_zip(
    stems: dict[str, str],
    mixer_state: MixerState,
    zip_path: Path,
    *,
    dereverbed_stems: Optional[dict[str, str]] = None,
    apply_dsp: bool = True,
    audio_format: str = "wav",
    sample_rate: int = 44100,
) -> Path:
    """Impacchetta tutti gli stem separati (grezzi o con DSP applicato) in un archivio `.zip`."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    derev_map = dereverbed_stems or {}
    channels_map = mixer_state.channels or {}
    fmt = audio_format.lower().lstrip(".")

    with tempfile.TemporaryDirectory(prefix="ghepensai_stems_zip_") as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem_name, raw_path_str in stems.items():
                ch = channels_map.get(stem_name) or StemChannelState(stem_name=stem_name)
                src_path = Path(raw_path_str)
                if ch.dereverb and stem_name in derev_map and Path(derev_map[stem_name]).exists():
                    src_path = Path(derev_map[stem_name])
                if not src_path.exists():
                    continue

                label_it = STEM_LABELS_IT.get(stem_name, stem_name)
                out_name = f"{stem_name}_{label_it.lower()}.{fmt}"
                if not apply_dsp and fmt == "wav" and src_path.suffix.lower() == ".wav":
                    zf.write(src_path, arcname=out_name)
                else:
                    stereo = _load_stem_resampled(src_path, target_sr=sample_rate)
                    if apply_dsp:
                        # Esporta stem singolo con i suoi macro DSP (ma non mutarlo nello ZIP)
                        ch_export = ch.model_copy(update={"mute": False, "solo": False})
                        stereo = apply_channel_dsp(
                            stereo,
                            sample_rate=sample_rate,
                            channel=ch_export,
                            room_cleanup=mixer_state.room_cleanup,
                        )
                    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                    if peak > 0.99:
                        stereo = stereo * (0.99 / peak)
                    out_file = tmp / out_name
                    _write_audio_file(stereo, sample_rate, out_file, audio_format=fmt)
                    zf.write(out_file, arcname=out_name)
    return zip_path
