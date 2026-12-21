"""
GhePensAI Studio v3.0 — Local Model Manager
===========================================
Gestisce inventario, stato di cache su disco, download on-demand e pulizia
di tutti i modelli AI locali (audio-separator & HuggingFace Hub).
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ghepensai import config
from ghepensai.download_progress import BTC_FILES, MLX_TURBO, QWEN_FILES, btc_complete

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadati di un modello AI locale gestito da GhePensAI Studio."""

    id: str
    display_name: str
    provider: str  # "audio_separator" | "huggingface"
    source: str  # filename ckpt/onnx o HF repo_id
    tier: str  # "studio" | "portable" | "both"
    role: str
    size_mb_approx: int
    phase_tag: str = "phase1"  # "phase1" | "phase2_3"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "mel_band_roformer_2stem": ModelSpec(
        id="mel_band_roformer_2stem",
        display_name="Mel-Band RoFormer 2-Stem",
        provider="audio_separator",
        source=config.ROFORMER_STUDIO_2STEM,
        tier="studio",
        role="Separa la voce dalla base musicale",
        size_mb_approx=962,
        phase_tag="phase1",
    ),
    "mdx_fast_2stem": ModelSpec(
        id="mdx_fast_2stem",
        display_name="Kim Vocal 2 (ONNX)",
        provider="audio_separator",
        source=config.MDX_PORTABLE_2STEM,
        tier="portable",
        role="Separa la voce dalla base con il profilo PORTABLE",
        size_mb_approx=65,
        phase_tag="phase1",
    ),
    "btc_neural_170": ModelSpec(
        id="btc_neural_170",
        display_name="BTC Transformer 170 Accordi",
        provider="huggingface",
        source=config.BTC_NEURAL_REPO,
        tier="both",
        role="Riconosce gli accordi e propone fino a tre scelte per ogni cambio",
        size_mb_approx=13,
        phase_tag="phase1",
    ),
    "qwen3_asr_1_7b": ModelSpec(
        id="qwen3_asr_1_7b",
        display_name="Qwen3-ASR 1.7B",
        provider="huggingface",
        source=config.QWEN_ASR_STUDIO_MODEL,
        tier="studio",
        role="Trascrizione Cantato Multilingua (52 lingue, Studio)",
        size_mb_approx=3500,
        phase_tag="phase1",
    ),
    "qwen3_asr_0_6b": ModelSpec(
        id="qwen3_asr_0_6b",
        display_name="Qwen3-ASR 0.6B",
        provider="huggingface",
        source=config.QWEN_ASR_PORTABLE_MODEL,
        tier="portable",
        role="Trascrizione Cantato Multilingua Veloce (0.6B, Portatile)",
        size_mb_approx=1300,
        phase_tag="phase1",
    ),
    "qwen3_forced_aligner": ModelSpec(
        id="qwen3_forced_aligner",
        display_name="Qwen3-ForcedAligner 0.6B",
        provider="huggingface",
        source=config.QWEN_ALIGNER_MODEL,
        tier="both",
        role="Stima quando vengono cantate le parole del testo",
        size_mb_approx=1755,
        phase_tag="phase1",
    ),
    "htdemucs_6s": ModelSpec(
        "htdemucs_6s",
        "HTDemucs 6s",
        "torch_hub",
        "5c90dfd2-34c22ccb.th",
        "portable",
        "Separazione in 6 tracce per Mixer e Spartiti",
        53,
        "phase2_3",
    ),
    "beat_this": ModelSpec(
        "beat_this",
        "Beat This!",
        "torch_hub",
        "beat_this-final0.ckpt",
        "both",
        "Battiti e inizi di battuta per Canzoniere e Spartiti",
        78,
    ),
    "whisper_turbo": ModelSpec(
        "whisper_turbo",
        "Whisper Large-v3-Turbo",
        "whisper",
        MLX_TURBO if config.WHISPER_DEVICE == "mlx" else "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "both",
        "Trascrizione del cantato · VAD incluso in faster-whisper",
        1545,
    ),
    "bs_roformer_6stem": ModelSpec(
        id="bs_roformer_6stem",
        display_name="BS-RoFormer SW 6-Stem",
        provider="audio_separator",
        source=config.ROFORMER_STUDIO_6STEM,
        tier="studio",
        role="Separazione in 6 tracce per Mixer e Spartiti",
        size_mb_approx=668,
        phase_tag="phase2_3",
    ),
    "dereverb_roformer": ModelSpec(
        id="dereverb_roformer",
        display_name="Mel-Band RoFormer De-Reverb",
        provider="audio_separator",
        source=config.ROFORMER_DEREVERB,
        tier="studio",
        role="Rimozione del riverbero nel Mixer",
        size_mb_approx=871,
        phase_tag="phase2_3",
    ),
}


def _weight_files(snapshot: Path) -> list[str]:
    """HF può distribuire i pesi in più parti elencate nell'indice."""
    index = snapshot / "model.safetensors.index.json"
    if not index.exists():
        return ["model.safetensors"]
    try:
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    if not isinstance(weights, dict):
        return []
    for name in weights.values():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            return []
    return sorted(set(weights.values()))


class ModelManager:
    """Gestore centralizzato della cache modelli locale di GhePensAI."""

    def __init__(self, models_dir: Path = config.MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.audio_sep_dir = self.models_dir / "audio_separator"
        self.hf_dir = self.models_dir / "hf"
        self.audio_sep_dir.mkdir(parents=True, exist_ok=True)
        self.hf_dir.mkdir(parents=True, exist_ok=True)

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in MODEL_REGISTRY:
            raise KeyError(f"Modello sconosciuto: {model_id}")
        return MODEL_REGISTRY[model_id]

    def _hf_repo_dirs(self, repo_id: str) -> list[Path]:
        folder = "models--" + repo_id.replace("/", "--")
        return [
            self.hf_dir / folder,
            Path.home() / ".cache" / "huggingface" / "hub" / folder,
        ]

    def _single_file(self, spec: ModelSpec) -> Path:
        if spec.provider == "torch_hub":
            import torch

            return Path(torch.hub.get_dir()) / "checkpoints" / spec.source
        return self.audio_sep_dir / spec.source

    def _snapshots(self, spec: ModelSpec) -> list[Path]:
        if spec.provider == "whisper":
            return [
                self.models_dir.parent / "whisper" / ("models--" + spec.source.replace("/", "--"))
            ]
        if spec.id == "btc_neural_170":
            return self._hf_repo_dirs(spec.source)[:1]
        return self._hf_repo_dirs(spec.source)

    def plan(self, operation: str, tier: str, dereverb: bool, asr: str = "whisper", neural_beats: bool = True) -> dict:
        from ghepensai.hardware import HardwareBackendManager

        profile = HardwareBackendManager.resolve_tier(tier).value
        studio = profile == "studio"
        ids = []
        if operation in ("mix", "mixer"):
            ids.append("bs_roformer_6stem" if studio else "htdemucs_6s")
        if studio and (operation == "dereverb" or (operation == "mixer" and dereverb)):
            ids.append("dereverb_roformer")
        if operation == "rhythm" and neural_beats and config.USE_BEAT_THIS:
            ids.append("beat_this")
        if operation == "songbook":
            ids.append("mel_band_roformer_2stem" if studio else "mdx_fast_2stem")
            if neural_beats and config.USE_BEAT_THIS:
                ids.append("beat_this")
            ids.append("btc_neural_170")
            if asr in ("qwen3", "qwen3-1.7b", "qwen3-0.6b"):
                large = studio if asr == "qwen3" else asr == "qwen3-1.7b"
                if large and HardwareBackendManager.qwen_requires_small_model():
                    large = False
                ids.extend(
                    ["qwen3_asr_1_7b" if large else "qwen3_asr_0_6b", "qwen3_forced_aligner"]
                )
            elif config.WHISPER_MODEL == "large-v3-turbo":
                ids.append("whisper_turbo")
        return {
            "tier": profile,
            "models": [
                {**asdict(self.get_spec(key)), "downloaded": self.is_model_downloaded(key)}
                for key in ids
            ],
        }

    def is_model_downloaded(self, model_id: str) -> bool:
        spec = self.get_spec(model_id)
        if spec.provider in ("audio_separator", "torch_hub"):
            target = self._single_file(spec)
            if not target.is_file() or target.stat().st_size <= 1024:
                return False
            if spec.provider == "audio_separator" and target.suffix == ".ckpt":
                yaml = target.with_suffix(".yaml")
                if spec.id == "dereverb_roformer" and "_sdr_" in target.stem:
                    yaml = target.with_name(target.stem.split("_sdr_")[0] + ".yaml")
                return yaml.is_file() and yaml.stat().st_size > 0
            return True
        return self._cached_snapshot(spec) is not None

    def _cached_snapshot(self, spec: ModelSpec) -> Path | None:
        for directory in self._snapshots(spec):
            for snapshot in (directory / "snapshots").glob("*"):
                if not (snapshot / "config.json").is_file() or not (snapshot / "config.json").stat().st_size:
                    continue
                if spec.provider == "whisper":
                    required = (["weights.safetensors"] if spec.source == MLX_TURBO
                                else ["model.bin", "tokenizer.json", "vocabulary.json"])
                elif spec.id == "btc_neural_170":
                    if btc_complete(snapshot):
                        return snapshot
                    continue
                else:
                    weights = _weight_files(snapshot)
                    if not weights:
                        continue
                    required = [*weights, "tokenizer_config.json"]
                if all(
                    (snapshot / f).is_file() and (snapshot / f).stat().st_size for f in required
                ):
                    return snapshot
        return None

    def get_model_disk_bytes(self, model_id: str) -> int:
        spec = self.get_spec(model_id)
        if spec.provider in ("audio_separator", "torch_hub"):
            target = self._single_file(spec)
            return target.stat().st_size if target.is_file() else 0
        for d in self._snapshots(spec):
            if d.exists():
                return sum(
                    f.stat().st_size for f in {p.resolve() for p in d.rglob("*") if p.is_file()}
                )
        return 0

    def list_models(self) -> list[dict]:
        """Restituisce l'elenco completo dei modelli con stato di cache locale."""
        items: list[dict] = []
        for spec in MODEL_REGISTRY.values():
            downloaded = self.is_model_downloaded(spec.id)
            disk_bytes = self.get_model_disk_bytes(spec.id) if downloaded else 0
            row = asdict(spec)
            row["downloaded"] = downloaded
            row["disk_mb"] = round(disk_bytes / (1024 * 1024), 1)
            items.append(row)
        return items

    def download_model(self, model_id: str) -> Path:
        """Scarica un modello nella cache locale e restituisce il percorso locale."""
        spec = self.get_spec(model_id)
        logger.info("Avvio download modello '%s' (%s)...", spec.display_name, spec.source)

        if spec.provider == "torch_hub":
            target = self._single_file(spec)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not self.is_model_downloaded(model_id):
                if model_id == "beat_this":
                    from beat_this.inference import CHECKPOINT_URL

                    url, checksum = CHECKPOINT_URL + "/final0.ckpt", None
                else:
                    url = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + spec.source
                    checksum = "34c22ccb"
                from ghepensai.download_progress import download_file

                download_file(url, target, checksum)
            return target
        if spec.provider == "whisper":
            from ghepensai.download_progress import whisper_snapshot

            return Path(
                whisper_snapshot("large-v3-turbo", str(self.models_dir.parent / "whisper"),
                                 mlx=spec.source == MLX_TURBO)
            )
        if spec.provider == "audio_separator":
            if self.is_model_downloaded(model_id):
                return self._single_file(spec)
            from ghepensai.download_progress import separator_class
            Separator = separator_class()

            sep = Separator(
                model_file_dir=str(self.audio_sep_dir),
                info_only=False,
            )
            sep.download_model_files(spec.source)
            out_path = self.audio_sep_dir / spec.source
            logger.info("✓ Modello audio-separator pronto: %s", out_path)
            return out_path

        if spec.provider == "huggingface":
            from ghepensai.download_progress import snapshot_download

            cached = self._cached_snapshot(spec)
            if cached:
                return cached
            snap_path = snapshot_download(
                repo_id=spec.source,
                cache_dir=str(self.hf_dir),
                allow_patterns=list(BTC_FILES if model_id == "btc_neural_170" else QWEN_FILES),
            )
            logger.info("✓ Modello HuggingFace pronto: %s", snap_path)
            return Path(snap_path)

        raise ValueError(f"Provider non supportato: {spec.provider}")

    def delete_model(self, model_id: str) -> bool:
        """Elimina i file in cache locale del modello specificato."""
        spec = self.get_spec(model_id)
        removed = False

        if spec.provider == "audio_separator":
            target = self.audio_sep_dir / spec.source
            if target.exists():
                target.unlink()
                removed = True
            # Rimuovi eventuale file yaml/config omonimo
            yaml_sidecar = target.with_suffix(".yaml")
            if yaml_sidecar.exists():
                yaml_sidecar.unlink()
        elif spec.provider == "torch_hub":
            target = self._single_file(spec)
            if target.is_file():
                target.unlink()
                removed = True
        elif spec.provider in ("huggingface", "whisper"):
            for d in self._snapshots(spec):
                if d.exists():
                    shutil.rmtree(d)
                    removed = True

        if removed:
            logger.info("🗑 Modello rimosso dalla cache: %s", model_id)
        return removed
