"""
GhePensAI Studio v3.0 — Local Model Manager
===========================================
Gestisce inventario, stato di cache su disco, download on-demand e pulizia
di tutti i modelli AI locali (audio-separator & HuggingFace Hub).
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ghepensai import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadati di un modello AI locale gestito da GhePensAI Studio."""

    id: str
    display_name: str
    provider: str  # "audio_separator" | "huggingface"
    source: str    # filename ckpt/onnx o HF repo_id
    tier: str      # "studio" | "portable" | "both"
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
        role="Separazione 2-Stem Voce/Base (SOTA Studio)",
        size_mb_approx=450,
        phase_tag="phase1",
    ),
    "mdx_fast_2stem": ModelSpec(
        id="mdx_fast_2stem",
        display_name="Kim Vocal 2 (ONNX)",
        provider="audio_separator",
        source=config.MDX_PORTABLE_2STEM,
        tier="portable",
        role="Separazione 2-Stem Veloce (ONNX Portatile)",
        size_mb_approx=65,
        phase_tag="phase1",
    ),
    "btc_neural_170": ModelSpec(
        id="btc_neural_170",
        display_name="BTC Transformer 170 Accordi",
        provider="huggingface",
        source=config.BTC_NEURAL_REPO,
        tier="both",
        role="Riconoscimento Neurale Accordi BTC 170+ (Top-3)",
        size_mb_approx=25,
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
        role="Allineatore Sillabico Millimetrico",
        size_mb_approx=1250,
        phase_tag="phase1",
    ),
    "bs_roformer_6stem": ModelSpec(
        id="bs_roformer_6stem",
        display_name="BS-RoFormer SW 6-Stem",
        provider="audio_separator",
        source=config.ROFORMER_STUDIO_6STEM,
        tier="studio",
        role="Separazione 6-Stem Sala Prove / Tab (Fase 2-3)",
        size_mb_approx=520,
        phase_tag="phase2_3",
    ),
    "dereverb_roformer": ModelSpec(
        id="dereverb_roformer",
        display_name="Mel-Band RoFormer De-Reverb",
        provider="audio_separator",
        source=config.ROFORMER_DEREVERB,
        tier="studio",
        role="Asciuga Rimbombo Sala Prove (Fase 2)",
        size_mb_approx=430,
        phase_tag="phase2_3",
    ),
}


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

    def is_model_downloaded(self, model_id: str) -> bool:
        spec = self.get_spec(model_id)
        if spec.provider == "audio_separator":
            target = self.audio_sep_dir / spec.source
            return target.exists() and target.stat().st_size > 1024
        if spec.provider == "huggingface":
            for d in self._hf_repo_dirs(spec.source):
                snapshots = d / "snapshots"
                if snapshots.exists() and any(snapshots.iterdir()):
                    return True
        return False

    def get_model_disk_bytes(self, model_id: str) -> int:
        spec = self.get_spec(model_id)
        if spec.provider == "audio_separator":
            target = self.audio_sep_dir / spec.source
            return target.stat().st_size if target.exists() else 0
        if spec.provider == "huggingface":
            for d in self._hf_repo_dirs(spec.source):
                if d.exists():
                    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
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

        if spec.provider == "audio_separator":
            from audio_separator.separator import Separator  # type: ignore[import]

            sep = Separator(
                model_file_dir=str(self.audio_sep_dir),
                info_only=False,
            )
            sep.download_model_files(spec.source)
            out_path = self.audio_sep_dir / spec.source
            logger.info("✓ Modello audio-separator pronto: %s", out_path)
            return out_path

        if spec.provider == "huggingface":
            from huggingface_hub import snapshot_download

            snap_path = snapshot_download(
                repo_id=spec.source,
                cache_dir=str(self.hf_dir),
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
        elif spec.provider == "huggingface":
            for d in self._hf_repo_dirs(spec.source):
                if d.exists():
                    shutil.rmtree(d)
                    removed = True

        if removed:
            logger.info("🗑 Modello rimosso dalla cache: %s", model_id)
        return removed
