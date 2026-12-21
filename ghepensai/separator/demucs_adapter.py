"""
GhePensAI — Fase 1: Demucs Adapter
=====================================
Responsabilità:
  - Caricare il modello HTDemucs (4-stem) con priorità al device DirectML (AMD RX 7800XT).
  - Eseguire la separazione audio (vocals / bass / drums / other) tramite apply_model().
  - Implementare un sistema di fallback trasparente DirectML → CPU a due livelli:
      Livello 1 (Model Init): se il caricamento del modello su DirectML solleva
                              un'eccezione, ricaricare su CPU e proseguire.
      Livello 2 (Inference):  se apply_model() fallisce durante l'inferenza su
                              DirectML (es. operatore non mappato), spostare il
                              tensore su CPU, rilanciare l'inferenza e proseguire.
  - Salvare le 4 stem WAV in cache (evitare rielaborazione costosa).
  - Restituire un SeparatedTracks con i percorsi ai file prodotti.

Design:
  - La classe DemucsAdapter è stateless rispetto all'audio: riceve AudioInfo, ritorna
    SeparatedTracks. Lo stato (device attivo, modello caricato) è incapsulato in
    DeviceManager e nel campo _model.
  - Il DeviceManager gestisce la logica di selezione e fallback del device, separando
    completamente questa responsabilità dal core dell'adattatore.
  - Logging strutturato a ogni step critico per trasparenza totale sul device usato.

Note su DirectML e HTDemucs:
  - torch-directml espone il device come "privateuseone" (o "privateuseone:0").
  - HTDemucs usa Transformer layers (cross-attention) che potrebbero non avere kernel
    DirectML completi in tutte le versioni. Il fallback gestisce questo caso.
  - Su CPU, torch.set_num_threads(n) sfrutta i core fisici del Ryzen 5 7600 (6C/12T).
    Il numero di thread è configurabile in config.py (WHISPER_CPU_THREADS riusato come
    riferimento, ma esiste DEMUCS_CPU_THREADS separato).
"""

from __future__ import annotations

import hashlib
import logging
import time
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from ghepensai import config
from ghepensai.models import SeparatedTracks
from ghepensai.separator.audio_io import AudioInfo

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Costanti
# ---------------------------------------------------------------------------

# Ordine delle stem come restituito da HTDemucs (4-stem e 6-stem)
HTDEMUCS_STEM_ORDER: tuple[str, ...] = ("drums", "bass", "other", "vocals")
HTDEMUCS_6S_STEM_ORDER: tuple[str, ...] = (
    "drums",
    "bass",
    "other",
    "vocals",
    "guitar",
    "piano",
)

# Numero di thread CPU per Demucs
DEMUCS_CPU_THREADS: int = config.DEMUCS_CPU_THREADS

# Eccezioni che indicano un operatore non supportato su GPU / DirectML
_DML_UNSUPPORTED_EXCEPTIONS: tuple[type[Exception], ...] = (
    RuntimeError,
    NotImplementedError,
    torch.cuda.CudaError if hasattr(torch.cuda, "CudaError") else RuntimeError,
)


# ---------------------------------------------------------------------------
# Eccezioni Custom
# ---------------------------------------------------------------------------


class DemucsError(Exception):
    """Errore generico del DemucsAdapter."""


class ModelLoadError(DemucsError):
    """Il modello Demucs non può essere caricato nemmeno su CPU."""


class SeparationError(DemucsError):
    """La separazione ha fallito su tutti i device disponibili."""


# ---------------------------------------------------------------------------
# DeviceManager — gestione e fallback del device PyTorch (ROCm / CUDA / MPS / DirectML / CPU)
# ---------------------------------------------------------------------------


class DeviceStatus(Enum):
    """Stato corrente del device selezionato."""
    ROCM = auto()       # GPU AMD via ROCm / HIP (Linux)
    CUDA = auto()       # GPU NVIDIA via CUDA
    MPS = auto()        # GPU Apple Silicon via Metal
    DIRECTML = auto()   # GPU AMD/Intel via DirectML (Windows)
    CPU = auto()        # CPU fallback — in uso perché il backend GPU ha fallito
    CPU_ONLY = auto()   # CPU selezionata fin dall'inizio


class DeviceManager:
    """
    Seleziona e gestisce il device PyTorch per Demucs (v2.0 Multi-Backend).

    Strategia di selezione:
      1. Se preferred_device == "cpu" → CPU_ONLY immediatamente.
      2. Se preferred_device == "cuda" e torch.cuda.is_available() → ROCM o CUDA nativo!
         Su Linux con AMD ROCm (RX 7800 XT) e su NVIDIA CUDA, HTDemucs e HTDemucs_6s
         girano interamente su GPU (ComplexFloat FFT supportato nativamente).
      3. Se preferred_device == "mps" → MPS (con guard per HT-model se non supportato).
      4. Se preferred_device contiene "privateuseone" (DirectML su Windows):
         - Guard HT-model: modelli Hybrid Transformer (htdemucs*) vengono forzati su CPU_ONLY
           per prevenire il crash C++ di DirectML su ComplexFloat.
         - Modelli time-domain passano al smoke test DirectML.
      5. Fallback dinamico a due livelli verso CPU tramite fallback_to_cpu().
    """

    def __init__(
        self,
        preferred_device: torch.device | str = config.DEMUCS_DEVICE,
        model_name: str = config.DEMUCS_MODEL,
    ) -> None:
        self.preferred_device = preferred_device
        self.model_name = model_name
        self.status: DeviceStatus
        self.device: torch.device
        self.reason: Optional[str] = None
        self._initialize()

    def _initialize(self) -> None:
        """Acquisisce il device GPU (ROCm/CUDA/MPS/DirectML) o seleziona CPU."""
        pref_str = str(self.preferred_device).lower()
        if pref_str == "cpu":
            self._set_cpu(reason="Dispositivo CPU selezionato esplicitamente dalla config.")
            self.status = DeviceStatus.CPU_ONLY
            return

        _is_ht_model = (
            self.model_name.lower().startswith("ht")
            or "htdemucs" in self.model_name.lower()
        )

        # ── Path 1: ROCm / CUDA nativo ────────────────────────────────────
        if pref_str.startswith("cuda") and torch.cuda.is_available():
            try:
                dev = torch.device("cuda")
                if _is_ht_model:
                    # Verifica veloce FFT complessa su GPU
                    _c = torch.zeros(8, dtype=torch.complex64, device=dev)
                    _ = torch.fft.fft(_c)
                    del _c
                self.device = dev
                is_rocm = getattr(torch.version, "hip", None) is not None
                self.status = DeviceStatus.ROCM if is_rocm else DeviceStatus.CUDA
                logger.info(
                    "✓ Device GPU %s acquisito per Demucs (%s)",
                    self.device_label,
                    self.model_name,
                )
                return
            except Exception as exc:
                self._set_cpu(reason=f"Inizializzazione CUDA/ROCm fallita: {exc}")
                self.status = DeviceStatus.CPU_ONLY
                return

        # ── Path 2: Apple Silicon MPS ─────────────────────────────────────
        if pref_str == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            if _is_ht_model:
                self._set_cpu(
                    reason=f"MPS bypassato per '{self.model_name}' (ComplexFloat FFT su CPU)."
                )
                self.status = DeviceStatus.CPU_ONLY
                return
            self.device = torch.device("mps")
            self.status = DeviceStatus.MPS
            return

        # ── Path 3: DirectML (Windows) con Guard HT-model ─────────────────
        if "privateuseone" in pref_str and _is_ht_model:
            self._set_cpu(
                reason=(
                    f"DirectML bypassato: '{self.model_name}' è un modello Hybrid Transformer "
                    "che usa FFT/STFT con tensori ComplexFloat — incompatibili con DirectML. "
                    "Usa 'demucs' o 'mdx_extra' per sfruttare la GPU AMD RX 7800XT."
                )
            )
            self.status = DeviceStatus.CPU_ONLY
            return

        try:
            import torch_directml  # type: ignore[import]
            if isinstance(self.preferred_device, torch.device):
                dml_device = self.preferred_device
            else:
                dml_device = torch.device(pref_str) if ":" in pref_str else torch_directml.device()
            _test = torch.zeros(4, 4).to(dml_device)
            del _test
            self.device = dml_device
            self.status = DeviceStatus.DIRECTML
            logger.info(
                "✓ Device DirectML acquisito: %s", self.device
            )
        except ImportError:
            self._set_cpu(
                reason="torch-directml non installato. "
                       "Installa con: pip install torch-directml"
            )
            self.status = DeviceStatus.CPU_ONLY
        except Exception as exc:
            self._set_cpu(
                reason=f"DirectML smoke test fallito: {exc}. "
                       "Il device AMD potrebbe non essere supportato in questa sessione."
            )
            self.status = DeviceStatus.CPU_ONLY

    def fallback_to_cpu(self, reason: str) -> torch.device:
        """Commuta il device attivo su CPU e aggiorna lo stato interno."""
        self._set_cpu(reason=reason)
        self.status = DeviceStatus.CPU
        return self.device

    def _set_cpu(self, reason: str) -> None:
        """Imposta CPU come device attivo e configura i thread paralleli."""
        torch.set_num_threads(DEMUCS_CPU_THREADS)
        self.device = torch.device("cpu")
        self.reason = reason
        logger.warning(
            "⚠ Fallback su CPU (%d thread) — Motivo: %s",
            DEMUCS_CPU_THREADS,
            reason,
        )

    @property
    def is_directml(self) -> bool:
        return self.status == DeviceStatus.DIRECTML

    @property
    def is_gpu(self) -> bool:
        return self.status in (
            DeviceStatus.ROCM,
            DeviceStatus.CUDA,
            DeviceStatus.MPS,
            DeviceStatus.DIRECTML,
        )

    @property
    def device_label(self) -> str:
        """Etichetta leggibile del device per il logging."""
        if self.status == DeviceStatus.ROCM:
            dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "AMD ROCm"
            return f"AMD ROCm ({dev_name})"
        if self.status == DeviceStatus.CUDA:
            dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NVIDIA CUDA"
            return f"NVIDIA CUDA ({dev_name})"
        if self.status == DeviceStatus.MPS:
            return "Apple Silicon MPS"
        if self.status == DeviceStatus.DIRECTML:
            return f"DirectML ({self.device})"
        return f"CPU ({DEMUCS_CPU_THREADS} thread)"


# ---------------------------------------------------------------------------
# DemucsAdapter — separazione audio principale (4-stem & 6-stem + RoFormer)
# ---------------------------------------------------------------------------


class DemucsAdapter:
    """
    Adattatore per HTDemucs (4-stem `htdemucs` e 6-stem `htdemucs_6s`) con
    accelerazione GPU (ROCm / CUDA / MPS / DirectML) e fallback trasparente su CPU.
    Supporta opzionalmente `Mel-Band RoFormer` (via `audio-separator`) per
    estrarre una traccia vocale ultra-pulita.
    """

    def __init__(
        self,
        model_name: str = config.DEMUCS_MODEL,
        cache_dir: Path = config.CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) / "demucs"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device_manager = DeviceManager(
            preferred_device=config.DEMUCS_DEVICE, model_name=self.model_name
        )
        self._model = None  # caricamento lazy

    # ── Public API ─────────────────────────────────────────────────────────

    def separate(self, audio_info: AudioInfo) -> SeparatedTracks:
        """
        Esegue la separazione (4-stem o 6-stem) del file audio.
        """
        logger.info(
            "━━━━ Demucs Separation (%s) ━━━━  File: %s  Device: %s",
            self.model_name,
            audio_info.original_path.name,
            self.device_manager.device_label,
        )

        # ── Step 1: Cache check ───────────────────────────────────────────
        stem_dir = self._stem_cache_dir(audio_info)
        cached = self._check_stem_cache(stem_dir, audio_info)
        if cached:
            logger.info("✓ Cache hit Demucs: stem già presenti in %s", stem_dir)
            return cached

        # ── Step 2: Caricamento modello (Livello 1 fallback) ──────────────
        model = self._load_model()

        # ── Step 3: Preparazione tensore audio ────────────────────────────
        waveform = self._audio_info_to_tensor(audio_info)

        # ── Step 4: Inferenza (Livello 2 fallback) ────────────────────────
        sources = self._run_inference(model, waveform)

        # ── Step 5: Salvataggio stem e costruzione output ─────────────────
        stem_paths = self._save_stems(sources, stem_dir, audio_info.sample_rate)

        # ── Step 5b: Opzionale Mel-Band RoFormer per vocals ultra-puliti ──
        if config.USE_ROFORMER_VOCALS:
            roformer_vocals = self._try_roformer_vocals(audio_info, stem_dir)
            if roformer_vocals is not None:
                stem_paths["vocals"] = roformer_vocals

        tracks = self._build_separated_tracks(stem_paths, audio_info)

        logger.info(
            "✓ Separazione completata. Stem salvate in: %s", stem_dir
        )
        return tracks

    def clear_model(self) -> None:
        """Libera il modello dalla memoria (RAM e VRAM)."""
        if self._model is not None:
            del self._model
            self._model = None
            from ghepensai.hardware import HardwareBackendManager
            HardwareBackendManager.clear_memory()
            logger.debug("Modello Demucs scaricato dalla memoria.")

    # ── Livello 1: Caricamento modello con fallback GPU → CPU ──────────────

    def _load_model(self):
        if self._model is not None:
            return self._model

        logger.info(
            "Caricamento modello '%s' su %s...",
            self.model_name,
            self.device_manager.device_label,
        )
        t0 = time.perf_counter()

        try:
            self._model = self._load_model_on_device(self.device_manager.device)
            elapsed = time.perf_counter() - t0
            logger.info(
                "✓ Modello caricato su %s in %.1fs",
                self.device_manager.device_label,
                elapsed,
            )
            return self._model

        except _DML_UNSUPPORTED_EXCEPTIONS as exc:
            if not self.device_manager.is_gpu:
                raise ModelLoadError(
                    f"Impossibile caricare '{self.model_name}' anche su CPU: {exc}"
                ) from exc

            # ── FALLBACK LIVELLO 1 ─────────────────────────────────────
            logger.warning(
                "✗ Caricamento su GPU (%s) fallito: %s",
                self.device_manager.device_label,
                exc,
            )
            fallback_device = self.device_manager.fallback_to_cpu(
                reason=f"Eccezione durante il caricamento del modello: {type(exc).__name__}: {exc}"
            )
            logger.info(
                "↩ Ripristino caricamento modello su %s...",
                self.device_manager.device_label,
            )
            try:
                self._model = self._load_model_on_device(fallback_device)
                elapsed = time.perf_counter() - t0
                logger.info(
                    "✓ Modello caricato su CPU (fallback) in %.1fs", elapsed
                )
                return self._model
            except Exception as cpu_exc:
                raise ModelLoadError(
                    f"Impossibile caricare '{self.model_name}' su nessun device.\n"
                    f"  GPU: {exc}\n"
                    f"  CPU: {cpu_exc}"
                ) from cpu_exc

    def _load_model_on_device(self, device: torch.device):
        from demucs.pretrained import get_model  # type: ignore[import]
        from ghepensai.download_progress import prepare_torch_checkpoint, progress_sink

        if progress_sink.get() is not None:
            from demucs.pretrained import REMOTE_ROOT, _parse_remote_files
            import yaml

            files = _parse_remote_files(REMOTE_ROOT / "files.txt")
            bag = REMOTE_ROOT / f"{self.model_name}.yaml"
            signatures = yaml.safe_load(bag.read_text())["models"] if bag.is_file() else [self.model_name]
            for signature in signatures:
                if url := files.get(signature):
                    filename = url.rsplit("/", 1)[-1]
                    prepare_torch_checkpoint(url, filename, Path(filename).stem.split("-")[-1])

        model = get_model(self.model_name)
        model.to(device)
        model.eval()
        return model

    # ── Livello 2: Inferenza con fallback GPU → CPU ────────────────────────

    def _run_inference(
        self, model, waveform: torch.Tensor
    ) -> torch.Tensor:
        from demucs.apply import apply_model  # type: ignore[import]

        if self.device_manager.is_gpu:
            logger.info("Separazione avviata su GPU (%s)", self.device_manager.device_label)
        else:
            logger.info("Separazione avviata su CPU (%d thread)", DEMUCS_CPU_THREADS)

        t0 = time.perf_counter()

        try:
            with torch.no_grad():
                sources = apply_model(
                    model,
                    waveform,
                    device=self.device_manager.device,
                    shifts=0,
                    overlap=0.10,
                    progress=False,
                    num_workers=0,
                )
            elapsed = time.perf_counter() - t0
            logger.info(
                "✓ Inferenza completata su %s in %.1fs",
                self.device_manager.device_label,
                elapsed,
            )
            return sources.cpu()

        except _DML_UNSUPPORTED_EXCEPTIONS as exc:
            if not self.device_manager.is_gpu:
                raise SeparationError(
                    f"Inferenza fallita su CPU: {exc}"
                ) from exc

            # ── FALLBACK LIVELLO 2 ─────────────────────────────────────
            logger.warning(
                "✗ Inferenza su GPU (%s) interrotta: %s\n"
                "  Spostamento su CPU in corso...",
                self.device_manager.device_label,
                exc,
            )
            fallback_device = self.device_manager.fallback_to_cpu(
                reason=f"Operatore non supportato durante apply_model: "
                       f"{type(exc).__name__}: {exc}"
            )

            model.to(fallback_device)
            waveform_cpu = waveform.to(fallback_device)

            logger.info(
                "↩ Ripresa inferenza su %s...", self.device_manager.device_label
            )
            try:
                t1 = time.perf_counter()
                with torch.no_grad():
                    sources = apply_model(
                        model,
                        waveform_cpu,
                        device=fallback_device,
                        shifts=0,
                        overlap=0.10,
                        progress=False,
                        num_workers=0,
                    )
                elapsed = time.perf_counter() - t1
                logger.info(
                    "✓ Inferenza completata su CPU (fallback) in %.1fs", elapsed
                )
                return sources.cpu()
            except Exception as cpu_exc:
                raise SeparationError(
                    f"Inferenza fallita su tutti i device.\n"
                    f"  GPU: {exc}\n"
                    f"  CPU: {cpu_exc}"
                ) from cpu_exc

    # ── Helpers interni ────────────────────────────────────────────────────

    def _try_roformer_vocals(self, audio_info: AudioInfo, stem_dir: Path) -> Optional[Path]:
        """
        Tenta di estrarre la traccia vocale tramite Mel-Band / BS-RoFormer
        (usando `audio-separator`) per un isolamento vocale superiore.
        In caso di errore o assenza del pacchetto, ritorna None (usando la stem Demucs).
        """
        roformer_out = stem_dir / "vocals_roformer.wav"
        if roformer_out.exists() and roformer_out.stat().st_size > 0:
            return roformer_out
        try:
            from ghepensai.download_progress import separator_class
            Separator = separator_class()
            logger.info("Avvio estrazione vocale ad alta precisione con RoFormer (%s)...", config.ROFORMER_MODEL)
            sep = Separator(
                output_dir=str(stem_dir),
                model_file_dir=str(self.cache_dir / "roformer"),
                output_single_stem="Vocals",
                sample_rate=audio_info.sample_rate,
            )
            sep.load_model(model_filename=config.ROFORMER_MODEL)
            out_files = sep.separate(str(audio_info.wav_path))
            if out_files:
                produced = Path(out_files[0])
                if not produced.is_absolute():
                    produced = stem_dir / produced
                if produced.exists():
                    produced.replace(roformer_out)
                    logger.info("✓ Traccia vocale RoFormer salvata: %s", roformer_out.name)
                    return roformer_out
        except Exception as exc:
            logger.warning("RoFormer non disponibile o fallito (%s), uso vocals Demucs.", exc)
        return None

    def _audio_info_to_tensor(self, audio_info: AudioInfo) -> torch.Tensor:
        """
        Carica il WAV come array NumPy e lo converte in tensore PyTorch
        con shape [1, channels, samples], spostato sul device attivo.
        """
        logger.debug("Preparazione tensore da %s", audio_info.wav_path)
        audio_np, sr = audio_info.load_array()  # shape: [samples, channels], float32

        audio_tensor = torch.from_numpy(audio_np.T).unsqueeze(0)  # [1, C, T]

        if audio_tensor.shape[1] == 1:
            logger.debug("Audio sorgente mono (1 canale) rilevato: espansione a stereo (2 canali) per Demucs.")
            audio_tensor = audio_tensor.repeat(1, 2, 1)

        return audio_tensor.to(self.device_manager.device)

    def _stem_cache_dir(self, audio_info: AudioInfo) -> Path:
        hash_input = f"{audio_info.original_path}_{self.model_name}"
        path_hash = hashlib.md5(hash_input.encode()).hexdigest()[:10]
        stem_name = audio_info.original_path.stem[:24]
        return self.cache_dir / f"{stem_name}_{path_hash}"

    def _check_stem_cache(
        self, stem_dir: Path, audio_info: AudioInfo
    ) -> Optional[SeparatedTracks]:
        """
        Controlla se le stem WAV sono già presenti nella cache.
        Richiede almeno le 4 stem base (drums, bass, other, vocals) e include
        automaticamente guitar e piano se presenti (6-stem).
        """
        if not stem_dir.exists():
            return None

        expected = {name: stem_dir / f"{name}.wav" for name in HTDEMUCS_STEM_ORDER}
        if not all(p.exists() and p.stat().st_size > 0 for p in expected.values()):
            logger.debug("Cache parziale trovata in %s — rielaborazione necessaria.", stem_dir)
            return None

        # Controlla se esistono anche le stem extra del modello 6s
        for extra in ("guitar", "piano"):
            extra_p = stem_dir / f"{extra}.wav"
            if extra_p.exists() and extra_p.stat().st_size > 0:
                expected[extra] = extra_p

        roformer_p = stem_dir / "vocals_roformer.wav"
        if config.USE_ROFORMER_VOCALS and roformer_p.exists() and roformer_p.stat().st_size > 0:
            expected["vocals"] = roformer_p

        return self._build_separated_tracks(expected, audio_info)

    def _save_stems(
        self,
        sources: torch.Tensor,
        stem_dir: Path,
        sample_rate: int,
    ) -> dict[str, Path]:
        """
        Salva il tensore delle stem come file WAV PCM-16.
        Supporta sia output a 4 stem (`htdemucs`) sia a 6 stem (`htdemucs_6s`).
        """
        stem_dir.mkdir(parents=True, exist_ok=True)
        stem_paths: dict[str, Path] = {}

        # sources shape: [batch=1, n_stems, channels, samples]
        stems_np = sources.squeeze(0).numpy()  # [n_stems, channels, samples]
        n_stems = stems_np.shape[0]
        stem_order = (
            HTDEMUCS_6S_STEM_ORDER
            if n_stems == len(HTDEMUCS_6S_STEM_ORDER)
            else HTDEMUCS_STEM_ORDER[:n_stems]
        )

        for idx, stem_name in enumerate(stem_order):
            stem_audio = stems_np[idx]          # [channels, samples]
            stem_audio_t = stem_audio.T         # [samples, channels] per soundfile

            out_path = stem_dir / f"{stem_name}.wav"
            sf.write(
                str(out_path),
                stem_audio_t,
                samplerate=sample_rate,
                subtype="PCM_16",
            )
            stem_paths[stem_name] = out_path
            logger.debug("  Stem salvata: %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)

        return stem_paths

    def _build_separated_tracks(
        self,
        stem_paths: dict[str, Path],
        audio_info: AudioInfo,
    ) -> SeparatedTracks:
        """Costruisce il modello SeparatedTracks dai percorsi delle stem (4 o 6 stem)."""
        return SeparatedTracks(
            vocals_path=str(stem_paths["vocals"]),
            accompaniment_path=str(stem_paths["other"]),
            bass_path=str(stem_paths["bass"]) if "bass" in stem_paths else None,
            drums_path=str(stem_paths["drums"]) if "drums" in stem_paths else None,
            guitar_path=str(stem_paths["guitar"]) if "guitar" in stem_paths else None,
            piano_path=str(stem_paths["piano"]) if "piano" in stem_paths else None,
            sample_rate=audio_info.sample_rate,
            duration_seconds=audio_info.duration_seconds,
            source_path=str(audio_info.original_path),
        )


# ---------------------------------------------------------------------------
# Funzione convenience (API semplificata per CLI e test)
# ---------------------------------------------------------------------------


def separate_audio(
    audio_info: AudioInfo,
    model_name: str = config.DEMUCS_MODEL,
    cache_dir: Path = config.CACHE_DIR,
) -> SeparatedTracks:
    """
    Entry point semplificato per la separazione audio.
    Crea un DemucsAdapter e invoca separate() in un'unica chiamata.
    """
    adapter = DemucsAdapter(model_name=model_name, cache_dir=cache_dir)
    try:
        return adapter.separate(audio_info)
    finally:
        adapter.clear_model()

