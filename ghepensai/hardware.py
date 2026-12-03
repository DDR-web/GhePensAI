"""
GhePensAI — Gestore Hardware Multi-Backend Universale (v2.0)
============================================================
Rileva e configura automaticamente l'acceleratore hardware ottimale su
qualsiasi sistema operativo (Linux, Windows, macOS) per garantire:
  1. Massima velocità su GPU dedicate (AMD ROCm RX 7800 XT, NVIDIA CUDA, Apple MPS).
  2. Supporto DirectML / ONNX su Windows per GPU AMD/Intel.
  3. Allocazione intelligente dei thread CPU (distinguendo core fisici e logici)
     per evitare il context-switch thrashing su PC portatili o privi di GPU.
"""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional

# Pre-carica ctranslate2 PRIMA di torch per evitare conflitti di simboli C++
# (libstdc++ / libgomp) con le librerie ROCm/HIP su Linux.
try:
    import ctranslate2 as _ct2  # noqa: F401
except Exception:
    pass

import torch

logger = logging.getLogger(__name__)


class AcceleratorType(str, Enum):
    """Tipo di acceleratore hardware rilevato."""
    ROCM     = "rocm"      # AMD GPU via ROCm / HIP (es. Radeon RX 7800 XT su Linux)
    CUDA     = "cuda"      # NVIDIA GPU via CUDA
    MPS      = "mps"       # Apple Silicon (M1/M2/M3/M4)
    DIRECTML = "directml"  # Windows DirectML (GPU AMD/Intel/NVIDIA via privateuseone)
    CPU      = "cpu"       # CPU multi-thread


@dataclass(frozen=True)
class HardwareProfile:
    """Profilo hardware completo della macchina."""
    accelerator: AcceleratorType
    torch_device: torch.device
    device_name: str
    vram_gb: float
    physical_cores: int
    logical_cores: int
    supports_complex_fft: bool
    supports_fp16: bool
    supports_bf16: bool

    @property
    def is_gpu(self) -> bool:
        return self.accelerator != AcceleratorType.CPU

    @property
    def recommended_cpu_threads(self) -> int:
        """Numero ottimale di thread CPU per evitare contention SMT/HyperThreading."""
        return max(1, self.physical_cores)

    @property
    def short_badge(self) -> str:
        """Etichetta compatta per GUI e CLI."""
        if self.accelerator == AcceleratorType.ROCM:
            vram_str = f" ({self.vram_gb:.0f}GB)" if self.vram_gb > 0 else ""
            return f"GPU AMD ROCm: {self.device_name}{vram_str}"
        if self.accelerator == AcceleratorType.CUDA:
            vram_str = f" ({self.vram_gb:.0f}GB)" if self.vram_gb > 0 else ""
            return f"GPU NVIDIA CUDA: {self.device_name}{vram_str}"
        if self.accelerator == AcceleratorType.MPS:
            return f"GPU Apple Silicon (MPS): {self.device_name}"
        if self.accelerator == AcceleratorType.DIRECTML:
            return f"GPU DirectML: {self.device_name}"
        return f"CPU ({self.physical_cores}C/{self.logical_cores}T)"


def get_cpu_core_counts() -> tuple[int, int]:
    """
    Restituisce (physical_cores, logical_cores).
    Per carichi pesanti (CTranslate2, PyTorch ATen, FFT), usare i soli core
    fisici evita il degrado da HyperThreading/SMT contention.
    """
    logical = os.cpu_count() or 8
    physical = max(1, logical // 2)

    # Su Linux prova a leggere il numero esatto di core fisici da /proc/cpuinfo
    try:
        if os.path.exists("/proc/cpuinfo"):
            core_ids = set()
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("core id"):
                        core_ids.add(line.split(":", 1)[1].strip())
            if core_ids:
                physical = len(core_ids)
    except Exception:
        pass

    return physical, logical


class HardwareBackendManager:
    """
    Singleton/Utility per l'auto-detection dell'hardware e la selezione
    del device ottimale per ciascuna fase della pipeline.
    """

    _cached_profile: Optional[HardwareProfile] = None

    @classmethod
    def detect_profile(cls, force_refresh: bool = False) -> HardwareProfile:
        """Rileva il profilo hardware del sistema (con caching)."""
        if cls._cached_profile is not None and not force_refresh:
            return cls._cached_profile

        physical_cores, logical_cores = get_cpu_core_counts()

        # 1. Controlla override esplicito da variabile d'ambiente
        env_force = os.getenv("GHEPENSAI_DEVICE", "auto").strip().lower()
        if env_force == "cpu":
            cls._cached_profile = HardwareProfile(
                accelerator=AcceleratorType.CPU,
                torch_device=torch.device("cpu"),
                device_name="CPU (forced via env)",
                vram_gb=0.0,
                physical_cores=physical_cores,
                logical_cores=logical_cores,
                supports_complex_fft=True,
                supports_fp16=False,
                supports_bf16=False,
            )
            return cls._cached_profile

        # 2. CUDA / AMD ROCm (HIP espone l'interfaccia torch.cuda)
        if torch.cuda.is_available():
            try:
                dev_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                vram_gb = getattr(props, "total_memory", 0) / (1024 ** 3)
                is_rocm = getattr(torch.version, "hip", None) is not None

                # Verifica supporto reale a ComplexFloat FFT sulla GPU
                supports_complex = True
                try:
                    _x = torch.zeros(16, dtype=torch.complex64, device="cuda")
                    _ = torch.fft.fft(_x)
                    del _x
                except Exception:
                    supports_complex = False

                accel_type = AcceleratorType.ROCM if is_rocm else AcceleratorType.CUDA
                cls._cached_profile = HardwareProfile(
                    accelerator=accel_type,
                    torch_device=torch.device("cuda"),
                    device_name=dev_name,
                    vram_gb=round(vram_gb, 1),
                    physical_cores=physical_cores,
                    logical_cores=logical_cores,
                    supports_complex_fft=supports_complex,
                    supports_fp16=True,
                    supports_bf16=getattr(torch.cuda, "is_bf16_supported", lambda: False)(),
                )
                logger.info("✓ Acceleratore GPU rilevato: %s", cls._cached_profile.short_badge)
                return cls._cached_profile
            except Exception as exc:
                logger.warning("Rilevamento CUDA/ROCm fallito (%s), provo fallback...", exc)

        # 3. Apple Silicon MPS
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                cls._cached_profile = HardwareProfile(
                    accelerator=AcceleratorType.MPS,
                    torch_device=torch.device("mps"),
                    device_name="Apple Silicon Unified Memory",
                    vram_gb=0.0,
                    physical_cores=physical_cores,
                    logical_cores=logical_cores,
                    supports_complex_fft=False,  # MPS ha supporto parziale a ComplexFloat
                    supports_fp16=True,
                    supports_bf16=False,
                )
                logger.info("✓ Acceleratore Apple MPS rilevato")
                return cls._cached_profile
            except Exception:
                pass

        # 4. Windows DirectML
        try:
            import torch_directml  # type: ignore[import]
            dml_dev = torch_directml.device()
            _t = torch.zeros(2, 2).to(dml_dev)
            del _t
            cls._cached_profile = HardwareProfile(
                accelerator=AcceleratorType.DIRECTML,
                torch_device=dml_dev,
                device_name=torch_directml.device_name(0) if hasattr(torch_directml, "device_name") else "DirectML GPU",
                vram_gb=0.0,
                physical_cores=physical_cores,
                logical_cores=logical_cores,
                supports_complex_fft=False,  # DirectML crasha su ComplexFloat FFT
                supports_fp16=True,
                supports_bf16=False,
            )
            logger.info("✓ Acceleratore DirectML rilevato: %s", cls._cached_profile.short_badge)
            return cls._cached_profile
        except Exception:
            pass

        # 5. Fallback CPU
        cls._cached_profile = HardwareProfile(
            accelerator=AcceleratorType.CPU,
            torch_device=torch.device("cpu"),
            device_name="CPU Multi-Core",
            vram_gb=0.0,
            physical_cores=physical_cores,
            logical_cores=logical_cores,
            supports_complex_fft=True,
            supports_fp16=False,
            supports_bf16=False,
        )
        return cls._cached_profile

    @classmethod
    def get_device_for_task(
        cls,
        task: str = "general",
        requires_complex_fft: bool = False,
        preferred: Optional[str | torch.device] = None,
    ) -> str:
        """
        Restituisce la stringa del device ottimale ('cuda', 'mps', 'privateuseone', 'cpu')
        per uno specifico task.
        - Se `task == 'whisper'` (CTranslate2): usa 'cuda' solo se ctranslate2 vede GPU CUDA,
          altrimenti 'cpu' (mentre Qwen3-ASR / ForcedAligner gira nativamente su PyTorch ROCm/CUDA!).
        - Se `requires_complex_fft=True` (es. HTDemucs) e il backend attivo è
          DirectML o MPS, esegue il fallback automatico su 'cpu', mentre su ROCm e CUDA usa 'cuda'!
        """
        if preferred is not None and str(preferred).lower() not in ("auto", ""):
            pref_str = str(preferred).lower()
            if pref_str == "cpu":
                return "cpu"
            return str(preferred)

        profile = cls.detect_profile()

        if task == "whisper":
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0:
                    return "cuda"
            except Exception:
                pass
            return "cpu"

        if requires_complex_fft and not profile.supports_complex_fft:
            logger.info(
                "Task '%s' richiede ComplexFloat FFT non supportata da %s -> uso CPU (%d core)",
                task,
                profile.accelerator.value,
                profile.physical_cores,
            )
            return "cpu"

        return str(profile.torch_device)

    @classmethod
    def get_whisper_compute_type(cls) -> str:
        """Restituisce il compute_type ottimale per faster-whisper (CTranslate2)."""
        dev = cls.get_device_for_task("whisper")
        if dev == "cuda":
            return "float16"
        return "int8"

    @classmethod
    def clear_memory(cls) -> None:
        """Libera la memoria RAM e VRAM allocata dai modelli."""
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
