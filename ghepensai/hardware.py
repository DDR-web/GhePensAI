"""
GhePensAI — Gestore Hardware Multi-Backend Universale & Auto-Tier (v3.0)
========================================================================
Rileva e configura automaticamente acceleratore hardware e PerformanceTier:
  - STUDIO:   GPU ROCm/CUDA con >= 7.5 GB VRAM oppure Apple Silicon MPS.
  - PORTABLE: CPU, DirectML o GPU con < 7.5 GB VRAM.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import site
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

# Abilita kernel AOTriton / FlashAttention sperimentali su GPU AMD RDNA3 ROCm
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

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


class PerformanceTier(str, Enum):
    """Profilo prestazionale Auto-Tier di GhePensAI Studio 3.0."""
    STUDIO   = "studio"    # GPU >= 7.5 GB VRAM (ROCm/CUDA) o Apple MPS
    PORTABLE = "portable"  # CPU, DirectML o GPU < 7.5 GB VRAM


def compute_auto_tier(
    accelerator: AcceleratorType,
    vram_gb: float,
    override: Optional[str] = None,
) -> PerformanceTier:
    """Calcola il PerformanceTier automatico, rispettando eventuali override."""
    env_override = (override or os.getenv("GHEPENSAI_TIER", "auto")).strip().lower()
    if env_override == PerformanceTier.STUDIO.value:
        return PerformanceTier.STUDIO
    if env_override == PerformanceTier.PORTABLE.value:
        return PerformanceTier.PORTABLE

    if accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA) and vram_gb >= 7.5:
        return PerformanceTier.STUDIO
    if accelerator == AcceleratorType.MPS:
        return PerformanceTier.STUDIO
    return PerformanceTier.PORTABLE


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
    tier: Optional[PerformanceTier] = None

    def __post_init__(self) -> None:
        if self.tier is None:
            computed = compute_auto_tier(self.accelerator, self.vram_gb)
            object.__setattr__(self, "tier", computed)

    @property
    def is_gpu(self) -> bool:
        return self.accelerator != AcceleratorType.CPU

    @property
    def recommended_cpu_threads(self) -> int:
        """Numero ottimale di thread CPU per evitare contention SMT/HyperThreading."""
        return max(1, self.physical_cores)

    @property
    def short_badge(self) -> str:
        """Etichetta compatta per Studio UI e CLI."""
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
    """Restituisce (physical_cores, logical_cores)."""
    logical = os.cpu_count() or 8
    physical = max(1, logical // 2)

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


_NVIDIA_LIBS_PRELOADED = False


def _preload_nvidia_venv_libs() -> None:
    """
    Pre-carica con RTLD_GLOBAL le librerie condivise NVIDIA installate nel venv
    (es. nvidia-cublas-cu12 / nvidia-cudnn-cu12) così che CTranslate2 riesca a
    risolvere `dlopen("libcublas.so.12")` anche senza LD_LIBRARY_PATH configurato.
    """
    global _NVIDIA_LIBS_PRELOADED
    if _NVIDIA_LIBS_PRELOADED or not sys.platform.startswith("linux"):
        return
    _NVIDIA_LIBS_PRELOADED = True

    raw_roots: list[str] = []
    try:
        raw_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            raw_roots.append(user_site)
    except Exception:
        pass
    raw_roots.extend(p for p in sys.path if p)

    seen_roots: set[Path] = set()
    candidate_roots: list[Path] = []
    for raw in raw_roots:
        try:
            root = Path(raw).resolve()
        except Exception:
            continue
        if root not in seen_roots and root.is_dir():
            seen_roots.add(root)
            candidate_roots.append(root)

    # Ordine di dipendenza: libcublasLt.so.12 prima di libcublas.so.12
    rel_libs = (
        ("nvidia", "cuda_runtime", "lib", "libcudart.so.12"),
        ("nvidia", "cublas", "lib", "libcublasLt.so.12"),
        ("nvidia", "cublas", "lib", "libcublas.so.12"),
        ("nvidia", "cudnn", "lib", "libcudnn_ops.so.9"),
        ("nvidia", "cudnn", "lib", "libcudnn_cnn.so.9"),
        ("nvidia", "cudnn", "lib", "libcudnn.so.9"),
        ("nvidia", "cudnn", "lib", "libcudnn.so.8"),
    )
    for root in candidate_roots:
        for parts in rel_libs:
            lib_path = root.joinpath(*parts)
            if lib_path.is_file():
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _can_load_cublas12() -> bool:
    """Verifica se libcublas.so.12 (o cublas64_12.dll su Windows) è realmente caricabile."""
    if sys.platform.startswith("linux"):
        _preload_nvidia_venv_libs()
        try:
            ctypes.CDLL("libcublas.so.12")
            return True
        except OSError:
            return False

    if sys.platform == "win32":
        try:
            roots: list[str] = []
            try:
                roots.extend(site.getsitepackages())
            except Exception:
                pass
            roots.extend(p for p in sys.path if p)
            for raw in roots:
                bin_dir = Path(raw) / "nvidia" / "cublas" / "bin"
                if bin_dir.is_dir() and hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except OSError:
                        pass
            ctypes.CDLL("cublas64_12.dll")
            return True
        except OSError:
            return False

    return False


def _select_best_cuda_device() -> int:
    """
    Sceglie l'indice della GPU dedicata migliore quando sono presenti più GPU
    (es. GPU integrata + dedicata AMD/NVIDIA) senza `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`.
    """
    count = torch.cuda.device_count()
    if count <= 1:
        return 0

    if sys.platform == "win32":
        try:
            from ghepensai.windows_gpu import inventory, key

            ranked = [key(g.name) for g in inventory()]
            torch_names = [key(torch.cuda.get_device_name(i)) for i in range(count)]
            for target in ranked:
                if target in torch_names:
                    return torch_names.index(target)
        except Exception:
            pass

    def _score(idx: int) -> tuple[bool, int]:
        name = torch.cuda.get_device_name(idx).lower()
        is_integrated = any(
            tok in name for tok in ("radeon(tm) graphics", "uhd graphics", "iris", "vega")
        )
        mem = getattr(torch.cuda.get_device_properties(idx), "total_memory", 0)
        return (not is_integrated, mem)

    return max(range(count), key=_score)


def _detect_unaccelerated_windows_gpu() -> str | None:
    """Su Windows, segnala se esiste una GPU dedicata DXGI non usata dal PyTorch corrente."""
    if sys.platform != "win32":
        return None
    try:
        from ghepensai.windows_gpu import inventory

        for gpu in inventory():
            if gpu.memory >= 2 * (1024 ** 3):
                return f"{gpu.name} ({gpu.memory / (1024 ** 3):.1f} GiB)"
    except Exception:
        pass
    return None


class HardwareBackendManager:
    """Singleton/Utility per auto-detection hardware e selezione device per task."""

    _cached_profile: Optional[HardwareProfile] = None

    @classmethod
    def detect_profile(cls, force_refresh: bool = False) -> HardwareProfile:
        """Rileva il profilo hardware del sistema (con caching)."""
        if cls._cached_profile is not None and not force_refresh:
            return cls._cached_profile

        physical_cores, logical_cores = get_cpu_core_counts()

        # 1. Override esplicito da variabile d'ambiente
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
                tier=compute_auto_tier(AcceleratorType.CPU, 0.0),
            )
            return cls._cached_profile

        # 2. CUDA / AMD ROCm (HIP espone l'interfaccia torch.cuda)
        if torch.cuda.is_available():
            try:
                dev_idx = _select_best_cuda_device()
                if dev_idx:
                    try:
                        torch.cuda.set_device(dev_idx)
                    except Exception:
                        logger.debug("Impossibile impostare la GPU predefinita", exc_info=True)
                target_dev = torch.device(f"cuda:{dev_idx}" if dev_idx else "cuda")
                dev_name = torch.cuda.get_device_name(dev_idx)
                props = torch.cuda.get_device_properties(dev_idx)
                vram_gb = round(getattr(props, "total_memory", 0) / (1024 ** 3), 1)
                is_rocm = getattr(torch.version, "hip", None) is not None

                if is_rocm and sys.platform == "linux":
                    from ghepensai.linux_gpu import rocm_name
                    dev_name = rocm_name(props, dev_name)

                supports_complex = True
                try:
                    _x = torch.zeros(16, dtype=torch.complex64, device=target_dev)
                    _ = torch.fft.fft(_x)
                    del _x
                except Exception:
                    supports_complex = False

                accel_type = AcceleratorType.ROCM if is_rocm else AcceleratorType.CUDA
                cls._cached_profile = HardwareProfile(
                    accelerator=accel_type,
                    torch_device=target_dev,
                    device_name=dev_name,
                    vram_gb=vram_gb,
                    physical_cores=physical_cores,
                    logical_cores=logical_cores,
                    supports_complex_fft=supports_complex,
                    supports_fp16=True,
                    supports_bf16=getattr(torch.cuda, "is_bf16_supported", lambda: False)(),
                    tier=compute_auto_tier(accel_type, vram_gb),
                )
                logger.info(
                    "✓ Acceleratore GPU rilevato: %s [Tier: %s]",
                    cls._cached_profile.short_badge,
                    cls._cached_profile.tier.value if cls._cached_profile.tier else "?",
                )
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
                    supports_complex_fft=False,
                    supports_fp16=True,
                    supports_bf16=False,
                    tier=compute_auto_tier(AcceleratorType.MPS, 0.0),
                )
                logger.info("✓ Acceleratore Apple MPS rilevato")
                return cls._cached_profile
            except Exception:
                pass

        # 4. Windows DirectML
        try:
            import torch_directml  # type: ignore[import]
            from ghepensai.windows_gpu import directml_device
            dml_dev, name, memory = directml_device(torch_directml)
            _t = torch.zeros(2, 2).to(dml_dev)
            del _t
            cls._cached_profile = HardwareProfile(
                accelerator=AcceleratorType.DIRECTML,
                torch_device=dml_dev,
                device_name=name,
                vram_gb=memory,
                physical_cores=physical_cores,
                logical_cores=logical_cores,
                supports_complex_fft=False,
                supports_fp16=True,
                supports_bf16=False,
                tier=compute_auto_tier(AcceleratorType.DIRECTML, 0.0),
            )
            logger.info("✓ Acceleratore DirectML rilevato: %s", cls._cached_profile.short_badge)
            return cls._cached_profile
        except Exception:
            pass

        # 5. Fallback CPU
        unaccel_gpu = _detect_unaccelerated_windows_gpu()
        if unaccel_gpu:
            logger.warning(
                "GPU dedicata rilevata (%s), ma PyTorch (%s) non ha backend GPU attivo. "
                "Esegui INSTALLA.bat e avvia con AVVIA.bat per usare la GPU.",
                unaccel_gpu,
                getattr(torch, "__version__", "?"),
            )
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
            tier=compute_auto_tier(AcceleratorType.CPU, 0.0),
        )
        return cls._cached_profile

    @classmethod
    def qwen_requires_small_model(cls) -> bool:
        """Lascia spazio al ForcedAligner e alle attivazioni su GPU NVIDIA piccole."""
        hw = cls.detect_profile()
        return hw.accelerator == AcceleratorType.CUDA and hw.vram_gb < 6.0

    @classmethod
    def resolve_tier(cls, requested: Optional[str | PerformanceTier] = None) -> PerformanceTier:
        """Risolve il PerformanceTier effettivo ('studio' | 'portable') da richiesta o profilo."""
        if isinstance(requested, PerformanceTier):
            return requested
        if requested and str(requested).strip().lower() in ("studio", "portable"):
            return PerformanceTier(str(requested).strip().lower())
        profile = cls.detect_profile()
        return profile.tier or PerformanceTier.PORTABLE

    @classmethod
    def get_device_for_task(
        cls,
        task: str = "general",
        requires_complex_fft: bool = False,
        preferred: Optional[str | torch.device] = None,
    ) -> str:
        """
        Restituisce il device ottimale ('cuda', 'mps', 'cpu') per uno specifico task.
        - 'whisper' (CTranslate2): MLX su Apple Silicon, interfaccia cuda su ROCm/CUDA, altrimenti CPU.
        - 'qwen_asr', 'beat_this': 'cuda' su ROCm/CUDA, 'mps' su Apple Silicon, 'cpu' su DirectML/CPU.
        - 'btc': 'cuda' su ROCm/CUDA, 'cpu' su MPS/DirectML/CPU (chunk piccoli più veloci su CPU che MPS).
        - requires_complex_fft=True: fallback 'cpu' se il backend non supporta FFT complessa.
        """
        if preferred is not None and str(preferred).lower() not in ("auto", ""):
            pref_str = str(preferred).lower()
            if pref_str == "cpu":
                return "cpu"
            return str(preferred)

        profile = cls.detect_profile()

        if task == "whisper":
            if profile.accelerator == AcceleratorType.MPS:
                try:
                    import mlx.core as mx
                    from importlib.util import find_spec

                    if mx.metal.is_available() and find_spec("mlx_whisper"):
                        return "mlx"
                except (ImportError, OSError, RuntimeError, AttributeError):
                    logger.info("MLX non disponibile per Whisper, uso la CPU.")
                return "cpu"
            if profile.accelerator not in (AcceleratorType.CUDA, AcceleratorType.ROCM):
                return "cpu"
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0:
                    if profile.accelerator == AcceleratorType.ROCM:
                        # Anche la build HIP di CTranslate2 espone il device come cuda.
                        types = ctranslate2.get_supported_compute_types("cuda")
                        return "cuda" if "float16" in types else "cpu"
                    if _can_load_cublas12():
                        return "cuda"
                    if sys.platform.startswith("linux") and any(
                        (Path(root) / "nvidia/cu13/lib/libcublas.so.13").is_file()
                        for root in sys.path if root
                    ):
                        logger.warning(
                            "Whisper su CPU (int8). CTranslate2 richiede libcublas.so.12 "
                            "anche con CUDA 13. Esegui %s -m pip install nvidia-cublas-cu12 "
                            "e riavvia Studio.", sys.executable,
                        )
                        return "cpu"
                    logger.warning(
                        "GPU CUDA rilevata da CTranslate2 ma libcublas.so.12 non è caricabile "
                        "-> fallback automatico Whisper su CPU (int8)."
                    )
            except Exception:
                pass
            return "cpu"

        if task == "btc":
            if profile.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA):
                return "cuda"
            return "cpu"

        if task in ("qwen_asr", "beat_this"):
            if profile.accelerator in (AcceleratorType.ROCM, AcceleratorType.CUDA):
                return "cuda"
            if profile.accelerator == AcceleratorType.MPS:
                return "mps"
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
        if dev in ("cuda", "mlx"):
            return "float16"
        return "int8"

    @classmethod
    def clear_memory(cls) -> None:
        """Libera la memoria RAM e VRAM allocata dai modelli (incluso malloc_trim su Linux)."""
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        import sys as _sys
        if _sys.platform.startswith("linux"):
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
