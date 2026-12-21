"""Test unitari per STUDIO RoFormer su CUDA 4 GB (6-stem, 2-stem, De-Reverb) e basso 24 tasti / Drop D."""

from __future__ import annotations

import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from ghepensai import config
from ghepensai.hardware import (
    AcceleratorType,
    HardwareBackendManager,
    HardwareProfile,
    PerformanceTier,
    compute_auto_tier,
)
from ghepensai.notation.bass import Note
from ghepensai.notation.sheet import Event, ImportScore, Part, convert
from ghepensai.notation.tablature import (
    DEFAULT_FRETS,
    TUNINGS,
    detect_tuning,
    fingering,
    text_tab,
)
from ghepensai.separator.audio_io import AudioInfo
from ghepensai.separator.roformer_adapter import (
    EXPERIMENTAL_ROFORMER_CUDA_ENV,
    STUDIO_FORCE_CPU_ENV,
    SmartAudioSeparator,
)


def _hw(
    accel: AcceleratorType,
    vram_gb: float,
    *,
    supports_fp16: bool = True,
) -> HardwareProfile:
    dev = "cpu" if accel == AcceleratorType.CPU else ("mps" if accel == AcceleratorType.MPS else "cuda")
    return HardwareProfile(
        accelerator=accel,
        torch_device=torch.device(dev),
        device_name=f"Fake {accel.value}",
        vram_gb=vram_gb,
        physical_cores=8,
        logical_cores=16,
        supports_complex_fft=True,
        supports_fp16=supports_fp16,
        supports_bf16=False,
    )


def _make_audio_info(tmp: Path) -> AudioInfo:
    wav = tmp / "clip.wav"
    sr = 44100
    data = np.zeros((sr, 2), dtype=np.float32)
    sf.write(str(wav), data, sr, subtype="PCM_16")
    return AudioInfo(
        original_path=wav,
        wav_path=wav,
        sample_rate=sr,
        duration_seconds=1.0,
        channels=2,
    )


class TestStudioRoformerCudaLowVram(unittest.TestCase):
    def test_auto_tier_threshold_unchanged(self) -> None:
        self.assertEqual(
            compute_auto_tier(AcceleratorType.CUDA, 3.7, override="auto"),
            PerformanceTier.PORTABLE,
        )
        self.assertEqual(
            compute_auto_tier(AcceleratorType.CUDA, 7.5, override="auto"),
            PerformanceTier.STUDIO,
        )

    def test_studio_device_matrix_across_backends_and_overrides(self) -> None:
        clean_env = {
            STUDIO_FORCE_CPU_ENV: "",
            EXPERIMENTAL_ROFORMER_CUDA_ENV: "",
        }
        with patch.dict(os.environ, clean_env, clear=False):
            # NVIDIA CUDA 3.7 GiB (>= 3.5 GiB) -> CUDA + autocast attivo di default
            sep_3050 = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device=torch.device("cuda"),
                onnx_execution_provider=["CUDAExecutionProvider"],
                use_autocast=False,
            )
            self.assertTrue(SmartAudioSeparator._studio_device(sep_3050, _hw(AcceleratorType.CUDA, 3.7)))
            self.assertEqual(sep_3050.torch_device, torch.device("cuda"))
            self.assertTrue(sep_3050.use_autocast)

            # NVIDIA CUDA 2.0 GiB (< 3.5 GiB) -> CPU
            sep_2g = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device=torch.device("cuda"),
                onnx_execution_provider=["CUDAExecutionProvider"],
                use_autocast=True,
            )
            self.assertFalse(SmartAudioSeparator._studio_device(sep_2g, _hw(AcceleratorType.CUDA, 2.0)))
            self.assertEqual(sep_2g.torch_device, torch.device("cpu"))
            self.assertFalse(sep_2g.use_autocast)

            # ROCm < 7.5 GiB -> resta CPU
            sep_rocm = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device=torch.device("cuda"),
                onnx_execution_provider=["ROCMExecutionProvider"],
                use_autocast=True,
            )
            self.assertFalse(SmartAudioSeparator._studio_device(sep_rocm, _hw(AcceleratorType.ROCM, 4.0)))
            self.assertEqual(sep_rocm.torch_device, torch.device("cpu"))
            self.assertFalse(sep_rocm.use_autocast)

            # DirectML -> resta CPU
            sep_dml = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device="privateuseone:0",
                onnx_execution_provider=["DmlExecutionProvider"],
                use_autocast=True,
            )
            self.assertFalse(SmartAudioSeparator._studio_device(sep_dml, _hw(AcceleratorType.DIRECTML, 4.0)))
            self.assertEqual(sep_dml.torch_device, torch.device("cpu"))
            self.assertFalse(sep_dml.use_autocast)

            # CPU -> resta CPU
            sep_cpu = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device=torch.device("cpu"),
                onnx_execution_provider=["CPUExecutionProvider"],
                use_autocast=False,
            )
            self.assertFalse(
                SmartAudioSeparator._studio_device(
                    sep_cpu, _hw(AcceleratorType.CPU, 0.0, supports_fp16=False)
                )
            )
            self.assertEqual(sep_cpu.torch_device, torch.device("cpu"))

            # Apple MPS -> invariato
            sep_mps = SimpleNamespace(
                torch_device_cpu=torch.device("cpu"),
                torch_device=torch.device("mps"),
                onnx_execution_provider=["CoreMLExecutionProvider"],
                use_autocast=False,
            )
            self.assertFalse(SmartAudioSeparator._studio_device(sep_mps, _hw(AcceleratorType.MPS, 0.0)))
            self.assertEqual(sep_mps.torch_device, torch.device("mps"))

        # Override espliciti per forzare CPU su CUDA < 7.5 GiB
        for env_override in (
            {STUDIO_FORCE_CPU_ENV: "1", EXPERIMENTAL_ROFORMER_CUDA_ENV: ""},
            {STUDIO_FORCE_CPU_ENV: "0", EXPERIMENTAL_ROFORMER_CUDA_ENV: "0"},
        ):
            with patch.dict(os.environ, env_override, clear=False):
                sep_forced = SimpleNamespace(
                    torch_device_cpu=torch.device("cpu"),
                    torch_device=torch.device("cuda"),
                    onnx_execution_provider=["CUDAExecutionProvider"],
                    use_autocast=True,
                )
                self.assertFalse(
                    SmartAudioSeparator._studio_device(sep_forced, _hw(AcceleratorType.CUDA, 3.7))
                )
                self.assertEqual(sep_forced.torch_device, torch.device("cpu"))
                self.assertFalse(sep_forced.use_autocast)

    def test_all_three_studio_roformer_paths_run_on_cuda_4gb(self) -> None:
        hw = _hw(AcceleratorType.CUDA, 3.7)
        calls: list[dict] = []

        class FakeSeparator:
            def __init__(self, **kwargs):
                self.output_dir = Path(kwargs["output_dir"])
                self.use_autocast = kwargs["use_autocast"]
                self.mdxc_params = kwargs["mdxc_params"]
                self.torch_device_cpu = torch.device("cpu")
                self.torch_device = torch.device("cuda")
                self.onnx_execution_provider = ["CUDAExecutionProvider"]
                self.model_filename = None

            def load_model(self, model_filename: str) -> None:
                self.model_filename = model_filename

            def separate(self, wav_path: str) -> list[str]:
                calls.append(
                    {
                        "model": self.model_filename,
                        "device": str(self.torch_device),
                        "use_autocast": self.use_autocast,
                        "mdxc_params": dict(self.mdxc_params),
                    }
                )
                if self.model_filename == config.ROFORMER_STUDIO_6STEM:
                    outs = []
                    for n in ("vocals", "drums", "bass", "guitar", "piano", "other"):
                        p = self.output_dir / f"clip_({n}).wav"
                        p.write_bytes(b"RIFF")
                        outs.append(str(p))
                    return outs
                if self.model_filename == config.ROFORMER_STUDIO_2STEM:
                    v = self.output_dir / "clip_(Vocals).wav"
                    i = self.output_dir / "clip_(Instrumental).wav"
                    v.write_bytes(b"RIFF")
                    i.write_bytes(b"RIFF")
                    return [str(v), str(i)]
                dry = self.output_dir / "clip_(NoReverb).wav"
                dry.write_bytes(b"RIFF" + b"\x00" * 2048)
                return [str(dry)]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audio = _make_audio_info(root)
            adapter = SmartAudioSeparator(cache_dir=root / "cache", models_dir=root / "models")

            with (
                patch.dict(os.environ, {STUDIO_FORCE_CPU_ENV: "", EXPERIMENTAL_ROFORMER_CUDA_ENV: ""}, clear=False),
                patch.object(HardwareBackendManager, "detect_profile", return_value=hw),
                patch.object(HardwareBackendManager, "clear_memory"),
                patch("ghepensai.download_progress.separator_class", return_value=FakeSeparator),
            ):
                adapter._run_audio_separator_6stem(audio, config.ROFORMER_STUDIO_6STEM, root / "s6")
                adapter._run_audio_separator_2stem(audio, config.ROFORMER_STUDIO_2STEM, root / "s2")
                adapter.dereverb_stem(audio.wav_path, output_dir=root / "drv", tier=PerformanceTier.STUDIO)

            self.assertEqual(len(calls), 3)
            for call in calls:
                self.assertEqual(call["device"], "cuda")
                self.assertTrue(call["use_autocast"])
                self.assertEqual(call["mdxc_params"]["batch_size"], 1)
                self.assertEqual(call["mdxc_params"]["overlap"], 4)
                self.assertFalse(call["mdxc_params"]["override_model_segment_size"])

    def test_cuda_oom_cleans_partials_and_falls_back_once_on_6stem_and_2stem(self) -> None:
        hw = _hw(AcceleratorType.CUDA, 3.7)
        attempts: list[tuple[str, str, bool]] = []

        class OomOnceSeparator:
            def __init__(self, **kwargs):
                self.output_dir = Path(kwargs["output_dir"])
                self.use_autocast = kwargs["use_autocast"]
                self.torch_device_cpu = torch.device("cpu")
                self.torch_device = torch.device("cuda")
                self.onnx_execution_provider = ["CUDAExecutionProvider"]
                self.model_filename = ""

            def load_model(self, model_filename: str) -> None:
                self.model_filename = model_filename

            def separate(self, wav_path: str) -> list[str]:
                attempts.append((self.model_filename, str(self.torch_device), bool(self.use_autocast)))
                if str(self.torch_device) == "cuda":
                    (self.output_dir / "partial_corrupt.wav").write_bytes(b"PARTIAL")
                    raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
                assert not (self.output_dir / "partial_corrupt.wav").exists()
                if self.model_filename == config.ROFORMER_STUDIO_6STEM:
                    outs = []
                    for n in ("vocals", "drums", "bass", "guitar", "piano", "other"):
                        p = self.output_dir / f"clip_({n}).wav"
                        p.write_bytes(b"RIFF")
                        outs.append(str(p))
                    return outs
                v = self.output_dir / "clip_(Vocals).wav"
                i = self.output_dir / "clip_(Instrumental).wav"
                v.write_bytes(b"RIFF")
                i.write_bytes(b"RIFF")
                return [str(v), str(i)]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audio = _make_audio_info(root)
            adapter = SmartAudioSeparator(cache_dir=root / "cache", models_dir=root / "models")

            with (
                patch.dict(os.environ, {STUDIO_FORCE_CPU_ENV: "", EXPERIMENTAL_ROFORMER_CUDA_ENV: ""}, clear=False),
                patch.object(HardwareBackendManager, "detect_profile", return_value=hw),
                patch.object(HardwareBackendManager, "clear_memory") as mock_clear,
                patch("ghepensai.download_progress.separator_class", return_value=OomOnceSeparator),
                self.assertLogs("ghepensai.separator.roformer_adapter", level=logging.WARNING) as logs,
            ):
                adapter._run_audio_separator_6stem(audio, config.ROFORMER_STUDIO_6STEM, root / "s6_oom")
                adapter._run_audio_separator_2stem(audio, config.ROFORMER_STUDIO_2STEM, root / "s2_oom")

            self.assertEqual(
                attempts,
                [
                    (config.ROFORMER_STUDIO_6STEM, "cuda", True),
                    (config.ROFORMER_STUDIO_6STEM, "cpu", False),
                    (config.ROFORMER_STUDIO_2STEM, "cuda", True),
                    (config.ROFORMER_STUDIO_2STEM, "cpu", False),
                ],
            )
            self.assertGreaterEqual(mock_clear.call_count, 4)
            self.assertFalse((root / "s6_oom" / "partial_corrupt.wav").exists())
            self.assertFalse((root / "s2_oom" / "partial_corrupt.wav").exists())
            self.assertTrue((root / "s6_oom" / "vocals.wav").exists())
            self.assertTrue((root / "s2_oom" / "vocals.wav").exists())
            self.assertTrue(any("CUDA OOM" in m for m in logs.output))

    def test_low_free_memory_and_mdxc_load_oom(self):
        devices = []

        class Separator:
            def __init__(self, **kwargs):
                self.torch_device = "cuda"
                self.torch_device_cpu = "cpu"

            def load_model(self, model_filename):
                devices.append(self.torch_device)
                if self.torch_device == "cuda":
                    try:
                        raise RuntimeError("CUDA out of memory")
                    except RuntimeError:
                        raise SystemExit(1) from None

            def separate(self, path):
                return ["ok.wav"]

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(HardwareBackendManager, "detect_profile", return_value=_hw(AcceleratorType.CUDA, 3.7)),
            patch.object(HardwareBackendManager, "clear_memory"),
            patch("ghepensai.download_progress.separator_class", return_value=Separator),
            patch("ghepensai.separator.roformer_adapter._cuda_vram_snapshot") as snapshot,
        ):
            root = Path(td)
            adapter = SmartAudioSeparator(cache_dir=root / "cache", models_dir=root / "models")
            for free, expected in [(2.0, ["cpu"]), (3.4, ["cuda", "cpu"])]:
                devices.clear()
                snapshot.return_value = (free, 3.7)
                adapter._run_studio_separator(
                    input_wav=root / "in.wav", model_filename=config.ROFORMER_STUDIO_2STEM,
                    output_dir=root / "out", sample_rate=44100, task_label="test",
                )
                self.assertEqual(devices, expected)

    def test_non_oom_error_is_not_masked(self) -> None:
        hw = _hw(AcceleratorType.CUDA, 3.7)
        attempts: list[str] = []

        class BrokenSeparator:
            def __init__(self, **kwargs):
                self.output_dir = Path(kwargs["output_dir"])
                self.use_autocast = kwargs["use_autocast"]
                self.torch_device_cpu = torch.device("cpu")
                self.torch_device = torch.device("cuda")
                self.onnx_execution_provider = ["CUDAExecutionProvider"]

            def load_model(self, model_filename: str) -> None:
                pass

            def separate(self, wav_path: str) -> list[str]:
                attempts.append(str(self.torch_device))
                (self.output_dir / "partial.wav").write_bytes(b"BAD")
                raise RuntimeError("Corrupt checkpoint header")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audio = _make_audio_info(root)
            stem_dir = root / "s6_err"
            adapter = SmartAudioSeparator(cache_dir=root / "cache", models_dir=root / "models")

            with (
                patch.dict(os.environ, {STUDIO_FORCE_CPU_ENV: "", EXPERIMENTAL_ROFORMER_CUDA_ENV: ""}, clear=False),
                patch.object(HardwareBackendManager, "detect_profile", return_value=hw),
                patch.object(HardwareBackendManager, "clear_memory"),
                patch("ghepensai.download_progress.separator_class", return_value=BrokenSeparator),
            ):
                with self.assertRaisesRegex(RuntimeError, "Corrupt checkpoint header"):
                    adapter._run_audio_separator_6stem(audio, config.ROFORMER_STUDIO_6STEM, stem_dir)

            self.assertEqual(attempts, ["cuda"])
            self.assertFalse((stem_dir / "partial.wav").exists())


class TestBass24FretsAndDropD(unittest.TestCase):
    def test_default_24_frets_range_and_text_tab(self) -> None:
        self.assertEqual(DEFAULT_FRETS, 24)
        for key, tuning in TUNINGS.items():
            pitches = list(range(20, 72))
            notes = [{"pitch": p, "start": i * 0.25, "end": (i + 1) * 0.25} for i, p in enumerate(pitches)]
            positions = fingering(notes, tuning)
            for p, pos in zip(pitches, positions, strict=True):
                if tuning.pitches[-1] <= p <= tuning.pitches[0] + 24:
                    self.assertIsNotNone(pos, f"{key} pitch {p} deve essere suonabile su 24 tasti")
                    assert pos is not None
                    self.assertTrue(0 <= pos.fret <= 24)
                    self.assertEqual(tuning.pitches[pos.string - 1] + pos.fret, p)
                else:
                    self.assertIsNone(pos, f"{key} pitch {p} deve essere fuori estensione")

        tab = text_tab(
            {"title": "Test 24", "notes": [{"pitch": 26, "start": 0.0, "end": 0.5}, {"pitch": 67, "start": 0.5, "end": 1.0}]},
            TUNINGS["drop_d"],
        )
        self.assertIn("24 tasti", tab)
        tab_body = "\n".join(tab.splitlines()[2:])
        self.assertIn("24", tab_body)
        self.assertNotIn("?", tab_body)

    def test_detect_tuning_drop_d_eb_standard_and_glitch_guard(self) -> None:
        self.assertEqual(detect_tuning([]), "standard")
        self.assertEqual(
            detect_tuning([Note(28, 0.0, 0.5, 90, 0.9), Note(67, 0.5, 1.0, 90, 0.9)]),
            "standard",
        )
        # Drop D con Re basso (D1 = MIDI 26)
        self.assertEqual(
            detect_tuning([Note(26, 0.0, 0.5, 90, 0.8), Note(33, 0.5, 1.0, 90, 0.9)]),
            "drop_d",
        )
        # Mi bemolle con Eb1 (MIDI 27) e corde vuote in Eb
        self.assertEqual(
            detect_tuning([Note(27, 0.0, 0.5, 90, 0.9), Note(32, 0.5, 1.0, 90, 0.9), Note(37, 1.0, 1.5, 90, 0.9)]),
            "eb",
        )
        # Eb1 + G4 (24° tasto Drop D, fuori da Eb) -> Drop D
        self.assertEqual(
            detect_tuning([Note(27, 0.0, 0.5, 90, 0.9), Note(67, 0.5, 1.0, 90, 0.9)]),
            "drop_d",
        )
        # Singolo artefatto breve a bassa confidenza in un brano lungo Standard -> resta Standard
        long_std = [Note(28, i * 0.25, (i + 1) * 0.25, 90, 0.9) for i in range(25)]
        long_std.append(Note(26, 7.0, 7.05, 40, 0.2))
        self.assertEqual(detect_tuning(long_std), "standard")
        # Ma un singolo D1 affidabile e sostenuto attiva Drop D
        long_std.append(Note(26, 8.0, 8.5, 90, 0.6))
        self.assertEqual(detect_tuning(long_std), "drop_d")

    def test_sheet_convert_accepts_24th_fret_and_drop_d(self) -> None:
        sheet = ImportScore(
            title="Drop D 24",
            tuning="drop_d",
            octave=0,
            part=Part(
                name="Bass",
                meter=4,
                bpm=120,
                bars=[[Event(pitch=26, ticks=24), Event(pitch=67, ticks=24)]],
            ),
        )
        perf, rhythm = convert(sheet)
        self.assertEqual([n.pitch for n in perf.notes], [26, 67])
        self.assertIsNotNone(rhythm)

        too_high = ImportScore(
            title="Too High",
            tuning="drop_d",
            octave=0,
            part=Part(
                name="Bass",
                meter=4,
                bpm=120,
                bars=[[Event(pitch=68, ticks=48)]],
            ),
        )
        with self.assertRaisesRegex(ValueError, "fuori estensione"):
            convert(too_high)


if __name__ == "__main__":
    unittest.main()
