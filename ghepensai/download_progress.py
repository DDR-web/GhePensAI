"""Progressione dei download avviati da un job web."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

Progress = Callable[[dict | None], None]
progress_sink: ContextVar[Progress | None] = ContextVar("download_progress", default=None)


@contextmanager
def track_download(name: str):
    sink = progress_sink.get()

    def update(received: int = 0, total: int | None = None, unit: str = "B"):
        if sink:
            sink({"name": name, "received": received, "total": total or None, "unit": unit})

    update()
    try:
        yield update
    finally:
        if sink:
            sink(None)


def download_file(url: str, target: Path, checksum: str | None = None):
    """Pubblica il file in cache solo dopo il trasferimento completo."""
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with track_download(target.name) as update, urlopen(url, timeout=60) as response:
        length = response.headers.get("Content-Length")
        total = int(length) if length and length.isdecimal() else None
        update(0, total)
        digest = sha256() if checksum else None
        received = 0
        with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                while chunk := response.read(256 * 1024):
                    stream.write(chunk)
                    if digest:
                        digest.update(chunk)
                    received += len(chunk)
                    update(received, total)
                if total is not None and received != total:
                    raise OSError("Download incompleto")
                if digest and not digest.hexdigest().startswith(checksum):
                    raise ValueError(f"Checksum non valido per {target.name}")
                stream.close()
                temporary.replace(target)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)


def separator_class():
    from audio_separator.separator import Separator

    if progress_sink.get() is None:
        return Separator

    class ProgressSeparator(Separator):
        def download_file_if_not_exists(self, url, output_path):
            # audio-separator intercetta RuntimeError per provare il mirror successivo.
            try:
                download_file(url, Path(output_path))
            except OSError as exc:
                raise RuntimeError(f"Download di {Path(output_path).name} fallito: {exc}") from exc

    return ProgressSeparator


BTC_FILES = (
    "config.json",
    "btc_model_large_voca.pt",
    "btc_src/__init__.py",
    "btc_src/btc_model.py",
    "btc_src/features.py",
    "btc_src/transformer_modules.py",
)


def btc_complete(folder: Path) -> bool:
    # Il marcatore del pacchetto upstream è un file vuoto valido.
    return all(
        (folder / name).is_file()
        and (name == "btc_src/__init__.py" or (folder / name).stat().st_size > 0)
        for name in BTC_FILES
    )


QWEN_FILES = (
    "*.safetensors", "*.json", "merges.txt", "*.model", "*.jinja", "vocab.txt",
)


def snapshot_download(repo_id: str, **kwargs):
    from huggingface_hub import snapshot_download as download

    if progress_sink.get() is None or kwargs.get("local_files_only"):
        return download(repo_id, **kwargs)

    from tqdm.auto import tqdm

    with track_download(repo_id) as update:

        class DownloadBar(tqdm):
            def __init__(self, *args, **options):
                options["disable"] = False
                super().__init__(*args, **options)

            def display(self, *args, **kwargs):
                # Con HF recente, ignora la barra parallela di ricostruzione.
                if self.desc.startswith(("Reconstruct", "Reconstruction")):
                    return
                update(self.n, self.total, "B" if self.unit == "B" else "files")

        return download(repo_id, tqdm_class=DownloadBar, **kwargs)


def prepare_torch_checkpoint(url: str, filename: str, checksum: str | None = None):
    import torch

    target = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if progress_sink.get() is not None:
        download_file(url, target, checksum)
    return target


MLX_TURBO = "mlx-community/whisper-large-v3-turbo"


def whisper_snapshot(model: str, cache_dir: str, *, mlx: bool = False) -> str:
    from faster_whisper.utils import _MODELS

    repo = _MODELS.get(model, model)
    patterns = [
        "config.json",
        "preprocessor_config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.*",
    ]
    required = ("config.json", "model.bin", "tokenizer.json")
    if mlx:
        repo = MLX_TURBO
        patterns = ["config.json", "weights.safetensors"]
        required = tuple(patterns)
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(repo, cache_dir=cache_dir, local_files_only=True))
        if all(
            (cached / name).is_file() and (cached / name).stat().st_size for name in required
        ):
            return str(cached)
    except LocalEntryNotFoundError:
        pass
    return snapshot_download(repo, cache_dir=cache_dir, allow_patterns=patterns)
