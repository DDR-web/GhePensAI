from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest

from ghepensai.download_progress import download_file
from ghepensai.model_manager import ModelManager
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.store import MixerStore, ProjectStore


@pytest.mark.parametrize("manual", [True, False])
def test_web_job_reports_download_bytes(tmp_path, monkeypatch, manual):
    chunk = b"a" * (256 * 1024)
    partial = Event()
    release = Event()

    class ServerHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(chunk) * 2))
            self.end_headers()
            self.wfile.write(chunk)
            self.wfile.flush()
            if release.wait(10):
                self.wfile.write(chunk)

    with ThreadingHTTPServer(("127.0.0.1", 0), ServerHandler) as server:
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        manager = ModelManager(tmp_path / "models")
        jobs = PipelineJobManager(
            ProjectStore(tmp_path / "projects"), manager, MixerStore(tmp_path / "mixer")
        )
        target = tmp_path / "weights.bin"
        url = f"http://127.0.0.1:{server.server_port}/weights"

        def acquire(_):
            download_file(url, target, sha256(chunk * 2).hexdigest())
            return target

        monkeypatch.setattr(manager, "download_model", acquire)
        monkeypatch.setattr(manager, "_single_file", lambda _: target)
        monkeypatch.setattr("ghepensai.server.scores.run_bass", lambda *args: None)

        # Osserva il callback del job a trasferimento realmente in corso.
        from ghepensai import download_progress

        original_sink = download_progress.progress_sink

        class ObservedSink:
            def get(self):
                callback = original_sink.get()
                if callback is None:
                    return None

                def publish(status):
                    callback(status)
                    if status and status["received"] == len(chunk):
                        partial.set()

                return publish

        monkeypatch.setattr(download_progress, "progress_sink", ObservedSink())
        stage = tmp_path / ".score"
        stage.mkdir()
        job_id = (
            jobs.submit_model_download("htdemucs_6s")
            if manual
            else jobs.submit_score("score", stage / "mix.wav", "Test", "mix", "portable", stage)
        )
        try:
            assert partial.wait(8)
            status = jobs.get_job(job_id)
            assert status["download"] == {
                "name": target.name,
                "received": len(chunk),
                "total": len(chunk) * 2,
                "unit": "B",
            }
            assert not target.exists()
        finally:
            release.set()
            try:
                jobs._futures[job_id].result(timeout=10)
            finally:
                jobs.shutdown()
                server.shutdown()
                server_thread.join()
        assert jobs.get_job(job_id)["status"] == "completed"
        assert jobs.get_job(job_id)["download"] is None
        assert target.read_bytes() == chunk * 2


def test_windows_hf_symlink_winerror_1314_fallback(tmp_path, monkeypatch):
    import huggingface_hub.file_download as fd

    from ghepensai.download_progress import ensure_hf_windows_symlink_safety

    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(fd, "_ghepensai_symlink_patched", False, raising=False)
    monkeypatch.setattr(fd, "are_symlinks_supported", fd.are_symlinks_supported)

    def raise_1314(src, dst, new_blob=False):
        err = OSError("privilege not held")
        err.winerror = 1314
        raise err

    monkeypatch.setattr(fd, "_create_symlink", raise_1314)
    ensure_hf_windows_symlink_safety()

    blobs = tmp_path / "repo" / "blobs"
    snaps = tmp_path / "repo" / "snapshots" / "rev"
    blobs.mkdir(parents=True)
    snaps.mkdir(parents=True)
    src = blobs / "abc123"
    dst = snaps / "config.json"
    src.write_text('{"ok": true}', encoding="utf-8")

    fd._create_symlink(str(src), str(dst), new_blob=False)
    assert dst.read_text(encoding="utf-8") == '{"ok": true}'


def test_progress_separator_accepts_verify_checksum_and_validates(tmp_path):
    from ghepensai.download_progress import progress_sink, separator_class

    payload = b"roformer-weights-test"
    good_sha = sha256(payload).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    events = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        token = progress_sink.set(events.append)
        try:
            Sep = separator_class()
            sep = Sep(model_file_dir=str(tmp_path), info_only=True)
            if not hasattr(sep, "get_model_checksums"):
                sep.get_model_checksums = lambda: sep._model_checksums
            sep._model_checksums = {"test_model.ckpt": good_sha}
            target = tmp_path / "test_model.ckpt"
            url = f"http://127.0.0.1:{server.server_port}/test_model.ckpt"
            if hasattr(sep, "verify_model_file_checksum"):
                target.write_bytes(b"corrupted")
            if hasattr(sep, "download_file_from_first_available"):
                sep.download_file_from_first_available([url], str(target))
            else:
                sep.download_file_if_not_exists(url, str(target), verify_checksum=True)
            assert target.read_bytes() == payload
            assert any(e and e["name"] == "test_model.ckpt" for e in events)

            # Checksum errato -> RuntimeError (consente fallback mirror in audio-separator)
            sep._model_checksums = {"bad_model.ckpt": "0" * 64}
            bad_target = tmp_path / "bad_model.ckpt"
            bad_url = f"http://127.0.0.1:{server.server_port}/bad_model.ckpt"
            with pytest.raises(RuntimeError):
                sep.download_file_if_not_exists(bad_url, str(bad_target), verify_checksum=True)
            assert not bad_target.exists()
        finally:
            progress_sink.reset(token)
            server.shutdown()
            t.join()
