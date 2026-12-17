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
        monkeypatch.setattr(manager, "is_model_downloaded", lambda _: False)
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
