"""The local web server: the page, and a stream of frames for one live run at a time."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

from traffic.evaluate import load_artifacts
from traffic.showcase import runs
from traffic.showcase.live import LiveRun, run_method

HOST = "127.0.0.1"


def make_server(settings, page: str, port: int, worker=run_method, artifacts: dict | None = None):
    art = artifacts or load_artifacts(settings)
    lock = threading.Lock()
    current: list = [None]                # the running LiveRun

    def start_run(params: dict):
        test_set, sc, keys = runs.parse_request(params, settings, art["levels"])
        choices = runs.method_choices(test_set, sc, keys, settings, art)
        with lock:
            if current[0] is not None:
                current[0].stop()
            current[0] = LiveRun(sc, test_set, choices, settings, worker=worker)
            run = current[0]
        start = {"type": "start", "scenario": sc.name, "seed": sc.seed, "official": test_set is not None,
                 "warmup": settings.episode.warmup_s, "duration": sc.duration_s,
                 "methods": [{"key": k, "label": c["label"]} for k, c in choices.items()]}
        return run, start

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._send(code, "application/json", json.dumps({"error": message}).encode())

        def do_GET(self):
            # a page on another site must not reach this server through a name that points here
            if self.headers.get("Host", "").rsplit(":", 1)[0] not in (HOST, "localhost"):
                return self._error(403, "this server only answers on this computer")
            url = urlsplit(self.path)
            if url.path == "/":
                return self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
            if url.path != "/api/stream":
                return self._error(404, "not found")
            try:
                run, start = start_run(dict(parse_qsl(url.query, keep_blank_values=True)))
            except ValueError as error:
                return self._error(400, str(error))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self._event(start)
                for message in run.events():
                    self._event(message)
                self._event({"type": "end"})
            except OSError:               # the browser went away
                pass
            finally:
                run.stop()

        def _event(self, message: dict) -> None:
            self.wfile.write(b"data: " + json.dumps(message, separators=(",", ":")).encode() + b"\n\n")
            self.wfile.flush()

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def server_close(self):
            if current[0] is not None:
                current[0].stop()
            super().server_close()

    return Server((HOST, port), Handler)
