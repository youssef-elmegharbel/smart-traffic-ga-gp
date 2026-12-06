"""Run several methods at once, each in its own process, and pass their frames on."""
import multiprocessing
import threading
from multiprocessing.connection import wait

from traffic.showcase import runs
from traffic.showcase.frames import record_episode
from traffic.sim import ensure_network

BATCH = 20           # frames per message
PING_S = 1.0         # silence after which a ping is sent, so a closed browser tab is noticed


def run_method(pipe, sc, key: str, test_set: str | None, spec: dict, settings) -> None:
    """Worker process: simulate one method and send its frames, then its metrics."""
    batch: list = []

    def flush() -> None:
        if batch:
            pipe.send({"type": "frames", "method": key, "frames": list(batch)})
            batch.clear()

    def emit(frame) -> None:
        batch.append(frame)
        if len(batch) >= BATCH:
            flush()

    try:
        metrics = record_episode(sc, spec, settings, emit).metrics
        flush()
        saved = runs.saved_metrics(test_set, sc, key, settings)
        pipe.send({"type": "done", "method": key, "metrics": metrics, "matches": runs.matches(metrics, saved)})
    except Exception as error:          # shown on the page; the other methods carry on
        pipe.send({"type": "error", "method": key, "message": f"{type(error).__name__}: {error}"})
    finally:
        pipe.close()


class LiveRun:
    """Starts one process per method. Iterate ``events()``; ``stop()`` may come from any thread."""

    def __init__(self, sc, test_set: str | None, choices: dict, settings, worker=run_method):
        ensure_network(settings)                 # build once here, not racing in the workers
        context = multiprocessing.get_context("spawn")
        self._stopped = threading.Event()
        self._open: dict = {}                    # receiving end -> method key
        self._processes = []
        for key, choice in choices.items():
            receive, send = context.Pipe(duplex=False)
            process = context.Process(target=worker, args=(send, sc, key, test_set, choice["spec"], settings),
                                      daemon=True)
            process.start()
            send.close()
            self._open[receive] = key
            self._processes.append(process)

    def events(self):
        """Messages of type frames, done, error and ping until every method has finished."""
        finished: set = set()
        try:
            while self._open and not self._stopped.is_set():
                ready = wait(list(self._open), timeout=PING_S)
                if not ready:
                    yield {"type": "ping"}
                for pipe in ready:
                    key = self._open[pipe]
                    try:
                        message = pipe.recv()
                    except (EOFError, OSError):
                        del self._open[pipe]
                        pipe.close()
                        if key not in finished and not self._stopped.is_set():
                            yield {"type": "error", "method": key, "message": "the simulation stopped unexpectedly"}
                        continue
                    if message["type"] in ("done", "error"):
                        finished.add(key)
                    yield message
        finally:
            self.stop()

    def stop(self) -> None:
        self._stopped.set()
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            process.join(timeout=5)
