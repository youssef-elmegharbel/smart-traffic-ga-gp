import json
import multiprocessing
import threading
import time
import urllib.error
import urllib.request

import pytest

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.scenarios import PATTERNS, TURN_SHARES, Scenario
from traffic.showcase.live import LiveRun
from traffic.showcase.server import make_server

SC = Scenario("custom", 3, PATTERNS["balanced"], TURN_SHARES, [(0, 600.0)], "medium", 60)
CHOICES = {"baseline": {"label": "Fixed", "spec": {"kind": "fixed", "greens": [30, 15, 30, 15]}},
           "broken": {"label": "Broken", "spec": {"kind": "nope"}}}


def endless(pipe, sc, key, test_set, spec, settings):
    while True:
        pipe.send({"type": "frames", "method": key, "frames": [{"t": 0}]})
        time.sleep(0.05)


def dies(pipe, *args):
    import os
    os._exit(3)


def wait_for_no_children():
    deadline = time.time() + 10
    while multiprocessing.active_children() and time.time() < deadline:
        time.sleep(0.05)
    return not multiprocessing.active_children()


@pytest.mark.sumo
def test_a_run_streams_every_second_and_reports_a_failing_method():
    run = LiveRun(SC, None, CHOICES, load_settings())
    messages = [m for m in run.events() if m["type"] != "ping"]
    frames = [f for m in messages if m["type"] == "frames" and m["method"] == "baseline" for f in m["frames"]]
    assert [f["t"] for f in frames] == list(range(360))
    done = next(m for m in messages if m["type"] == "done")
    assert done["method"] == "baseline" and done["matches"] is None and "mean_delay" in done["metrics"]
    failed = next(m for m in messages if m["type"] == "error")
    assert failed["method"] == "broken" and "nope" in failed["message"]
    assert wait_for_no_children()


def test_a_worker_that_dies_is_reported():
    run = LiveRun(SC, None, {"baseline": CHOICES["baseline"]}, load_settings(), worker=dies)
    errors = [m for m in run.events() if m["type"] == "error"]
    assert [m["method"] for m in errors] == ["baseline"]


def test_stopping_a_run_leaves_no_process():
    run = LiveRun(SC, None, {"baseline": CHOICES["baseline"]}, load_settings(), worker=endless)
    events = run.events()
    assert next(m for m in events if m["type"] == "frames")
    run.stop()
    assert list(events) is not None          # the stream ends instead of hanging
    assert wait_for_no_children()


@pytest.fixture
def server():
    srv = make_server(load_settings(), "<html>page</html>", 0, worker=endless,
                      artifacts={"plans": dict.fromkeys(("light", "medium", "heavy"), [22, 8, 21, 8]), "gp": "queue", "levels": _levels(),
                                 "predictions": None})
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _levels():
    from traffic.levels import DemandLevels
    return DemandLevels({"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, v_ref=6000.0)


QUERY = "scenario=custom&volume=800&n=1&e=1&s=1&w=1&left=0.2&seed=1&methods=baseline"


def read_events(response, n):
    found = []
    while len(found) < n:
        line = response.readline().decode()
        if line.startswith("data: "):
            found.append(json.loads(line[6:]))
    return found


def test_the_page_is_served_on_this_machine_only(server):
    assert urllib.request.urlopen(server + "/").read() == b"<html>page</html>"
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(urllib.request.Request(server + "/", headers={"Host": "evil.example"}))
    assert refused.value.code == 403


def test_a_bad_request_gets_a_reason(server):
    with pytest.raises(urllib.error.HTTPError) as bad:
        urllib.request.urlopen(server + "/api/stream?" + QUERY.replace("800", "-1"))
    assert bad.value.code == 400 and "volume" in json.loads(bad.value.read())["error"]


def test_a_new_run_replaces_the_old_one_and_closing_the_tab_stops_it(server):
    first = urllib.request.urlopen(server + "/api/stream?" + QUERY, timeout=20)
    start = read_events(first, 2)[0]
    assert start["type"] == "start" and start["warmup"] == 300 and start["duration"] == 900
    assert [m["key"] for m in start["methods"]] == ["baseline"]
    second = urllib.request.urlopen(server + "/api/stream?" + QUERY, timeout=20)
    read_events(second, 2)
    assert len(multiprocessing.active_children()) <= 1
    first.close()
    second.close()
    assert wait_for_no_children()
