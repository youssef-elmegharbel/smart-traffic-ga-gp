# Web Showcase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Test-first, one commit per task.

**Goal:** a live local web page showing methods side by side on identical SUMO traffic, with a one-file recorded fallback.

**Architecture:** `run_episode` gains an optional observer. A recorder turns each simulated second into a compact frame. Live mode runs one spawned process per method and streams frames over server-sent events; the recorder script embeds the same frames, gzipped, into one HTML file. One page, one player.

**Tech Stack:** Python standard library server, libsumo, plain HTML/CSS/JavaScript on canvas.

**Spec:** `docs/superpowers/specs/2026-12-06-showcase-design.md`

## Global Constraints
- Import `traffic` before pandas; workers are top-level functions with controller specs (spawn).
- No new installs, no external files or CDN in the page, server bound to 127.0.0.1.
- No change to settings, controller decisions, metrics or saved results.
- Output under `results/showcase/` (not committed).
- Look as in the approved sample (`results/showcase_prototype/sample.html`).

## Review Focus
- Bad custom input (negative, NaN, all-zero shares, unknown scenario or method): HTTP 400 with a reason (Task 3).
- A closed browser tab or a second Run while one is running leaves no simulation process (Task 3).
- A worker that crashes reports an error for its method instead of hanging the page (Task 3).
- Missing recordings: the live page still loads, Recorded is disabled (Task 4).
- A GP score of -inf or NaN becomes JSON null (Task 1).

## Task 1: observer hook and frames
Files: modify `src/traffic/sim.py`, `src/traffic/controllers.py`; create `src/traffic/showcase/{__init__,frames}.py`; test `tests/test_showcase_frames.py`.
Produces:
- `run_episode(..., observer=None)`; calls `observer.start(sim, scheduled, warmup, end)` once and `observer.step(t, sim, controller, wait, arrived)` every second.
- `GPController.last_eval = (t, scores, chosen)`.
- `record_episode(sc, spec, settings, emit) -> EpisodeResult`; frame `{"t", "c": [id, x_dm, y_dm, angle, waited, ...], "s", "q", "n", "d", "gp"?: {"s": [4], "c"}}`, coordinates relative to junction C, `waited` is 0 for a moving vehicle.
Tests: metrics and both series identical with and without the recorder (baseline and gp, `sumo`); one frame per second; queue equals `queue_series`; final `n` equals throughput; frames are strict JSON.

## Task 2: requests and page data
Files: create `showcase/runs.py`, `showcase/data.py`; test `tests/test_showcase_runs.py`.
Produces:
- `parse_request(params: dict[str, str], settings, levels) -> (test_set | None, Scenario, [method keys])`; keys `baseline, ga, gp, actuated`; `scenario=custom` with `volume` 100..2400, `n,e,s,w` >= 0 with positive sum, `left` 0..0.6, `seed` 0..99999; right turns stay 0.1.
- `method_choices(test_set, sc, keys, settings, artifacts) -> {key: {"label", "spec"}}`.
- `saved_metrics(test_set, sc, key, settings) -> dict | None`; `matches(metrics, saved) -> bool | None` (tolerance 1e-6).
- `page_data(settings, live, recordings) -> dict`; `expr_tree(expr) -> {"label", "children"}`.

## Task 3: live runner and server
Files: create `showcase/live.py`, `showcase/server.py`, `scripts/showcase.py`; test `tests/test_showcase_live.py`.
Produces:
- `LiveRun(sc, test_set, choices, settings, worker=run_method)`, `.events()` yielding `frames | done | error | ping`, `.stop()`.
- `make_server(settings, page: str, port) -> ThreadingHTTPServer`; `GET /`, `GET /api/stream?...` (events `start`, run messages, `end`).

## Task 4: page and recorder
Files: create `showcase/page.py`, `showcase/static/{page.html,style.css,draw.js,app.js,tabs.js}`, `scripts/record_showcase.py`; test `tests/test_showcase_page.py`.
Produces: `pack(obj) -> str` / `unpack(str)` (gzip, base64); `build_page(data) -> str`, self-contained.
Recorded: `A_medium_balanced`, `A_heavy_ew_heavy`, `B_changing`, `B_heavy_uneven_turns`, seed 1001, four methods; the script fails if any metrics differ from `results/eval/*.csv`.

## Task 5: checks and docs
Full tests; record; browser check of live mode, the file from disk, and the switch after killing the server mid-run; file size (< 40 MB) and time to first frames (< 5 s); README section; CLAUDE.md unchanged.
