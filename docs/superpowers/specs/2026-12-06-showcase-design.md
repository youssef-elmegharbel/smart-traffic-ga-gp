# Web showcase: design

## Intent
A better-looking demonstration for the course discussion than the SUMO viewer windows. It should help explain how each method behaves and works. It is a bonus: it must not change any experiment, method or reported number.

## Goals
- A web page showing several methods side by side on identical traffic, with simple top-down graphics.
- Live mode: SUMO runs on the spot for a chosen test scenario and seed, or for custom traffic.
- A recorded fallback that is ready before the discussion and needs no server, SUMO or Python.
- Show how the GP rule decides, and how the forecast compares with the actual volume.

## Non-goals and anti-goals
- No training from the page, no hosting online, no accounts, no build step or JavaScript framework.
- Failure would be: numbers that disagree with the evaluation, a demo that needs the internet, or a fallback that shares a point of failure with live mode.

## Approaches considered
| Approach | For | Against |
|---|---|---|
| A. Recorded replays in one HTML file | Nothing to break | Cannot change traffic |
| B. Local server running SUMO live | Any scenario or seed on demand | Depends on SUMO and Python on the day |
| C. Rendered video | Safest | Not interactive |

**Chosen (by Youssef): B, with A built in as a ready fallback.**

## What the page shows
- Controls: source (Live / Recorded), scenario, seed, methods, play/pause, speed (1x, 4x, 16x, 60x), time slider, skip warm-up.
- One panel per method: intersection, vehicles, signal colours, current queue, mean delay of the vehicles that have finished so far (labelled as such). Default methods: fixed baseline, GA plan, GP rule. SUMO actuated can be switched on as a fourth.
- Queue-over-time chart with one line per method.
- At the end of a run: the official metrics of each method. For a test scenario and seed, a mark saying whether they equal the saved evaluation results.
- GP tab: the rule drawn as a tree, and the four phase scores at each decision with the chosen phase highlighted.
- Forecast tab: the three test C days, actual volume against each model, and the demand level the selector picked each hour.

## Live mode
- `python scripts/showcase.py` starts a server on 127.0.0.1 only and opens the browser.
- Each method runs headless in its own process through the same `run_episode` code as the evaluation, which gains an optional per-step observer. Frames are streamed to the page as they are produced.
- SUMO runs faster than playback, so the page buffers and plays at the chosen speed. Pausing and rewinding work on the buffer.
- Scenarios: all test A and test B scenarios with any test seed.
- Custom traffic (proposed): sliders for total volume, share per approach and left-turn share, plus a seed. It is labelled "not part of the evaluation". The GA panel uses the plan of the nearest demand level and says which one. A changing-demand run uses the medium plan, as in the evaluation.
- Test C days are 6 simulated hours each and are not animated; they appear in the forecast tab.

## Recorded fallback
- `python scripts/record_showcase.py` writes `results/showcase/replay.html`, a single file with the page, the recordings, the GP tab and the forecast tab. It opens by double click.
- Recorded scenarios, seed 1001, four methods each: `A_medium_balanced`, `A_heavy_ew_heavy`, `B_changing`, `B_heavy_uneven_turns`. The last is included because GA plans do poorly on it, which is a discussion point.
- In live mode the same recordings are available under Source, and an error in a live run offers to switch to them. If the server itself will not start, open the HTML file.

## Technical choices (my calls)
- Server: Python standard library (`http.server` with server-sent events), so nothing new is installed.
- Page: plain HTML, CSS and JavaScript on canvas, no external files or CDN.
- One player for both modes, fed by the same frame format: per simulated second, vehicle positions and headings, signal state, queue, finished-vehicle delay, and GP scores when it decides.
- Code in `src/traffic/showcase/`, scripts in `scripts/`, output under `results/` (not committed).
- The existing SUMO-GUI replay stays.

## Rules kept
Import `traffic` before pandas; workers are top-level functions with controller specs (spawn); every random source seeded; no change to settings, controllers' decisions or saved results.

## Checks
- Test: `run_episode` returns identical metrics and series with and without the observer.
- Test: frame format, server endpoints, custom-scenario validation, and a recording that contains no external links.
- For every recorded scenario, metrics equal `results/eval/*.csv`.
- Browser check of live mode, of the HTML file opened from disk, and of the switch after a forced live failure.
- Measure file size and live start-up time. Target: under 40 MB, first frames within 5 s.
