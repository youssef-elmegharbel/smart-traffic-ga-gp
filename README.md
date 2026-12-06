# Smart Traffic Management (Project C)

Individual Machine Learning course project. One simulated four-way intersection in SUMO, comparing:

- a fixed-time baseline,
- SUMO's actuated control (a reference, not a required baseline),
- fixed signal plans optimised by a genetic algorithm (GA),
- an adaptive signal rule evolved by genetic programming (GP),
- a stacked next-hour traffic volume predictor, used to pick the GA plan for each hour.

To watch the methods side by side, see the [web showcase](#web-showcase).

Design: `docs/superpowers/specs/2026-12-05-smart-traffic-design.md`. Plan: `docs/superpowers/plans/2026-12-05-smart-traffic-implementation.md`. Web showcase: `docs/superpowers/specs/2026-12-06-showcase-design.md` and `docs/superpowers/plans/2026-12-06-showcase-implementation.md`.

## Setup

The project uses the shared environment `C:\envs\ml`.

```powershell
C:\envs\ml\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
C:\envs\ml\Scripts\python.exe -m pip install --no-deps -e .
```

SUMO comes from the `eclipse-sumo` package, so no separate installer is needed. Importing `traffic` sets `SUMO_HOME`. In your own scripts, `import traffic` before pandas: libsumo clashes with the installed pyarrow, so the package blocks pyarrow in its process. libsumo prints a harmless pyarrow version warning.

## Data

UCI Metro Interstate Traffic Volume (Hogue, DOI [10.24432/C5X60B](https://doi.org/10.24432/C5X60B), CC BY 4.0). The data is not committed.

```powershell
C:\envs\ml\Scripts\python.exe scripts\download_data.py
```

```powershell
C:\envs\ml\Scripts\python.exe scripts\check_data.py
```

## Experiments

Everything, in order (about an hour on 12 cores). Steps whose outputs already exist are skipped; add `--force` to redo them.

```powershell
C:\envs\ml\Scripts\python.exe scripts\run_all.py
```

| Step | Command (prefix `C:\envs\ml\Scripts\python.exe`) | Main outputs |
|---|---|---|
| Network, demand levels, scenarios | `scripts\build_scenarios.py` | `sim/net/`, `sim/scenarios/sets.json`, `results/levels.json` |
| Time one episode | `scripts\time_one_sim.py` | `results/timing.txt` |
| Next-hour prediction | `scripts\run_ensemble.py` | `results/ensemble/` |
| GA fixed plans | `scripts\run_ga.py` | `results/ga/plans.json`, logbooks, `summary.csv` |
| GP adaptive rule | `scripts\run_gp.py` | `results/gp/best.txt`, `best_tree.png`, logbooks |
| Evaluation | `scripts\run_eval.py --set test_A` (also `test_B`, `test_C`) | `results/eval/` |
| Figures | `scripts\make_plots.py` | `results/plots/` |

`run_ga.py` and `run_gp.py` accept `--pop` and `--gens` for a quick smoke run, written under `results/smoke/`.

## Visual replay

Watch methods side by side on one test scenario in the SUMO viewer (after the full run):

```powershell
C:\envs\ml\Scripts\python.exe scripts\replay.py --scenario A_heavy_ew_heavy
```

One window opens per method, by default baseline, the GA plan and GP. Add `--method baseline gp actuated` to choose, `--paused` to start each window with its play button, `--delay 200` to slow down (milliseconds per simulated second, default 100) and `--close` to close the windows automatically. A wrong `--scenario` name lists the valid ones. Without `--close`, dismiss the "Simulation ended" box in each window and close it; the metrics then print and are checked against the saved evaluation.

## Web showcase

A browser page that shows the methods side by side on identical traffic, with the GP rule tree and its live phase scores, and forecast against actual volume (after the full run). Record the fallback once, then start the live page:

```powershell
C:\envs\ml\Scripts\python.exe scripts\record_showcase.py
```

```powershell
C:\envs\ml\Scripts\python.exe scripts\showcase.py
```

- The page has three tabs: the intersections with queue chart and final results, the GP rule as a tree with its phase scores, and the forecast on the three test C days.
- It needs a current browser and nothing new in Python. Run `record_showcase.py` again whenever the results change; it refuses to write a recording that differs from the saved evaluation.
- Live mode runs SUMO on this computer for any test A or B scenario and test seed, or for custom traffic (which is not part of the evaluation). The server only listens on 127.0.0.1; Ctrl+C stops it.
- `results/showcase/replay.html` is the fallback: four recorded scenarios in one file that opens by double click, with no server, SUMO or Python. If a live run fails, the live page offers to switch to the same recordings.
- For test scenarios the final results are checked against the saved evaluation.
- The "delay, finished" counter covers only vehicles that have already left, so it understates a congested method while the run is going. Compare queues during the run and the final table at the end.

## Seeds and reproducibility

All parameters are in `config/settings.yaml`.

- Scenario seeds come from three separate pools: training (1-3), validation (101-105), test (1001-1010). The seed fixes both the arrivals (written as explicit vehicles into the route file) and SUMO's driver randomness.
- GA runs use seeds 11, 12, 13. GP runs use 21, 22, 23. scikit-learn and LightGBM use `ensemble.random_state`.
- The same scenario, controller and seed give identical metrics, also across processes (tested).
- Final GA plans and the final GP rule are chosen on the validation scenarios. Test scenarios are only used by `run_eval.py`.
- `run_all.py` copies the settings, fitness weights included, to `results/run_settings.yaml` before the first test run.

## Metric definitions

Only vehicles scheduled to depart during the 900 s after the 300 s warm-up are counted.

| Metric | Meaning |
|---|---|
| `mean_delay` | mean over vehicles of (arrival or end of episode) − scheduled departure − free-flow time (43.2 s), not below 0. Includes waiting to enter the network, and vehicles that never finish. |
| `avg_wait`, `max_wait` | halting time (speed below 0.1 m/s) in the network, mean and largest, over vehicles that entered |
| `avg_queue`, `max_queue` | halting vehicles on all eight incoming lanes together, per second: mean and largest |
| `throughput` | counted vehicles that completed their trip |
| `avg_travel_time` | arrival − scheduled departure, completed vehicles |
| `n_longwait` | vehicles that entered the network and halted in it for more than 120 s in total |
| `n_switches` | phase changes |
| `n_uninserted`, `n_unfinished` | vehicles that never entered, or were still driving at the end |

## Tests

```powershell
C:\envs\ml\Scripts\python.exe -m pytest
```

## Layout

```
config/    settings file
data/      dataset (not committed)
sim/       generated network and scenario files
src/       the `traffic` package
scripts/   one entry point per experiment, plus the replay and showcase
tests/     unit and SUMO integration tests
results/   CSV files, plots, saved models (not committed)
report/    report outline, references and discussion notes
docs/      designs, plans and handoff notes
```
