# Handoff (state on 2026-12-06)

## State

- All 13 tasks of `superpowers/plans/2026-12-05-smart-traffic-implementation.md` are done, plus the full experiment run, a whole-project review, and the bonus visual replay (`scripts/replay.py`).
- Web showcase (2026-12-06), done and tried by Youssef: `scripts/showcase.py` (live, http://127.0.0.1:8765/) and `scripts/record_showcase.py` (one-file fallback in `results/showcase/replay.html`; rerun it after any change to results). Design and plan are in `docs/superpowers/`. Code in `src/traffic/showcase/`, tests in `tests/test_showcase_*.py` (162 tests in total).
- Report material: `report/outline.md`, `report/discussion_notes.md`, `report/references.bib`. Results are under `results/` (not committed).
- Public repository: `https://github.com/youssef-elmegharbel/smart-traffic-ga-gp` (`origin`, branch `main`).

## Results (mean delay, s per vehicle; lower is better)

| Method | Test A | Test B | Test C |
|---|---|---|---|
| Fixed 30/15 s baseline | 58.8 | 47.0 | 48.2 |
| SUMO actuated (reference) | 29.9 | 31.5 | 31.8 |
| GA plan per level | 43.7 | 59.4 | n/a |
| GA medium plan | 54.5 | 53.2 | 41.2 |
| GP rule | 28.4 | 33.7 | 31.5 |
| Forecast picks GA plan (stacking) | n/a | n/a | 39.7 |

Forecast on 2018: stacking MAE 146.2, RMSE 222.7, level with LightGBM (146.2, 223.3). Confidence intervals and paired tests are in `report/outline.md`.

## Deliberate departures from the plan

- The forecaster also uses the current hour's volume (`lag_0`), approved by Youssef. The project `CLAUDE.md` (local, not committed) still lists the old lags 1, 2, 3, 24, 168. The review had measured the effect on 2018 before the decision; the report says so.
- Arrivals are explicit seeded vehicles in the route file, not `<flow probability>`.
- Test C is 2018-05-22, 06-16 and 05-28 (only days with complete data), 10 seeds each.
- Paired tests are reported per (scenario, seed) pair and per seed.
- Smaller choices: delay is clipped at 0; queue is the total on all 8 incoming lanes; GP trains on rotating subsets and re-scores its 5 best on all training scenarios; the neural network's target is standardised.

## Open items

- Youssef to read the report outline and discussion notes and ask for changes. The written report itself is still to be produced from the outline.
- Minor, left unfixed: the actuated program's yellow and all-red are constants in `network.py`, not read from settings; unfinished vehicles are charged delay only up to the end of the episode (listed as a limitation); the determinism test covers only the fixed controller.

## Gotchas

- Run Python from `C:\envs\ml`. **Import `traffic` before pandas**: libsumo and pyarrow clash, and `traffic/__init__.py` blocks pyarrow with an import finder. Do not downgrade pyarrow, and do not use `sys.modules["pyarrow"] = None` (it breaks scikit-learn).
- Tests: `C:\envs\ml\Scripts\python.exe -m pytest`. Filtering output through a pipe hides the exit code unless `set -o pipefail` is on.
- `run_all.py` skips steps whose outputs exist. After changing the forecaster, rerun `run_ensemble.py`, `run_eval.py --set test_C` and `make_plots.py`, and copy `config/settings.yaml` to `results/run_settings.yaml`.
- The replay uses `traci` with `sumo-gui` (libsumo has no viewer on Windows). Without `--close`, `traci.close()` waits until every window is closed; SUMO first shows a "Simulation ended" box. `traci.gui.screenshot` writes the file only after a further simulation step. A `<snapshot>` entry in the viewer settings made SUMO drop the connection.
- Never commit course documents, `CLAUDE.md`, data or results (`.gitignore` covers them). Keep the repository-local git `user.email` as it is.
- Showcase: `run_episode(observer=...)` only reads from the simulation, and a test keeps metrics identical with it. The page script has no automated tests; after changing `src/traffic/showcase/static/`, check live mode and the recorded file in a browser. The road drawing in `draw.js` is hand-matched to the network in `network.py`. The live "delay, finished" counter covers only vehicles that have left, so it flatters a congested method during a run.
- Ask Youssef before pushing, rewriting history, or changing anything that alters results or scope.
