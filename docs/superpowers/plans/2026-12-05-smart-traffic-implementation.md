# Smart Traffic Management Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Project C pipeline: a SUMO single-intersection simulator with a safety layer, a fixed-time baseline, an actuated reference, GA-optimized fixed plans, a GP-evolved adaptive rule, a stacked next-hour volume predictor, and their integration. Every result must be reproducible with one command per experiment.

**Architecture:** A Python package `traffic` (under `src/`) with one module per responsibility. Every controller only *requests* a phase, and a shared `SafetyLayer` turns requests into legal SUMO signal states. Episodes run in separate processes (libsumo), and each returns an `EpisodeResult` whose metrics feed both the fitness functions and the evaluation. All settings live in one YAML file, and each experiment is a script in `scripts/` that writes CSVs to `results/`.

**Tech Stack:** Python (env `C:\envs\ml`), SUMO (`eclipse-sumo`, `libsumo`, `traci`, `sumolib`), DEAP, scikit-learn, LightGBM, pandas, sympy, scipy, matplotlib, pytest, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-05-smart-traffic-design.md`

## Global Constraints

- Safety layer that no method can override: 3 s yellow, 2 s all-red, minimum green 8 s, maximum green 60 s.
- 4 green phases, in this order: 0 NS through/right, 1 NS left, 2 EW through/right, 3 EW left.
- Each episode has a 300 s warm-up (simulated, excluded from every metric) followed by 900 s measured.
- Baseline: 30 s through phases, 15 s left phases, the same at every demand level.
- GA: 4 integer genes in [8, 60], tournament size 3, blend crossover, bounded Gaussian mutation, 2 elites, population 30, 30 generations, 3 training seeds per evaluation, genes rounded and clipped after every variation.
- GP: decision every 5 s after minimum green, max depth 6, population 100, 30 generations, functions add, sub, mul, protected div, min, max, if-greater.
- GA and GP: 3 independent runs each. The final model is picked on validation scenarios, never on test scenarios.
- Test sets A and B: 10 seeds per scenario. Train, validation and test seeds never overlap.
- Data split: train 2012-2016, validation 2017, test 2018 (adjust only after the data check in Task 2, and record the change in the settings file).
- Lags of 1, 2, 3, 24 and 168 h, looked up by timestamp. Weather at hour t only.
- Stacking uses `Ridge(positive=True)` fitted on 2017 predictions. Base models are then refit on 2012-2017 and the combiner stays frozen.
- Fitness weights are fixed in `config/settings.yaml` before any test scenario runs.
- Metrics are reported as mean and 95% CI over seeds, with a paired Wilcoxon test between methods.
- Windows: multiprocessing uses spawn, so worker functions are top-level and picklable, and controllers are sent to workers as specs (dicts or strings), not as live objects.
- Every random source (numpy, random, DEAP, SUMO `--seed`, sklearn `random_state`) takes its seed from settings or from the scenario.

## Review Focus

1. **Heavy load gridlock:** vehicles that never get inserted, or are still in the network at the end, must count toward delay and must not disappear from the metrics. This is covered by `test_uninserted_vehicles_count_in_delay` in Task 6.
2. **A GP tree returning NaN or inf** (overflow, 0/0): the phase scores must stay usable, and the controller keeps the current phase instead of crashing. This is covered by `test_gp_nan_scores_keep_current_phase` in Task 9.
3. **Predicted volume outside the training levels** (below light or above heavy): it is clamped to the nearest level, never an index error. This is covered by `test_level_for_rate_clamps` in Task 4.
4. **Test C windows that cross a data gap:** the window must be rejected, not silently filled. This is covered by `test_window_rejects_gap` in Task 5.
5. **Re-running gives different numbers:** the same scenario, controller and seed must give identical metrics, including across processes. This is covered by `test_episode_deterministic_across_processes` in Task 6.

---

## File Structure

```
config/settings.yaml          all parameters, seeds, weights, paths
data/raw/                     Metro_Interstate_Traffic_Volume.csv (downloaded, not committed)
sim/net/                      generated SUMO network files
sim/scenarios/                generated route files + scenario JSON
src/traffic/config.py         load settings -> Settings dataclass
src/traffic/data.py           load + clean dataset, features, time splits
src/traffic/levels.py         demand levels, volume -> arrival rate
src/traffic/network.py        build the intersection with netconvert
src/traffic/scenarios.py      Scenario dataclass, route files, scenario sets
src/traffic/safety.py         SafetyLayer state machine
src/traffic/controllers.py    FixedTime, Actuated, GP, PlanSelector controllers
src/traffic/sim.py            run one episode, collect metrics, parallel runner
src/traffic/fitness.py        GA and GP fitness from EpisodeResult
src/traffic/ga.py             DEAP GA
src/traffic/gp.py             DEAP GP, simplification, drawing
src/traffic/ensemble.py       base models, tuning, stacking, metrics
src/traffic/evaluate.py       run methods on test sets, stats, CSV
src/traffic/plots.py          all figures
scripts/                      one entry point per experiment
tests/                        unit + `@pytest.mark.sumo` integration tests
report/                       report outline, references.bib, discussion notes
```

Run tests with `python -m pytest` from the project root (env `C:\envs\ml` active). The SUMO integration tests carry `@pytest.mark.sumo`.

---

### Task 1: Project skeleton, settings, environment

**Files:**
- Create: `pyproject.toml`, `config/settings.yaml`, `src/traffic/__init__.py`, `src/traffic/config.py`, `.gitignore`, `README.md`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `load_settings(path: str | Path = "config/settings.yaml") -> Settings`. `Settings` is a frozen dataclass tree with these sections: `paths`, `seeds`, `safety` (`yellow=3, all_red=2, min_green=8, max_green=60`), `episode` (`warmup_s=300, measure_s=900, step_s=1`), `baseline` (`greens=[30,15,30,15]`), `ga`, `gp`, `fitness`, `levels`, `data`, `ensemble`, `eval` (`test_seeds_per_scenario=10`). Access is by attribute, for example `s.safety.min_green`.

- [ ] **Step 1:** Run `git init` in the project folder. Add `.gitignore` entries for `data/raw/`, `results/`, `sim/scenarios/`, `__pycache__/` and `.pytest_cache/`.
- [ ] **Step 2:** Install the missing packages into `C:\envs\ml`: `pip install eclipse-sumo libsumo traci sumolib sympy pyyaml pytest`. Then check: `python -c "import libsumo, sumolib, deap, lightgbm, sympy; print('ok')"` should print `ok`, and `sumo --version` should print a version.
- [ ] **Step 3: Write the failing test**

```python
def test_settings_pin_spec_values():
    s = load_settings()
    assert (s.safety.yellow, s.safety.all_red, s.safety.min_green, s.safety.max_green) == (3, 2, 8, 60)
    assert (s.episode.warmup_s, s.episode.measure_s) == (300, 900)
    assert s.baseline.greens == [30, 15, 30, 15]
    assert (s.ga.pop, s.ga.gens, s.ga.tournsize, s.ga.elites, s.ga.train_seeds) == (30, 30, 3, 2, 3)
    assert (s.gp.pop, s.gp.gens, s.gp.max_depth, s.gp.decision_interval_s) == (100, 30, 6, 5)
    assert s.ga.runs == s.gp.runs == 3
    assert s.eval.test_seeds_per_scenario == 10
    assert s.data.lags == [1, 2, 3, 24, 168]

def test_seed_pools_disjoint():
    s = load_settings()
    pools = [set(s.seeds.train), set(s.seeds.val), set(s.seeds.test)]
    assert all(a.isdisjoint(b) for i, a in enumerate(pools) for b in pools[i+1:])
```

- [ ] **Step 4:** Run `python -m pytest tests/test_config.py -v`. It should FAIL with an import error.
- [ ] **Step 5:** Implement `load_settings` and write `settings.yaml` with the values above. Also add the tunable defaults that the spec leaves to the builder: `levels.percentiles: [25, 50, 90]`, `levels.max_rate_vph: 2400` (re-check this after Task 6 measures saturation), `fitness.w_queue: 0.1`, `fitness.w_longwait: 1.0`, `fitness.longwait_s: 120`, `fitness.w_switch: 0.5`, `fitness.w_size: 0.05`, `data.split: {train: [2012, 2016], val: [2017, 2017], test: [2018, 2018]}`, seed pools `train: [1..3]`, `val: [101..105]`, `test: [1001..1010]`.
- [ ] **Step 6:** Run the tests again. They should PASS.
- [ ] **Step 7:** Commit with message `chore: project skeleton and settings`.

---

### Task 2: Dataset loading and cleaning

**Files:**
- Create: `src/traffic/data.py`, `scripts/download_data.py`, `scripts/check_data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `load_raw(path) -> pd.DataFrame` and `clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]`. The returned frame is indexed by a unique hourly `DatetimeIndex` named `date_time`, with columns `traffic_volume, temp, rain_1h, snow_1h, clouds_all, weather_main, holiday(bool)`. The dict is a cleaning report with keys `n_duplicates_removed, n_temp_fixed, n_rain_fixed, gaps` (a list of `(start, end)` for runs of missing hours longer than 24 h), `date_min, date_max`.

- [ ] **Step 1: Write the failing tests** using small synthetic frames built in the test:

```python
def test_duplicate_hours_kept_once():           # 2 rows at same hour, different weather_main
    out, rep = clean(df_with_dup)
    assert out.index.is_unique and rep["n_duplicates_removed"] == 1
    assert out.loc[ts, "weather_main"] == first_row_weather

def test_holiday_spread_to_whole_day():          # holiday text only on 00:00 row
    out, _ = clean(df_holiday)
    assert out.loc["2016-07-04", "holiday"].all()
    assert not out.loc["2016-07-05", "holiday"].any()

def test_zero_kelvin_and_extreme_rain_filled():
    out, rep = clean(df_outliers)                # temp=0 at t, rain_1h=9831 at t2
    assert out.loc[t, "temp"] == out.loc[t - 1h, "temp"]
    assert out.loc[t2, "rain_1h"] == out.loc[t2 - 1h, "rain_1h"]
    assert rep["n_temp_fixed"] == 1 and rep["n_rain_fixed"] == 1

def test_gap_reported():                          # 10 days missing
    _, rep = clean(df_gap)
    assert rep["gaps"] == [(gap_start, gap_end)]
```

- [ ] **Step 2:** Run `python -m pytest tests/test_data.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement `load_raw` and `clean`. Treat a rain value as extreme when it is above 100 mm/h. The missing hours are not filled; they stay absent from the index.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Write `scripts/download_data.py`, which fetches the UCI zip (id 492) into `data/raw/`. Write `scripts/check_data.py`, which prints the cleaning report and the row counts per year. Run both and confirm the date range, the gaps and the duplicates. If the 2012-2016 / 2017 / 2018 split leaves too little data in a split, change `data.split` in the settings and note the reason in a YAML comment.
- [ ] **Step 6:** Commit with message `feat: dataset loading and cleaning`.

---

### Task 3: Features and time splits

**Files:**
- Modify: `src/traffic/data.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `clean()` from Task 2.
- Produces: `make_features(df, lags=[1,2,3,24,168]) -> pd.DataFrame`. Each row is one prediction time t. The columns are `lag_1, lag_2, lag_3, lag_24, lag_168, hour, weekday, month, holiday, temp, rain_1h, snow_1h, clouds_all, weather_<one-hot>`, plus the target `y` = volume at t+1 h. Rows where any lag or the target is missing are dropped. Also produces `split(feat, split_cfg) -> dict[str, pd.DataFrame]` with keys `train, val, test`, assigned by the year of the target time.

- [ ] **Step 1: Write the failing tests**

```python
def test_lags_follow_timestamps_not_rows():      # frame with a missing hour
    f = make_features(df_missing_hour)
    # the row whose lag_1 hour is absent must be dropped, not filled with the previous row
    assert t_after_gap not in f.index

def test_target_is_next_hour_and_weather_is_current():
    f = make_features(df)
    assert f.loc[t, "y"] == df.loc[t + 1h, "traffic_volume"]
    assert f.loc[t, "temp"] == df.loc[t, "temp"]     # never t+1

def test_split_has_no_overlap_and_respects_years():
    parts = split(f, cfg)
    assert parts["train"].index.max() < parts["val"].index.min() <= parts["val"].index.max() < parts["test"].index.min()
```

- [ ] **Step 2:** Run `python -m pytest tests/test_features.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement the features with `df["traffic_volume"].reindex(index - pd.Timedelta(hours=k))`, which looks lags up by timestamp.
- [ ] **Step 4:** Run the tests. They should PASS. Then extend `scripts/check_data.py` to print the number of rows each split keeps, because the report needs that number.
- [ ] **Step 5:** Commit with message `feat: leakage-safe features and time splits`.

---

### Task 4: Demand levels and rate rescaling

**Files:**
- Create: `src/traffic/levels.py`
- Test: `tests/test_levels.py`

**Interfaces:**
- Consumes: the cleaned frame and the train split years.
- Produces: `DemandLevels` (a frozen dataclass with `volumes: dict[str,float]` for `light, medium, heavy` and `v_ref: float`, the training 99th percentile). `fit_levels(train_volumes: pd.Series, percentiles=[25,50,90]) -> DemandLevels`. `volume_to_rate(v: float, levels, max_rate_vph) -> float`, which gives the total arrival rate in veh/h, equal to `min(v / v_ref, 1) * max_rate_vph`. `level_for_volume(v: float, levels) -> str` picks the nearest level by volume. Levels are saved to `results/levels.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_levels_from_train_percentiles():
    lv = fit_levels(pd.Series(range(1, 101)), [25, 50, 90])
    assert lv.volumes == pytest.approx({"light": 25.75, "medium": 50.5, "heavy": 90.1})

def test_level_for_rate_clamps():
    assert level_for_volume(-5, lv) == "light"
    assert level_for_volume(1e9, lv) == "heavy"

def test_rate_is_capped():
    assert volume_to_rate(10 * lv.v_ref, lv, 2400) == 2400
```

- [ ] **Step 2:** Run `python -m pytest tests/test_levels.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement the functions with `np.percentile` (linear interpolation).
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Commit with message `feat: demand levels and rescaling`.

---

### Task 5: SUMO network and scenarios

**Files:**
- Create: `src/traffic/network.py`, `src/traffic/scenarios.py`, `scripts/build_scenarios.py`
- Test: `tests/test_network.py` (sumo), `tests/test_scenarios.py`

**Interfaces:**
- Consumes: `DemandLevels`, `volume_to_rate`, the cleaned frame (for test set C).
- Produces:
  - `build_network(out_dir="sim/net") -> Path`, which returns the path to `intersection.net.xml`. The network is one 4-way junction `C` with tls id `C`. Each approach has 1 through/right lane and 1 left-turn lane, and arms are 300 m at 13.89 m/s. The network also has a static tls program with the 4 green phases in Global Constraints order, and their yellow and all-red phases, which `ActuatedController` reuses with `type="actuated"`.
  - `@dataclass(frozen=True) Scenario`: `name: str, seed: int, pattern: dict[str,float]` (shares for the approaches N, S, E, W, summing to 1), `turns: dict[str,float]` (left, through and right shares), `rate_profile: list[tuple[int, float]]` (pairs of start time in s and total veh/h; one entry means constant demand), `level: str | None` (`None` when demand changes), `duration_s: int`. It has `to_json()` and `from_json()`.
  - `write_routes(sc: Scenario, net: Path, out_dir) -> Path`, which writes `<flow>` elements with `probability = rate/3600` for each OD and each profile segment.
  - `scenario_sets(levels, settings, df_clean) -> dict[str, list[Scenario]]` with keys `train, val, test_A, test_B, test_C`.
    - train and val: 3 levels × patterns `balanced (0.25 each)`, `ns_heavy (N,S 0.35 each)`, `ew_heavy (E,W 0.35 each)`, with turns `left 0.2 / through 0.7 / right 0.1`. Seeds come from the train or val pool.
    - test_A: the same 9 combinations × 10 test seeds.
    - test_B: `uneven_turns` (balanced pattern, `left 0.4 / through 0.5 / right 0.1`) at each level, and `changing` (balanced, light → heavy → medium every 400 s), each × 10 test seeds.
    - test_C: three windows of 24 consecutive 2018 hours (a weekday, a weekend day and a holiday if 2018 data has one, otherwise a second weekday). Each hour is a 900 s profile segment at `volume_to_rate(v_hour)`, with balanced pattern and default turns, warm-up then `duration_s = 24*900`, seed taken from the test pool.
  - `select_window(df_clean, start: pd.Timestamp, hours=24) -> pd.Series` raises `ValueError` if any hour in the window is missing.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.sumo
def test_network_has_left_lanes_and_four_greens():
    net = sumolib.net.readNet(build_network(tmp_path), withPrograms=True)
    assert all(len(e.getLanes()) == 2 for e in net.getNode("C").getIncoming())
    greens = [p for p in net.getTLS("C").getPrograms()["0"].getPhases() if "G" in p.state and "y" not in p.state]
    assert len(greens) == 4

def test_seeds_never_shared_between_sets():
    sets = scenario_sets(lv, s, df)
    seeds = {k: {sc.seed for sc in v} for k, v in sets.items()}
    assert seeds["train"].isdisjoint(seeds["val"]) and seeds["train"].isdisjoint(seeds["test_A"] | seeds["test_B"] | seeds["test_C"])
    assert seeds["val"].isdisjoint(seeds["test_A"] | seeds["test_B"] | seeds["test_C"])

def test_test_sets_sizes():
    sets = scenario_sets(lv, s, df)
    assert len(sets["test_A"]) == 9 * 10 and len(sets["test_B"]) == 4 * 10 and len(sets["test_C"]) == 3

def test_window_rejects_gap():
    with pytest.raises(ValueError):
        select_window(df_with_gap, gap_start - 2h, hours=24)

def test_scenario_json_roundtrip():
    assert Scenario.from_json(sc.to_json()) == sc
```

- [ ] **Step 2:** Run `python -m pytest tests/test_network.py tests/test_scenarios.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement `build_network`, which writes `.nod.xml`, `.edg.xml` and `.con.xml` and then calls `netconvert` with `--tls.guess false` and an explicit `tlLogic` (`.tll.xml`). Then implement `Scenario`, `write_routes`, `scenario_sets` and `select_window`.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Write `scripts/build_scenarios.py`, which builds the network, fits the levels, and writes all route files and `sim/scenarios/sets.json`. Run it and check that the files exist.
- [ ] **Step 6:** Commit with message `feat: SUMO network and scenario sets`.

---

### Task 6: Safety layer, simulation runner, baseline and actuated controllers

**Files:**
- Create: `src/traffic/safety.py`, `src/traffic/controllers.py`, `src/traffic/sim.py`, `scripts/time_one_sim.py`
- Test: `tests/test_safety.py`, `tests/test_sim.py` (sumo)

**Interfaces:**
- Consumes: `Scenario` and `write_routes` from Task 5, `Settings`.
- Produces:
  - `SafetyLayer(yellow=3, all_red=2, min_green=8, max_green=60)` has `.step(requested_phase: int | None) -> SignalState` once per second and `.current_phase: int`, `.green_elapsed: int`, `.can_switch: bool` (true when green elapsed ≥ min_green), `.must_switch: bool` (true when green elapsed ≥ max_green). `SignalState = (phase: int, kind: Literal["green","yellow","allred"])`. A request is ignored unless `can_switch`. A switch always runs yellow then all-red. At `must_switch` with no other request, the layer switches to `(current+1) % 4`, and the caller can override that only with another phase.
  - `Observation`: a per-phase numpy array for each terminal, `queue, wait_total, wait_max, approaching, since_served`, plus `current_phase, green_elapsed`.
  - `Controller` protocol: `reset(scenario)`, `request(t: int, obs: Observation, safety: SafetyLayer) -> int | None`, and `uses_builtin_tls: bool`.
  - `FixedTimeController(greens: list[int])`. Requests are clipped to 8–60 by the safety layer.
  - `ActuatedController()`, with `uses_builtin_tls=True`, which switches the tls to the `actuated` program (min 8, max 60).
  - `make_controller(spec: dict) -> Controller`, where `spec["kind"]` is one of `fixed, actuated, gp, selector` (gp and selector are registered in Tasks 9 and 11). Specs are what gets sent to worker processes.
  - `EpisodeResult`, a dataclass with `metrics: dict[str,float]` holding `mean_delay, avg_wait, avg_queue, max_queue, throughput, avg_travel_time, max_wait, n_longwait, n_switches, n_uninserted, n_unfinished`, plus `queue_series: np.ndarray` (total halting vehicles per measured second) and `phase_series`.
  - `run_episode(sc: Scenario, ctrl_spec: dict, settings, gui=False) -> EpisodeResult`, and `run_many(pairs: list[tuple[Scenario, dict]], settings, workers: int | None = None) -> list[EpisodeResult]` using `ProcessPoolExecutor`.
- Metric definitions:
  - Only vehicles whose *scheduled* departure is in the measured window count.
  - The delay of a vehicle is `(arrival or end time) - scheduled depart - free-flow time` (600 m / 13.89 m/s), so it includes the time waiting to be inserted and covers vehicles that never finish.
  - Queue samples (halting vehicles on incoming lanes) count only after the warm-up.

- [ ] **Step 1: Write the failing safety tests**

```python
def test_switch_goes_yellow_then_allred_then_green():
    sl = SafetyLayer(); run(sl, None, 8)               # reach min green
    states = [sl.step(2) for _ in range(6)]
    assert [k for _, k in states] == ["yellow"]*3 + ["allred"]*2 + ["green"]
    assert states[-1][0] == 2

def test_request_ignored_before_min_green():
    sl = SafetyLayer(); run(sl, None, 5)
    assert sl.step(2) == (0, "green")

def test_forced_switch_at_max_green():
    sl = SafetyLayer(); states = run(sl, 0, 61)        # keeps requesting phase 0
    assert ("yellow" in [k for _, k in states]) and max_green_run(states) == 60

def test_invalid_phase_rejected():
    with pytest.raises(ValueError): SafetyLayer().step(4)
```

- [ ] **Step 2:** Run `python -m pytest tests/test_safety.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement `SafetyLayer` and run the tests. They should PASS.
- [ ] **Step 4: Write the failing sim tests**

```python
@pytest.mark.sumo
def test_fixed_baseline_runs_and_reports_all_metrics():
    r = run_episode(small_medium_scenario, {"kind": "fixed", "greens": [30,15,30,15]}, s)
    assert set(r.metrics) >= {"mean_delay","avg_wait","avg_queue","max_queue","throughput","avg_travel_time","max_wait","n_uninserted","n_unfinished"}
    assert len(r.queue_series) == s.episode.measure_s

@pytest.mark.sumo
def test_warmup_excluded():
    r = run_episode(sc_with_vehicles_only_in_warmup, fixed_spec, s)
    assert r.metrics["throughput"] == 0

@pytest.mark.sumo
def test_uninserted_vehicles_count_in_delay():
    r = run_episode(oversaturated_scenario, fixed_spec, s)   # rate far above capacity
    assert r.metrics["n_uninserted"] > 0
    assert r.metrics["mean_delay"] > r.metrics["avg_wait"]    # insertion wait is included

@pytest.mark.sumo
def test_episode_deterministic_across_processes():
    a, b = run_many([(sc, fixed_spec)] * 2, s, workers=2)
    assert a.metrics == b.metrics

@pytest.mark.sumo
def test_actuated_runs():
    assert run_episode(sc, {"kind": "actuated"}, s).metrics["throughput"] > 0
```

- [ ] **Step 5:** Run `python -m pytest tests/test_sim.py -v -m sumo`. The tests should FAIL.
- [ ] **Step 6:** Implement `controllers.py` (fixed and actuated) and `sim.py`. Start SUMO with `--seed <sc.seed> --step-length 1 --no-step-log --time-to-teleport -1`, where `-1` disables teleporting so stuck vehicles stay counted. Track scheduled departures from the route file. Use `traci.simulation.getDepartedIDList` and `getArrivedIDList`, and count the vehicles still pending insertion at the end.
- [ ] **Step 7:** Run the tests. They should PASS.
- [ ] **Step 8:** Write `scripts/time_one_sim.py`, which times one baseline episode per level and prints the seconds per episode and the throughput. If heavy demand is far below saturation, or far beyond it, adjust `levels.max_rate_vph` and note why in a YAML comment. Record the timing in `results/timing.txt`, because it sizes the GA and GP runs (spec Risks).
- [ ] **Step 9:** Commit with message `feat: safety layer, simulator runner, baseline and actuated`.

---

### Task 7: Fitness functions

**Files:**
- Create: `src/traffic/fitness.py`
- Test: `tests/test_fitness.py`

**Interfaces:**
- Consumes: `EpisodeResult.metrics`, `Settings.fitness`.
- Produces: `ga_fitness(results: list[EpisodeResult], w) -> float`, the mean over results of `mean_delay + w.w_queue * max_queue`. `gp_fitness(results, tree_size: int, w) -> float`, the mean over results of `mean_delay + w.w_longwait * n_longwait + w.w_switch * n_switches / (measure_s/60)`, plus `w.w_size * tree_size`. Both are minimized.

- [ ] **Step 1: Write the failing tests**

```python
def test_ga_fitness_formula():
    assert ga_fitness([res(mean_delay=10, max_queue=20)], w) == pytest.approx(10 + 0.1 * 20)

def test_gp_fitness_penalises_size_and_switching():
    base = gp_fitness([res(mean_delay=10, n_longwait=0, n_switches=0)], 5, w)
    assert gp_fitness([res(mean_delay=10, n_longwait=0, n_switches=30)], 5, w) > base
    assert gp_fitness([res(mean_delay=10, n_longwait=0, n_switches=0)], 50, w) > base
```

- [ ] **Step 2:** Run `python -m pytest tests/test_fitness.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement both functions.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Commit with message `feat: GA and GP fitness`.

---

### Task 8: GA, optimized fixed timing

**Files:**
- Create: `src/traffic/ga.py`, `scripts/run_ga.py`
- Test: `tests/test_ga.py`

**Interfaces:**
- Consumes: `run_many`, `ga_fitness`, the `train` and `val` scenario sets.
- Produces:
  - `repair(ind: list[float]) -> list[int]`, which rounds and clips each gene to [8, 60].
  - `evolve_ga(level: str, run_seed: int, settings, scenarios) -> GAResult`, where `GAResult` has `best: list[int], best_fitness, logbook (gen, min, avg, std), n_sim_evals, wall_s`.
  - `select_final_ga(results_by_level, val_scenarios, settings) -> dict[str, list[int]]`, which picks the best of the 3 runs per level on validation and saves `results/ga/plans.json`, with keys `light, medium, heavy`.
- Evaluation: each individual is evaluated on the training scenarios of its level (3 patterns × 3 train seeds) in one `run_many` batch per generation.

- [ ] **Step 1: Write the failing tests**

```python
def test_repair_rounds_and_clips():
    assert repair([7.4, 8.6, 61.0, 30.49]) == [8, 9, 60, 30]

def test_ga_improves_on_toy_fitness(monkeypatch):
    # replace the simulator with a smooth toy: fitness = sum((g - 40)**2)
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    r = evolve_ga("medium", 0, small_settings(pop=20, gens=15), scenarios=[])
    assert r.best_fitness < r.logbook[0]["min"] and all(8 <= g <= 60 for g in r.best)

def test_ga_is_seeded(monkeypatch):
    monkeypatch.setattr(ga, "_evaluate_batch", toy_eval)
    assert evolve_ga("medium", 7, ss, []).best == evolve_ga("medium", 7, ss, []).best
```

- [ ] **Step 2:** Run `python -m pytest tests/test_ga.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement with DEAP: `tools.selTournament(tournsize=3)`, `tools.cxBlend(alpha=0.5)`, and `tools.mutGaussian(sigma=5, indpb=0.25)`, followed by `repair`. Keep 2 elites with `tools.HallOfFame`. Use crossover probability 0.7 and mutation probability 0.3 (both recorded in settings). Isolate `_evaluate_batch(population, scenarios, settings) -> list[float]` so the tests can patch it. Count `n_sim_evals` as the number of episodes actually run.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Write `scripts/run_ga.py`, which runs 3 runs × 3 levels, saves the logbooks to `results/ga/logbook_<level>_<run>.csv`, saves the summary (best fitness mean and std over runs, sim evals, wall time) to `results/ga/summary.csv`, then calls `select_final_ga`. Do a smoke run with `--pop 6 --gens 2` and check that `plans.json` is written.
- [ ] **Step 6:** Commit with message `feat: GA for fixed signal timing`.

---

### Task 9: GP, evolved adaptive rule

**Files:**
- Create: `src/traffic/gp.py`, `scripts/run_gp.py`
- Modify: `src/traffic/controllers.py` (add `GPController`, register `kind="gp"`)
- Test: `tests/test_gp.py`

**Interfaces:**
- Consumes: `Observation`, `SafetyLayer`, `run_many`, `gp_fitness`.
- Produces:
  - `make_pset() -> gp.PrimitiveSet`. Its terminals, as arguments for one phase, are `queue, wait_total, wait_max, approaching, since_served, is_green, green_elapsed, others_queue`, plus ephemeral constants from `uniform(-1, 1)` and the constants `{1, 5, 10}`. Its functions are `add, sub, mul, pdiv` (which returns 1 when |den| < 1e-6), `min, max` and `if_gt(a, b, c, d)` (which returns c if a > b, else d).
  - `GPController(expr: str, decision_interval_s=5)`. Every 5 s with `safety.can_switch` true, it scores all 4 phases. It requests the argmax, and a tie with the current phase keeps the current phase. When `safety.must_switch` is true, it requests the best-scoring *other* phase. NaN or inf scores become `-inf`, and if every score is `-inf` it requests `None`.
  - `evolve_gp(run_seed, settings, scenarios) -> GPResult` with `best_expr: str, best_fitness, logbook, n_sim_evals, wall_s, size`.
  - `simplify(expr: str) -> str` (with sympy, where `if_gt` maps to `Piecewise`) and `draw(expr, path)` (a tree diagram with networkx and matplotlib).
  - `select_final_gp(results, val_scenarios, settings) -> str`, which saves `results/gp/best.txt` with both the raw and the simplified form.
- Evaluation: each generation uses a rotating subset of 6 of the training scenarios, chosen from the run seed and the generation number, and the hall-of-fame elites are re-evaluated on the same subset. Depth is limited with `gp.staticLimit(max_value=6)` on mate and mutate.

- [ ] **Step 1: Write the failing tests**

```python
def test_pset_has_at_least_five_functions():
    assert len([p for p in make_pset().primitives[object]]) >= 5

def test_controller_picks_longest_queue_with_simple_rule():
    c = GPController("queue")
    assert c.request(t=10, obs=obs(queue=[1, 9, 2, 0], current=0, green=10), safety=ready_safety()) == 1

def test_tie_keeps_current_phase():
    assert GPController("1").request(10, obs(current=2, green=10), ready_safety()) in (None, 2)

def test_gp_nan_scores_keep_current_phase():
    c = GPController("pdiv(queue, 0) * 0 * 1e400")      # produces nan/inf
    assert c.request(10, obs(current=3, green=10), ready_safety()) in (None, 3)

def test_forced_switch_chooses_other_phase():
    c = GPController("queue")
    assert c.request(60, obs(queue=[9, 1, 0, 0], current=0, green=60), forced_safety()) == 1

def test_depth_limit_respected(monkeypatch):
    monkeypatch.setattr(gpmod, "_evaluate_batch", toy_eval)
    r = evolve_gp(0, small_settings(pop=30, gens=5), [])
    assert gp.PrimitiveTree.from_string(r.best_expr, make_pset()).height <= 6

def test_simplify_is_equivalent():
    e = "add(queue, mul(0, wait_total))"
    assert simplify(e) == "queue"
```

- [ ] **Step 2:** Run `python -m pytest tests/test_gp.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement `make_pset`, `GPController` and `simplify`/`draw`, then `evolve_gp`. It uses `selTournament(tournsize=3)`, `cxOnePoint`, and mutation that picks uniformly between `mutUniform` (subtree) and `mutNodeReplacement` (point), with 2 elites. `_evaluate_batch` is patchable, as in Task 8. GP individuals reach the workers as `{"kind":"gp","expr":str(ind)}`.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Write `scripts/run_gp.py`, which runs 3 runs, saves the logbooks, `results/gp/summary.csv`, `best.txt` and `best_tree.png`, then calls `select_final_gp`. Do a smoke run with `--pop 10 --gens 2`.
- [ ] **Step 6:** Commit with message `feat: GP adaptive signal rule`.

---

### Task 10: Ensemble, next-hour volume prediction

**Files:**
- Create: `src/traffic/ensemble.py`, `scripts/run_ensemble.py`
- Test: `tests/test_ensemble.py`

**Interfaces:**
- Consumes: `make_features` and `split` from Task 3.
- Produces:
  - `BASE_MODELS: dict[str, Callable[[], estimator]]` with `ridge` (a scaling pipeline), `rf`, `lgbm` and `mlp` (a scaling pipeline, `MLPRegressor(hidden_layer_sizes=(64,32), early_stopping=True)`), all with `random_state` from settings.
  - `tune(name, X_train, y_train, grid, settings) -> dict` uses `GridSearchCV` with `TimeSeriesSplit(n_splits=5)` on the training years only.
  - `Stacker`, which has `fit(train, val, params) -> Stacker`. Fitting trains the bases on train, fits `Ridge(positive=True)` on the val predictions, then refits the bases on train+val and freezes the combiner. `Stacker` also has `predict(X) -> np.ndarray`, `predict_bases(X) -> pd.DataFrame` and `weights_ -> dict[str,float]`.
  - `seasonal_naive(df_feat) -> np.ndarray`, which returns `lag_168`. Note that `lag_168` is the volume 168 h before t, while the target is t+1, so the correct "same hour last week" is the volume at t+1−168 h. Add a feature `lag_167` used **only** by this reference model.
  - `prediction_metrics(y, yhat) -> dict` with `mae, rmse, r2`.
  - `scripts/run_ensemble.py` writes `results/ensemble/metrics.csv` (one row per model: the reference, ridge, rf, lgbm, mlp, average and stacking), `results/ensemble/test_predictions.csv` (with the test-period index t+1 and one column per model), and `weights.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_combiner_weights_non_negative(synthetic_split):
    st = Stacker().fit(*synthetic_split, params={})
    assert all(w >= 0 for w in st.weights_.values())

def test_combiner_fitted_on_val_not_train(synthetic_split, monkeypatch):
    calls = spy_on(Ridge, "fit", monkeypatch)
    Stacker().fit(*synthetic_split, params={})
    assert calls[0].n_rows == len(synthetic_split[1])          # val rows

def test_bases_refit_on_train_plus_val(synthetic_split):
    st = Stacker().fit(*synthetic_split, params={})
    assert st.bases_["ridge"].n_rows_seen_ == len(synthetic_split[0]) + len(synthetic_split[1])

def test_tuning_never_sees_val_or_test(synthetic_split, monkeypatch):
    seen = spy_on(GridSearchCV, "fit", monkeypatch)
    tune("ridge", *xy(synthetic_split[0]), {"model__alpha": [1.0]}, s)
    assert seen[0].index.max() < synthetic_split[1].index.min()

def test_seasonal_reference_uses_same_hour_last_week(feat):
    assert seasonal_naive(feat).loc[t] == raw.loc[t + 1h - 168h, "traffic_volume"]
```

- [ ] **Step 2:** Run `python -m pytest tests/test_ensemble.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement the module. Record `n_rows_seen_` in a thin wrapper so the refit test can check it.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Write `scripts/run_ensemble.py` (with the tuning grids in settings) and run it on the real data. Check that `metrics.csv` has 7 rows.
- [ ] **Step 6:** Commit with message `feat: stacked next-hour volume ensemble`.

---

### Task 11: Integration, plan selection from predictions

**Files:**
- Modify: `src/traffic/controllers.py` (add `PlanSelectorController` and register `kind="selector"`)
- Create: `src/traffic/integration.py`
- Test: `tests/test_integration.py`

**Interfaces:**
- Consumes: `results/ga/plans.json`, `results/ensemble/test_predictions.csv`, `level_for_volume`, test_C scenarios.
- Produces:
  - `hourly_plan_schedule(window_hours: pd.DatetimeIndex, predictions: pd.Series, levels, plans) -> list[list[int]]`, which gives one plan per hour.
  - `PlanSelectorController(schedule: list[list[int]], segment_s=900)`, which runs fixed timing and switches the plan at each segment boundary, once the current cycle ends. Its spec is `{"kind":"selector","schedule":[...]}`.
  - `level_accuracy(pred: pd.DataFrame, actual: pd.Series, levels) -> pd.Series`, the share of hours where each model picks the same level as the true volume.
  - Selector variants for test C: `selector_<model>` for each model in `test_predictions.csv`, and `selector_oracle`, which uses the true volume.

- [ ] **Step 1: Write the failing tests**

```python
def test_schedule_maps_prediction_to_nearest_plan():
    sched = hourly_plan_schedule(idx3, pd.Series([lv.volumes["light"], 1e9, lv.volumes["medium"]], idx3), lv, plans)
    assert sched == [plans["light"], plans["heavy"], plans["medium"]]

def test_selector_changes_plan_at_segment_boundary():
    c = PlanSelectorController([[20,10,20,10],[40,20,40,20]], segment_s=900)
    assert active_plan(c, t=899) == [20,10,20,10] and active_plan(c, t=900 + cycle_len) == [40,20,40,20]

def test_level_accuracy_perfect_for_oracle():
    assert level_accuracy(pd.DataFrame({"oracle": actual}), actual, lv)["oracle"] == 1.0
```

- [ ] **Step 2:** Run `python -m pytest tests/test_integration.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement the integration module and `PlanSelectorController`.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Commit with message `feat: prediction-driven plan selection`.

---

### Task 12: Evaluation, statistics and plots

**Files:**
- Create: `src/traffic/evaluate.py`, `src/traffic/plots.py`, `scripts/run_eval.py`, `scripts/make_plots.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `method_specs(test_set: str, sc: Scenario) -> dict[str, dict]`, which returns the controller spec for each method on that scenario.
    - test_A and test_B: `baseline, actuated, ga_level` (the plan for `sc.level`, or `medium` when `sc.level is None`), `ga_single` (medium) and `gp`.
    - test_C: `baseline, actuated, ga_single, gp`, plus the selector variants from Task 11.
  - `evaluate(test_set, settings) -> pd.DataFrame` has one row per (scenario, seed, method) with all metrics, and is saved to `results/eval/<test_set>.csv`.
  - `summarize(df, metric) -> pd.DataFrame` gives the mean, the 95% CI (t-distribution over seeds) and n for each (test_set, level or pattern, method).
  - `paired_tests(df, metric, pairs) -> pd.DataFrame` gives the Wilcoxon signed-rank p-value per pair on matched seeds. The default pairs are `(gp, baseline), (gp, actuated), (gp, ga_single), (ga_level, baseline), (ga_single, baseline)`.
  - Plots in `plots.py`, each a function of the result CSVs that writes a PNG to `results/plots/`:
    - `methods_by_load`: grouped bars with CI error bars, per metric.
    - `queue_over_time`: one representative seed per method, using `queue_series`, which is saved to `results/eval/series/`.
    - `fitness_curves`: GA and GP min and average over generations, with the spread over 3 runs shaded.
    - `ensemble_vs_models`: MAE and RMSE bars.
    - `pred_vs_actual`, `error_by_hour` and `feature_importance` (for LightGBM gain).
    - `level_accuracy`.

- [ ] **Step 1: Write the failing tests**

```python
def test_methods_get_identical_scenarios_and_seeds(fake_runner):
    df = evaluate("test_A", s)          # runner patched to echo (scenario, seed)
    assert df.groupby("method")[["scenario","seed"]].apply(frozenset).nunique() == 1

def test_ga_level_falls_back_to_medium_for_changing_demand():
    assert method_specs("test_B", changing_sc)["ga_level"]["greens"] == plans["medium"]

def test_ci_matches_scipy():
    out = summarize(toy_df, "avg_wait")
    lo, hi = stats.t.interval(0.95, n-1, loc=m, scale=stats.sem(x))
    assert out.loc[key, ["ci_lo","ci_hi"]].tolist() == pytest.approx([lo, hi])

def test_paired_test_uses_matched_seeds():
    p = paired_tests(toy_df_shuffled, "avg_wait", [("gp","baseline")])
    assert p.iloc[0]["p"] == pytest.approx(stats.wilcoxon(gp_sorted, base_sorted).pvalue)
```

- [ ] **Step 2:** Run `python -m pytest tests/test_evaluate.py -v`. The tests should FAIL.
- [ ] **Step 3:** Implement `evaluate.py` and `plots.py`. Patch the runner through a module-level `_run` attribute.
- [ ] **Step 4:** Run the tests. They should PASS.
- [ ] **Step 5:** Run `python scripts/run_eval.py --set test_A --smoke` (2 scenarios, 2 seeds) and then `python scripts/make_plots.py`. The CSVs and PNGs should appear without errors.
- [ ] **Step 6:** Commit with message `feat: evaluation, statistics and plots`.

---

### Task 13: Full runs, README and report scaffolding

**Files:**
- Create: `scripts/run_all.py`, `report/outline.md`, `report/references.bib`, `report/discussion_notes.md`
- Modify: `README.md`

- [ ] **Step 1:** Write `scripts/run_all.py`, which runs, in order: `build_scenarios`, `run_ensemble`, `run_ga`, `run_gp`, `run_eval` for each of A, B and C, then `make_plots`. Each step is skipped if its outputs already exist, unless `--force` is given. Fitness weights are read from settings and copied into `results/run_settings.yaml` before any test run, which freezes them for the report.
- [ ] **Step 2:** Check the GA and GP budget against `results/timing.txt` (Task 6). If the full GP run would take more than about 8 h on this machine, lower the population or the generations in settings and record the reason (spec Risks).
- [ ] **Step 3:** Run `python scripts/run_all.py`. Then check that `results/eval/test_{A,B,C}.csv`, `results/ga/plans.json`, `results/gp/best.txt`, `results/ensemble/metrics.csv` and every plot exist.
- [ ] **Step 4:** Write the `README.md` sections: setup (env and SUMO install), data download, one command per experiment, where results land, and how seeds are set.
- [ ] **Step 5:** Write `report/references.bib` with Hogue (UCI, DOI 10.24432/C5X60B), Lopez et al. 2018 (SUMO), Fortin et al. 2012 (DEAP), Ke et al. 2017 (LightGBM) and Pedregosa et al. 2011 (scikit-learn). Write `report/outline.md` with the sections from spec §9, including the section comparing GA, GP and ensemble and the limitations section. That section states the dataset limitation from spec §6 and the GA-level information advantage. Write `report/discussion_notes.md` with one paragraph per model, covering how it works and what its numbers mean.
- [ ] **Step 6:** Run the full test suite once: `python -m pytest -v`. Everything should PASS.
- [ ] **Step 7:** Commit with message `docs: README, report scaffolding, full run script`.

---

## Bonus (only after Task 13)

Write `scripts/replay.py --scenario <name> --method <m>`, which runs `run_episode(..., gui=True)` in `sumo-gui` so the methods can be shown side by side at the discussion.
