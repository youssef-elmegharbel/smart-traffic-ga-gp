from traffic.config import load_settings


def test_settings_pin_spec_values():
    s = load_settings()
    assert (s.safety.yellow, s.safety.all_red, s.safety.min_green, s.safety.max_green) == (3, 2, 8, 60)
    assert (s.episode.warmup_s, s.episode.measure_s) == (300, 900)
    assert s.baseline.greens == [30, 15, 30, 15]
    assert (s.ga.pop, s.ga.gens, s.ga.tournsize, s.ga.elites, s.ga.train_seeds) == (30, 30, 3, 2, 3)
    assert (s.gp.pop, s.gp.gens, s.gp.max_depth, s.gp.decision_interval_s) == (100, 30, 6, 5)
    assert s.ga.runs == s.gp.runs == 3
    assert s.eval.test_seeds_per_scenario == 10
    assert s.data.lags == [0, 1, 2, 3, 24, 168]


def test_seed_pools_disjoint():
    s = load_settings()
    pools = [set(s.seeds.train), set(s.seeds.val), set(s.seeds.test)]
    assert all(a.isdisjoint(b) for i, a in enumerate(pools) for b in pools[i + 1:])


def test_settings_survive_pickling_for_worker_processes():
    import pickle

    s = load_settings()
    assert pickle.loads(pickle.dumps(s)) == s


def test_paths_resolve_to_project_root_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = load_settings()
    assert s.paths.raw_csv.is_absolute() and s.paths.raw_csv.name == "Metro_Interstate_Traffic_Volume.csv"
