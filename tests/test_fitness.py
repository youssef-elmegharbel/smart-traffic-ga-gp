import numpy as np
import pytest

from traffic.config import load_settings
from traffic.fitness import ga_fitness, gp_fitness
from traffic.sim import EpisodeResult

W = load_settings().fitness


def res(mean_delay=0.0, max_queue=0.0, n_longwait=0.0, n_switches=0.0):
    metrics = dict(mean_delay=mean_delay, max_queue=max_queue, n_longwait=n_longwait, n_switches=n_switches)
    return EpisodeResult(metrics, np.zeros(900), np.zeros(900))


def test_ga_fitness_formula():
    assert ga_fitness([res(mean_delay=10, max_queue=20)], W) == pytest.approx(10 + 0.1 * 20)
    assert ga_fitness([res(mean_delay=10), res(mean_delay=30)], W) == pytest.approx(20)


def test_gp_fitness_formula():
    r = res(mean_delay=10, n_longwait=3, n_switches=30)
    expected = 10 + 1.0 * 3 + 0.5 * 30 / 15 + 0.05 * 7
    assert gp_fitness([r], 7, W, measure_s=900) == pytest.approx(expected)


def test_gp_fitness_penalises_size_and_switching():
    base = gp_fitness([res(mean_delay=10)], 5, W)
    assert gp_fitness([res(mean_delay=10, n_switches=30)], 5, W) > base
    assert gp_fitness([res(mean_delay=10)], 50, W) > base
