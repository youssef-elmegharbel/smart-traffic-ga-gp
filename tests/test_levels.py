import pandas as pd
import pytest

from traffic.levels import DemandLevels, fit_levels, level_for_volume, load_levels, save_levels, volume_to_rate


@pytest.fixture
def lv():
    return DemandLevels(volumes={"light": 1000.0, "medium": 3000.0, "heavy": 5000.0}, v_ref=6000.0)


def test_levels_from_train_percentiles():
    lv = fit_levels(pd.Series(range(1, 101)), [25, 50, 90])
    assert lv.volumes == pytest.approx({"light": 25.75, "medium": 50.5, "heavy": 90.1})
    assert lv.v_ref == pytest.approx(99.01)


def test_level_for_volume_picks_nearest(lv):
    assert [level_for_volume(v, lv) for v in (1999, 2001, 3999, 4001)] == ["light", "medium", "medium", "heavy"]


def test_level_for_rate_clamps(lv):
    assert level_for_volume(-5, lv) == "light"
    assert level_for_volume(1e9, lv) == "heavy"


def test_rate_scales_with_volume_and_is_capped(lv):
    assert volume_to_rate(3000, lv, 2400) == pytest.approx(1200)
    assert volume_to_rate(10 * lv.v_ref, lv, 2400) == 2400


def test_levels_roundtrip(lv, tmp_path):
    save_levels(lv, tmp_path / "levels.json")
    assert load_levels(tmp_path / "levels.json") == lv
