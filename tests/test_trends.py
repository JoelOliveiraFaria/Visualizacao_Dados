"""Testes da estatística de tendências e associações (sem rede, sem LLM)."""
import numpy as np
import pandas as pd
import pytest

from src.agents.trends import association_stats, smooth, trend_stats

YEARS = list(range(1952, 2008, 5))


def _df(values, group="A", value="lifeExp"):
    return pd.DataFrame({"continent": group, "year": YEARS, value: values})


def test_slope_known():
    d = _df([50 + 0.5 * (y - 1952) for y in YEARS])  # +0.5/ano = +5 por década
    s = trend_stats(d, "lifeExp", "continent")["series"]["A"]
    assert s["slope_per_decade"] == pytest.approx(5.0, abs=1e-6)
    assert s["direction"] == "up" and s["significant"] and s["r2"] == pytest.approx(1.0)
    assert s["change"] == pytest.approx(27.5) and s["max_drop"] is None


def test_constant_series_is_flat_not_significant():
    s = trend_stats(_df([60.0] * len(YEARS)), "lifeExp", "continent")["series"]["A"]
    assert s["slope_per_decade"] == 0 and s["direction"] == "flat" and not s["significant"]


def test_exponential_suggests_log_and_cagr():
    d = _df([1000 * 1.06 ** (y - 1952) for y in YEARS], value="gdpPercap")
    out = trend_stats(d, "gdpPercap", "continent")
    assert out["suggest_log_scale"] is True
    assert out["series"]["A"]["cagr_pct"] == pytest.approx(6.0, abs=0.01)


def test_linear_does_not_suggest_log():
    assert trend_stats(_df([50 + 0.5 * (y - 1952) for y in YEARS]), "lifeExp", "continent")["suggest_log_scale"] is False


def test_isolated_drop_detected():
    v = [40, 45, 50, 55, 60, 38, 62, 65, 68, 70, 72, 74]  # queda em 1972 -> 1977 (60 -> 38)
    s = trend_stats(_df(v), "lifeExp", "continent")["series"]["A"]
    assert s["max_drop"] == {"from_year": 1972, "to_year": 1977, "drop": 22.0}


def test_global_without_group_and_agg():
    d = pd.concat([_df([1.0] * 12, "A", "pop"), _df([3.0] * 12, "B", "pop")])
    assert trend_stats(d, "pop", None, agg="sum")["series"]["all"]["first"] == 4.0
    assert trend_stats(d, "pop", None, agg="median")["series"]["all"]["first"] == 2.0


def test_short_series_dropped_and_empty_raises():
    d = _df([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).iloc[:2]
    with pytest.raises(ValueError):
        trend_stats(d, "lifeExp", "continent")


def test_missing_column_raises():
    with pytest.raises(ValueError):
        trend_stats(_df([1.0] * 12), "inexistente", "continent")


def test_spearman_beats_pearson_on_monotonic_nonlinear():
    x = np.linspace(1, 100, 80)
    d = pd.DataFrame({"x": x, "y": np.exp(x / 8)})  # monotónica, muito curva
    a = association_stats(d, "x", "y")
    assert a["spearman"] == pytest.approx(1.0) and a["pearson"] < 0.9 and a["nonlinear"] is True


def test_linear_relation_not_flagged_nonlinear():
    x = np.linspace(1, 100, 50)
    a = association_stats(pd.DataFrame({"x": x, "y": 2 * x + 1}), "x", "y")
    assert a["pearson"] == pytest.approx(1.0) and a["nonlinear"] is False and a["slope"] == pytest.approx(2.0)


def test_per_doubling_in_log():
    x = 2.0 ** np.arange(1, 11)
    a = association_stats(pd.DataFrame({"x": x, "y": 3 * np.log2(x) + 10}), "x", "y")
    assert a["per_doubling"] == pytest.approx(3.0) and a["pearson_log_x"] == pytest.approx(1.0)


def test_association_needs_three_points():
    with pytest.raises(ValueError):
        association_stats(pd.DataFrame({"x": [1, 2], "y": [1, 2]}), "x", "y")


def test_smooth_methods():
    x = np.arange(20.0)
    y = 2 * x
    for m in ("loess", "moving_average", "linear"):
        xs, ys = smooth(x[::-1], y[::-1], m)  # entrada desordenada
        assert list(xs) == sorted(xs) and len(ys) == 20
    assert smooth(x, y, "linear")[1] == pytest.approx(y)
    with pytest.raises(ValueError):
        smooth(x, y, "xpto")


def test_real_gapminder_values():
    from src.data_prep import CLEAN
    d = pd.read_csv(CLEAN)
    s = trend_stats(d, "lifeExp", "continent")["series"]
    assert set(s) == {"Africa", "Americas", "Asia", "Europe", "Oceania"}
    assert all(v["direction"] == "up" and v["significant"] for v in s.values())
    a = association_stats(d[d.year == 2007], "gdpPercap", "lifeExp")
    assert a["pearson_log_x"] > a["pearson"] and a["nonlinear"] is True
