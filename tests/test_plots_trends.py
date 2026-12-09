"""Testes das figuras H1-H8 (sem rede): geram ficheiros e os auxiliares de rótulos funcionam."""
import numpy as np
import pytest

from src import plots, plots_trends
from src.plots_trends import _n, _spread


def test_spread_enforces_min_gap_and_keeps_order():
    ys = np.array([10.0, 10.5, 11.0, 30.0])
    out = _spread(ys, 2.0)
    assert np.all(np.diff(np.sort(out)) >= 2.0 - 1e-9)
    assert list(np.argsort(out)) == list(np.argsort(ys))  # a ordem relativa mantém-se


def test_spread_does_not_move_already_separated_labels():
    ys = np.array([1.0, 10.0, 20.0])
    assert _spread(ys, 2.0) == pytest.approx(ys)


def test_spread_floor():
    out = _spread(np.array([0.0, 1.0]), 5.0, floor=3.0)
    assert out.min() >= 3.0 - 1e-9 and out.max() - out.min() >= 5.0 - 1e-9


def test_number_format_portuguese():
    assert _n(1.25, 1) == "1,2" or _n(1.25, 1) == "1,3"
    assert _n(-3.5, 1) == "−3,5" and _n(3.5, 1, sign=True) == "+3,5"


def test_all_figures_are_generated(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "OUT", tmp_path)  # _save grava em plots.OUT
    plots_trends.main(2007)
    names = sorted(p.name for p in tmp_path.glob("H*.png"))
    assert len(names) == 8 and all((tmp_path / n).stat().st_size > 5000 for n in names)
    assert names[0].startswith("H1_") and names[-1].startswith("H8_")


def test_invalid_year_exits():
    with pytest.raises(SystemExit):
        plots_trends.main(2003)
