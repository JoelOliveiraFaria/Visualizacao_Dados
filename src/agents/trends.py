"""Estatística de tendências e associações (Parte II, Fase 1; Wilke caps. 12-14).

Funções puras e determinísticas (sem LLM): os NÚMEROS vêm daqui; o texto da figura é escrito
depois pelo LLM e validado contra estes valores (ver a cadeia de prompts neste módulo).

  trend_stats(...)       tendência temporal por grupo: declive, IC 95 %, Kendall, variação, CAGR, maior queda
  association_stats(...) associação entre duas variáveis: Pearson (bruto e log), Spearman, declive em log
  smooth(...)            suavização (LOESS, média móvel, reta OLS), reutilizável pelo código gerado
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

# ---------------------------------------------------------------------------
# Limiares (constantes à vista: o relatório justifica cada um)
# ---------------------------------------------------------------------------
LOG_R2_MARGIN = 0.05     # log(y)~ano tem de explicar mais 0.05 de r² do que y~ano para sugerir escala log
NONLINEAR_GAP = 0.10     # |rho| - |r| acima disto: relação monotónica mas não linear -> LOESS em vez de reta
LOESS_FRAC = 0.6         # fração dos pontos usada em cada ajuste local do LOESS
GROWTH_VARS = {"gdpPercap", "pop"}  # variáveis onde o CAGR (crescimento composto) faz sentido
ALPHA = 0.05             # nível de significância usado para falar em "tendência clara"
MAX_PROMPT_SERIES = 12   # acima disto, só as séries realçadas entram nos prompts (142 países não cabem)


# ---------------------------------------------------------------------------
# 1. Tendência temporal
# ---------------------------------------------------------------------------
def _series_stats(years: np.ndarray, y: np.ndarray, value: str) -> dict:
    """Estatísticas de UMA série temporal (anos crescentes, sem nulos)."""
    n = len(years)
    lr = st.linregress(years, y)
    ci = st.t.ppf(0.975, n - 2) * lr.stderr if n > 2 else float("nan")
    tau, tau_p = st.kendalltau(years, y)
    first, last = float(y[0]), float(y[-1])
    out = {
        "n": int(n), "first_year": int(years[0]), "last_year": int(years[-1]),
        "first": round(first, 3), "last": round(last, 3),
        "change": round(last - first, 3),
        "change_pct": round(100 * (last - first) / first, 1) if first else None,
        "slope_per_decade": round(float(lr.slope) * 10, 3),
        "slope_ci95_per_decade": round(float(ci) * 10, 3),
        "r2": round(float(lr.rvalue) ** 2, 3), "p": float(lr.pvalue),
        "kendall_tau": round(float(tau), 3), "kendall_p": float(tau_p),
        "significant": bool(lr.pvalue < ALPHA),
        "direction": "up" if lr.slope > 0 else "down" if lr.slope < 0 else "flat",
    }
    if value in GROWTH_VARS and first > 0 and last > 0 and years[-1] > years[0]:
        out["cagr_pct"] = round(100 * ((last / first) ** (1 / (years[-1] - years[0])) - 1), 2)
    if n > 1:  # maior queda entre observações consecutivas (ex.: Ruanda 1992)
        d = np.diff(y)
        i = int(np.argmin(d))
        out["max_drop"] = ({"from_year": int(years[i]), "to_year": int(years[i + 1]), "drop": round(float(-d[i]), 3)}
                           if d[i] < 0 else None)
    # Escala log: se log(y) é muito mais linear no tempo do que y, o crescimento é exponencial (Wilke 14.3).
    if (y > 0).all() and n > 2:
        r2_log = st.linregress(years, np.log(y)).rvalue ** 2
        out["r2_log"] = round(float(r2_log), 3)
        out["suggest_log_scale"] = bool(r2_log - lr.rvalue ** 2 > LOG_R2_MARGIN)
    else:
        out["suggest_log_scale"] = False
    return out


def trend_stats(df: pd.DataFrame, value: str, group: str | None = None, agg: str = "median") -> dict:
    """Tendência de `value` no tempo, por grupo (ou global se `group` é None).

    Cada ano é agregado por `agg` (mediana: robusta a países extremos; 'sum' para populações).
    Devolve {"group": coluna, "agg": ..., "series": {nome: estatísticas}, "suggest_log_scale": bool}.
    """
    if value not in df.columns or "year" not in df.columns:
        raise ValueError(f"Colunas em falta: {value!r}/'year'")
    keys = [group] if group else []
    s = (df.groupby(keys + ["year"], observed=True)[value].agg(agg).reset_index())
    series = {}
    if group:
        for name, g in s.groupby(group, observed=True):
            g = g.sort_values("year")
            if len(g) >= 3: 
                series[str(name)] = _series_stats(g.year.to_numpy(float), g[value].to_numpy(float), value)
    else:
        g = s.sort_values("year")
        series["all"] = _series_stats(g.year.to_numpy(float), g[value].to_numpy(float), value)
    if not series:
        raise ValueError("Nenhuma série com pelo menos 3 observações")
    # Contagens sobre TODAS as séries (sobrevivem a `slim_trend_stats`, que corta as séries para caber no prompt).
    summary = {"n_series": len(series),
               "n_up": sum(1 for s in series.values() if s["direction"] == "up" and s["significant"]),
               "n_down": sum(1 for s in series.values() if s["direction"] == "down" and s["significant"])}
    return {"group": group, "value": value, "agg": agg, "series": series, "summary": summary,
            "suggest_log_scale": all(v["suggest_log_scale"] for v in series.values())}


def trend_for_spec(df: pd.DataFrame, spec: dict) -> dict:
    """`trend_stats` para uma especificação de tendência (soma para populações, mediana para o resto)."""
    return trend_stats(df, spec["value"], spec.get("group"), agg="sum" if spec["value"] == "pop" else "median")


def pick_highlights(stats: dict, explicit: list[str] | None = None, k: int = 2) -> list[str]:
    """Séries a realçar num gráfico com muitas linhas.

    Se o utilizador indicou quais (`explicit`), são essas. Senão: as `k` com maior declive, as `k` com menor,
    e a que teve a maior queda entre observações consecutivas (determinístico, sem LLM).
    """
    ser = stats["series"]
    if explicit:
        return [n for n in explicit if n in ser]
    by_slope = sorted(ser, key=lambda n: ser[n]["slope_per_decade"])
    picks = by_slope[-k:][::-1] + by_slope[:k]
    drops = {n: s["max_drop"]["drop"] for n, s in ser.items() if s.get("max_drop")}
    if drops:
        picks.append(max(drops, key=drops.get))
    return list(dict.fromkeys(picks))  # sem repetidos, mantém a ordem


def slim_trend_stats(stats: dict, keep: list[str]) -> dict:
    """Cópia das estatísticas só com as séries `keep` (o `summary` continua a descrever todas)."""
    return {**stats, "series": {n: stats["series"][n] for n in keep if n in stats["series"]}}


# ---------------------------------------------------------------------------
# 2. Associação entre duas variáveis
# ---------------------------------------------------------------------------
def association_stats(df: pd.DataFrame, x: str, y: str) -> dict:
    """Associação x~y: Pearson (bruto e com x em log), Spearman, declive, e se a relação é não linear."""
    d = df[[x, y]].dropna()
    n = len(d)
    if n < 3:
        raise ValueError("Precisa de pelo menos 3 pontos")
    r, r_p = st.pearsonr(d[x], d[y])
    rho, rho_p = st.spearmanr(d[x], d[y])
    out = {"x": x, "y": y, "n": int(n),
           "pearson": round(float(r), 3), "pearson_p": float(r_p),
           "spearman": round(float(rho), 3), "spearman_p": float(rho_p),
           "r2": round(float(r) ** 2, 3),
           "significant": bool(r_p < ALPHA),
           "nonlinear": bool(abs(rho) - abs(r) > NONLINEAR_GAP)}
    lr = st.linregress(d[x], d[y])
    out["slope"] = round(float(lr.slope), 6)
    if (d[x] > 0).all():  # x positivo: ajuste em log -> "cada duplicação de x ↔ +k de y"
        lx = np.log2(d[x])
        lr2 = st.linregress(lx, d[y])
        out["pearson_log_x"] = round(float(lr2.rvalue), 3)
        out["per_doubling"] = round(float(lr2.slope), 3)
        out["r2_log_x"] = round(float(lr2.rvalue) ** 2, 3)
    return out


# ---------------------------------------------------------------------------
# 3. Suavização
# ---------------------------------------------------------------------------
def smooth(x, y, method: str = "loess", frac: float = LOESS_FRAC, window: int = 3):
    """Devolve (x_ordenado, y_suavizado).

    method: 'loess' (regressão local; Wilke 14.1), 'moving_average' (janela centrada) ou 'linear' (reta OLS).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if method == "loess":
        from statsmodels.nonparametric.smoothers_lowess import lowess
        fit = lowess(y, x, frac=frac, return_sorted=True)
        return fit[:, 0], fit[:, 1]
    if method == "moving_average":
        ys = pd.Series(y).rolling(window, center=True, min_periods=1).mean().to_numpy()
        return x, ys
    if method == "linear":
        lr = st.linregress(x, y)
        return x, lr.intercept + lr.slope * x
    raise ValueError(f"método de suavização desconhecido: {method!r}")
