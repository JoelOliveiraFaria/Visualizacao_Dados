"""PAPEL: ANALISTA DE DADOS (nó `analyze`). Não usa LLM.

Mede o VOLUME e a CARDINALIDADE do que foi pedido: quantas linhas, quantas categorias,
quantas combinações, quão pequeno é o menor grupo, quão assimétrica é a variável.
São estes números (e não a opinião de um modelo) que o selector usa para escolher a geometria.

  Lê do estado    : spec
  Escreve no estado: stats
"""
from __future__ import annotations

import pandas as pd

from src.agents.state import GeometryState
from src.agents.trends import MAX_PROMPT_SERIES, association_stats, pick_highlights, trend_for_spec
from src.data_prep import CLEAN

def analyze_data(spec: dict, df: pd.DataFrame | None = None) -> dict:
    """Mede o que decide a geometria: nº de linhas, cardinalidades, células, tamanho dos grupos."""
    df = pd.read_csv(CLEAN) if df is None else df
    if spec["year"] is not None:
        df = df[df.year == spec["year"]]
    cats, v = spec["categories"], spec["value"]
    if spec["goal"] == "relationship":
        return _analyze_relationship(spec, df)
    if spec["goal"] == "trend":
        return _analyze_trend(spec, df)
    cards = {c: int(df[c].nunique()) for c in cats}
    n_cells = 1
    for c in cards.values():
        n_cells *= c
    nested = False
    if len(cats) == 2:  # hierarquia: cada valor de uma categoria pertence a um só da outra
        a, b = cats
        nested = bool(df.groupby(b, observed=True)[a].nunique().max() == 1
                      or df.groupby(a, observed=True)[b].nunique().max() == 1)
    stats = {"n_rows": int(len(df)), "categories": cards, "n_cells": int(n_cells), "nested": nested,
             "value": {"min": float(df[v].min()), "max": float(df[v].max()), "skew": round(float(df[v].skew()), 2)}}
    if cats:
        stats["min_n_per_group"] = int(df.groupby(cats[0], observed=True)[v].count().min())
    return stats


def _axis_stats(s: pd.Series) -> dict:
    """Intervalo, assimetria e sugestão de escala log (mesma regra do dicionário de dados: Wilke cap. 3)."""
    skew = float(s.skew())
    return {"min": float(s.min()), "max": float(s.max()), "skew": round(skew, 2),
            "suggest_log_scale": bool(skew > 1 and s.min() > 0)}


def _analyze_relationship(spec: dict, df: pd.DataFrame) -> dict:
    """Scatter: mede cada eixo (assimetria -> escala log), a correlação e o canal de cor/tamanho."""
    from src.data_prep import NATURE
    x, y = spec["x"], spec["value"]
    stats = {"n_rows": int(len(df)), "categories": {}, "n_cells": 1, "nested": False,
             "x": {"column": x, **_axis_stats(df[x])}, "y": {"column": y, **_axis_stats(df[y])},
             "pearson": round(float(df[x].corr(df[y])), 3)}
    if spec.get("color"):
        c = spec["color"]
        stats["color"] = {"column": c, "nature": NATURE.get(c), "cardinality": int(df[c].nunique())}
    if spec.get("size"):
        stats["size"] = {"column": spec["size"], **_axis_stats(df[spec["size"]])}
    stats["association"] = association_stats(df, x, y)  # Pearson/Spearman/declive: base do scatter_fit e do texto
    return stats


def _analyze_trend(spec: dict, df: pd.DataFrame) -> dict:
    """Evolução no tempo: nº de séries, tendência de cada uma (compacta) e as séries a realçar.

    Com muitas séries (142 países) só as realçadas entram nas estatísticas que vão para o prompt.
    """
    full = trend_for_spec(df, spec)
    n = full["summary"]["n_series"]
    highlights = pick_highlights(full, spec.get("countries"))
    keep = list(full["series"]) if n <= MAX_PROMPT_SERIES else highlights
    fields = ("slope_per_decade", "change", "direction", "significant", "max_drop")
    v = spec["value"]
    return {"n_rows": int(len(df)), "categories": {spec["group"]: n} if spec.get("group") else {},
            "n_cells": n, "nested": False, "n_series": n, "n_years": int(df.year.nunique()),
            "value": {"min": float(df[v].min()), "max": float(df[v].max()), "skew": round(float(df[v].skew()), 2)},
            "x": {"column": "year", "min": int(df.year.min()), "max": int(df.year.max())},
            "trend": {"suggest_log_scale": full["suggest_log_scale"], "summary": full["summary"],
                      "series": {k: {f: full["series"][k][f] for f in fields} for k in keep}},
            "highlights": highlights}


def make_analyze_node():
    def analyze(state: GeometryState) -> dict:
        """NÓ ANÁLISE: volume e cardinalidade medidos nos dados."""
        return {"stats": analyze_data(state["spec"])}

    return analyze
