"""PAPEL: SELECTOR DE GEOMETRIA (nó `select`).

Decide que gráfico fazer. Dois passos:
  1. REGRAS determinísticas (`choose_geometry`) transformam objetivo + cardinalidade numa geometria
     recomendada e numa lista de alternativas PERMITIDAS (ex.: 142 países -> dot plot, não barras).
  2. Opcionalmente, um LLM escolhe entre as permitidas e justifica. Se propuser uma fora da lista,
     prevalecem as regras (guarda-corpo).

  Lê do estado    : request, spec, stats
  Escreve no estado: decision {geometry, allowed, rule, reason, source}
Os limiares abaixo são constantes à vista: o relatório justifica cada um.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from src.agents.state import GeometryState

# ---------------------------------------------------------------------------
# Vocabulário e limiares
# ---------------------------------------------------------------------------

GEOMETRIES = ("scatter", "bar", "dotplot", "heatmap", "histogram_density", "box_jitter",
              "violin", "ridgeline", "treemap", "mosaic", "scatter_fit", "line", "line_highlight")

BAR_MAX = 12            # acima disto, barras ficam ilegíveis (rótulos, ruído visual)
FEW_GROUPS = 6          # até 6 grupos: boxplot/violin lado a lado funcionam bem
RIDGE_MAX = 25          # até 25 grupos cabem num ridgeline; acima, só heatmap
MIN_N_VIOLIN = 10       # menos de 10 pontos por grupo: a KDE do violin é enganadora
MOSAIC_MAX_CELLS = 20   # mosaic com mais células deixa de ser legível
LINE_MAX = 8            # até 8 séries: linhas com rótulos diretos (mais, os rótulos sobrepõem-se)
CORR_MIN = 0.3          # |r| ou |ρ| abaixo disto: associação fraca, não vale a pena desenhar uma reta

class GeometryChoice(BaseModel):
    """Escolha estruturada do LLM entre as geometrias permitidas."""
    geometry: str
    justification: str = Field(description="1-2 frases: porquê esta geometria para estes dados")

def _decision(geometry, allowed, rule, reason, **extra):
    """`extra`: parâmetros da geometria (ex.: log_y, fit) que o gerador tem de respeitar."""
    return {"geometry": geometry, "allowed": allowed, "rule": rule, "reason": reason, "source": "rules", **extra}


def choose_geometry(spec: dict, stats: dict) -> dict:
    """Regras (Wilke caps. 2-11): objetivo + volume/cardinalidade -> geometria recomendada + alternativas permitidas."""
    goal, cats = spec["goal"], spec["categories"]

    if goal == "relationship":
        logs = [a for a in ("x", "y") if stats[a]["suggest_log_scale"]]
        why = f"Duas variáveis quantitativas ({stats['x']['column']} vs {stats['y']['column']}): scatter, posição em x e y."
        if logs:
            why += " Assimetria forte em " + " e ".join(stats[a]["column"] for a in logs) + ": escala logarítmica."
        if "color" in stats:
            kind = "qualitativa" if stats["color"]["nature"] == "categorical_nominal" else "sequencial"
            why += f" Cor ({stats['color']['column']}): paleta {kind}."
        assoc = stats.get("association")
        if assoc and assoc["significant"] and max(abs(assoc["pearson"]), abs(assoc["spearman"])) >= CORR_MIN \
                and "size" not in stats:  # com tamanho (bolhas) a reta só atrapalha: fica o scatter simples
            fit = "loess" if assoc["nonlinear"] else "linear"
            why += (f" Correlação relevante (r = {assoc['pearson']}, ρ = {assoc['spearman']}): "
                    f"{'LOESS (relação não linear)' if fit == 'loess' else 'reta OLS'} sobre os pontos.")
            return _decision("scatter_fit", ["scatter_fit", "scatter"], "R2", why, fit=fit,
                             log_x=stats["x"]["suggest_log_scale"], log_y=stats["y"]["suggest_log_scale"])
        return _decision("scatter", ["scatter"], "R1", why)

    if goal == "trend":
        n, log = stats["n_series"], stats["trend"]["suggest_log_scale"]
        tail = " Escala logarítmica no eixo y: o crescimento é exponencial." if log else ""
        if spec.get("countries"):
            return _decision("line_highlight", ["line_highlight"], "T1",
                             f"{len(spec['countries'])} séries realçadas pelo utilizador sobre {n} de contexto a cinzento." + tail,
                             log_y=log)
        if n <= LINE_MAX:
            return _decision("line", ["line"], "T2",
                             f"{n} séries (<= {LINE_MAX}): linhas com rótulos diretos, sem legenda." + tail, log_y=log)
        if n <= RIDGE_MAX:
            return _decision("line_highlight", ["line_highlight"], "T3",
                             f"{n} séries ({LINE_MAX} < n <= {RIDGE_MAX}): rótulos sobrepor-se-iam; contexto a cinzento "
                             "e destaque das séries com maior e menor declive." + tail, log_y=log)
        return _decision("heatmap", ["heatmap", "line_highlight"], "T4",
                         f"{n} séries (> {RIDGE_MAX}): linhas a mais para ler; heatmap série x ano com paleta "
                         "sequencial (ou spaghetti com destaques).")

    cards = [stats["categories"][c] for c in cats]
    cells = stats["n_cells"]

    if goal == "quantity":
        if len(cats) == 1:
            if cards[0] <= BAR_MAX:
                return _decision("bar", ["bar", "dotplot"], "Q1",
                                 f"{cards[0]} categorias (<= {BAR_MAX}): barras são legíveis e o comprimento codifica o valor.")
            return _decision("dotplot", ["dotplot"], "Q2",
                             f"{cards[0]} categorias (> {BAR_MAX}): barras ficariam ilegíveis; dot plot ordenado "
                             "usa menos tinta e deixa ler cada categoria.")
        if cells <= BAR_MAX:
            return _decision("bar", ["bar", "heatmap"], "Q3", f"{cells} combinações (<= {BAR_MAX}): barras agrupadas.")
        return _decision("heatmap", ["heatmap"], "Q4",
                         f"{cards[0]} x {cards[1]} = {cells} combinações (> {BAR_MAX}): heatmap com paleta sequencial.")

    if goal == "distribution":
        if not cats:
            return _decision("histogram_density", ["histogram_density"], "D1",
                             "Uma só distribuição: histograma com curva de densidade.")
        g, nmin = cards[0], stats["min_n_per_group"]
        if g <= FEW_GROUPS:
            geo = "box_jitter" if nmin < MIN_N_VIOLIN else "violin"
            why = (f"{g} grupos e o menor tem n={nmin} (< {MIN_N_VIOLIN}): boxplot com pontos, porque a KDE do violin "
                   "seria enganadora." if geo == "box_jitter" else
                   f"{g} grupos com n >= {MIN_N_VIOLIN}: violin plots mostram a forma de cada distribuição.")
            return _decision(geo, ["box_jitter", "violin"], "D2", why)
        if g <= RIDGE_MAX:
            return _decision("ridgeline", ["ridgeline", "box_jitter"], "D3",
                             f"{g} grupos ({FEW_GROUPS} < n <= {RIDGE_MAX}): ridgeline evita a sobreposição de curvas.")
        return _decision("heatmap", ["heatmap"], "D4",
                         f"{g} grupos (> {RIDGE_MAX}): nem ridgeline é legível; heatmap grupo x classes do valor.")

    # proportion
    if len(cats) == 1:
        if cards[0] <= BAR_MAX:
            return _decision("bar", ["bar", "treemap"], "P1", f"{cards[0]} partes (<= {BAR_MAX}): barras de quotas.")
        return _decision("treemap", ["treemap"], "P2", f"{cards[0]} partes (> {BAR_MAX}): treemap, área ∝ quota.")
    if stats["nested"]:
        return _decision("treemap", ["treemap"], "P3", "Categorias hierárquicas (uma dentro da outra): treemap aninhado.")
    if cells <= MOSAIC_MAX_CELLS:
        return _decision("mosaic", ["mosaic", "heatmap"], "P4",
                         f"Duas categorias cruzadas, {cells} células (<= {MOSAIC_MAX_CELLS}): mosaic plot.")
    return _decision("heatmap", ["heatmap"], "P5", f"{cells} células (> {MOSAIC_MAX_CELLS}): heatmap de proporções.")

SELECT_PROMPT = """Escolhe a geometria para este gráfico (Wilke, caps. 6-11).
Pedido: {request}
Medições: {stats}
Recomendação das regras: {rec} ({reason})
Geometrias permitidas: {allowed}
Escolhe UMA das permitidas e justifica em 1-2 frases com base na cardinalidade e no volume de dados."""

def make_select_node(selector_llm=None):
    """Cria o nó `select`. `selector_llm` é opcional: sem ele, só as regras decidem."""

    def select(state: GeometryState) -> dict:
        """NÓ SELEÇÃO: regras propõem; o LLM (opcional) escolhe entre as permitidas."""
        dec = choose_geometry(state["spec"], state["stats"])
        if selector_llm is not None:
            try:
                prompt = SELECT_PROMPT.format(request=state["request"], stats=json.dumps(state["stats"], ensure_ascii=False),
                                              rec=dec["geometry"], reason=dec["reason"], allowed=dec["allowed"])
                choice = selector_llm.with_structured_output(GeometryChoice).invoke(prompt)
                if choice.geometry in dec["allowed"]:
                    dec = {**dec, "geometry": choice.geometry, "reason": choice.justification, "source": "llm"}
                else:  # guarda-corpo: fora das permitidas prevalecem as regras
                    dec["note"] = f"LLM propôs '{choice.geometry}' (não permitida); mantida a regra {dec['rule']}."
            except Exception as e:
                dec["note"] = f"Seletor LLM indisponível ({type(e).__name__}); usadas as regras."
        return {"decision": dec, "iterations": 0, "feedback": "", "error": "",
                "history": [{"stage": "select", "decision": dec}]}

    return select
