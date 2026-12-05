"""Pipeline agêntico de visualização: especificação, análise, seleção de geometria, auditorias, nós e grafo (Wilke, caps. 2-11).

O agente analisa o VOLUME e a CARDINALIDADE das variáveis pedidas e escolhe sozinho
a geometria mais indicada (ex.: com 142 países, dot plot em vez de barras).

        START -> parse --(spec ok)--> analyze -> select -> generate -> audit --(ok)--> execute --(ok)--> END
                   |                                          ^          |                  |
                   +--(spec inválida)--> END                  +----------+------------------+
                                                              (feedback / traceback; limite -> give_up)

  - parse    : o LLM converte o pedido numa especificação estruturada (ou usa a dada).
  - analyze  : mede cardinalidades, nº de células, tamanho dos grupos (determinístico).
  - select   : regras determinísticas propõem a geometria; um LLM (opcional) escolhe entre
               as ALTERNATIVAS PERMITIDAS e justifica. Fora das permitidas, prevalecem as regras.
  - generate : o LLM escreve o código com a geometria escolhida.
  - audit    : valida a geometria (AST) + a cor (auditor de cor); reprovado -> reescrita.
  - execute  : corre o código; se rebentar, o traceback volta ao gerador.
  - critique : (opcional) um LLM com visão olha para o PNG gerado e aponta defeitos visíveis
               (texto sobreposto, legenda em falta, marcas duplicadas...). Com erros, volta ao gerador;
               no limite de iterações a figura é aceite e os problemas ficam registados.

Executar:  python -m src.agents.geometry "Esperança de vida por país em 2007"
"""
from __future__ import annotations

import ast
import base64
import io
import json
import sys
from datetime import datetime
from typing import Literal

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from src.agents.audit import AuditResult, Finding, audit_color, load_profile
from src.agents.executor import run_code
from src.agents.graph import (DEFAULT_MAX_ITERATIONS, LOG_DIR, get_llm, give_up,
                              route_after_audit, route_after_execute)
from src.agents.nodes import _content_to_text, _slim_profile, extract_code
from src.agents.state import GeometryState
from src.data_prep import CLEAN, ROOT

DEFAULT_YEAR = 2007

# ---------------------------------------------------------------------------
# Vocabulário e limiares (constantes à vista: o relatório justifica cada um)
# ---------------------------------------------------------------------------
GEOMETRIES = ("scatter", "bar", "dotplot", "heatmap", "histogram_density", "box_jitter",
              "violin", "ridgeline", "treemap", "mosaic")
GOALS = ("relationship", "quantity", "distribution", "proportion")

BAR_MAX = 12            # acima disto, barras ficam ilegíveis (rótulos, ruído visual)
FEW_GROUPS = 6          # até 6 grupos: boxplot/violin lado a lado funcionam bem
RIDGE_MAX = 25          # até 25 grupos cabem num ridgeline; acima, só heatmap
MIN_N_VIOLIN = 10       # menos de 10 pontos por grupo: a KDE do violin é enganadora
MOSAIC_MAX_CELLS = 20   # mosaic com mais células deixa de ser legível


class ChartSpec(BaseModel):
    """O que o utilizador quer mostrar, em forma estruturada."""
    goal: Literal["relationship", "quantity", "distribution", "proportion"] = Field(
        description="relationship=relação entre 2 variáveis quantitativas (scatter, com cor/tamanho opcionais); "
                    "quantity=comparar valores por categoria; distribution=forma da distribuição de uma "
                    "variável contínua; proportion=partes de um todo")
    value: str = Field(description="coluna quantitativa a representar (lifeExp, pop ou gdpPercap); "
                                   "em 'relationship' é a variável do eixo y")
    categories: list[str] = Field(default_factory=list,
                                  description="0 a 2 colunas categóricas (country, continent, year); vazio em 'relationship'")
    year: int | None = Field(default=None, description="ano a filtrar; omitir se 'year' é uma categoria")
    x: str | None = Field(default=None, description="só em 'relationship': coluna quantitativa do eixo x")
    color: str | None = Field(default=None, description="só em 'relationship': coluna mapeada em cor (opcional)")
    size: str | None = Field(default=None, description="só em 'relationship': coluna quantitativa mapeada em tamanho (opcional)")


class VisualIssue(BaseModel):
    """Um defeito visível na figura."""
    severity: Literal["error", "warning"] = Field(
        description="error = impede ou dificulta a leitura; warning = defeito menor/estético")
    message: str = Field(description="o que está mal, onde na figura (ex.: 'rótulos de Syria e Sri Lanka sobrepostos')")
    suggestion: str = Field(default="", description="como corrigir no código matplotlib")


class VisualVerdict(BaseModel):
    """Veredicto estruturado do crítico visual."""
    issues: list[VisualIssue] = Field(default_factory=list, description="lista vazia se a figura estiver boa")


class GeometryChoice(BaseModel):
    """Escolha estruturada do LLM entre as geometrias permitidas."""
    geometry: str
    justification: str = Field(description="1-2 frases: porquê esta geometria para estes dados")


# ---------------------------------------------------------------------------
# 1. Especificação: validação
# ---------------------------------------------------------------------------
def normalize_spec(spec: dict) -> dict:
    """Preenche defaults: sem categoria 'year' e sem ano dado -> ano de referência."""
    s = {"goal": spec.get("goal"), "value": spec.get("value"),
         "categories": list(spec.get("categories") or []), "year": spec.get("year")}
    if s["goal"] == "relationship":
        s.update(x=spec.get("x"), color=spec.get("color"), size=spec.get("size"))
        if s["color"] is None and s["categories"]:   # categoria dada num scatter = variável de cor
            s["color"] = s["categories"][0]
        s["categories"] = []
    if "year" in s["categories"] or (s["goal"] == "relationship" and s["color"] == "year"):
        s["year"] = None  # o próprio ano é uma dimensão (categoria ou cor): não se filtra
    elif s["year"] is None:
        s["year"] = DEFAULT_YEAR
    return s


def validate_spec(spec: dict, profile: dict) -> list[str]:
    """Devolve a lista de problemas (vazia = válida)."""
    p = []
    if spec["goal"] not in GOALS:
        p.append(f"goal inválido: {spec['goal']!r} (usar {GOALS})")
    v = spec["value"]
    if v not in profile or not profile[v]["nature"].startswith("quantitative"):
        p.append(f"'value' tem de ser uma coluna quantitativa, recebi {v!r}")
    cats = spec["categories"]
    for c in cats:
        if c not in profile or profile[c]["nature"].startswith("quantitative"):
            p.append(f"categoria inválida: {c!r}")
    if len(cats) != len(set(cats)):
        p.append("categorias repetidas")
    if len(cats) > 2:
        p.append("máximo de 2 categorias")
    if spec["goal"] == "relationship":
        x = spec.get("x")
        if x not in profile or not profile[x]["nature"].startswith("quantitative"):
            p.append(f"'x' tem de ser uma coluna quantitativa, recebi {x!r}")
        elif x == v:
            p.append("'x' e 'value' (eixo y) têm de ser variáveis diferentes")
        col, size = spec.get("color"), spec.get("size")
        if col is not None and col not in profile:
            p.append(f"'color' desconhecida: {col!r}")
        if size is not None and (size not in profile or not profile[size]["nature"].startswith("quantitative")):
            p.append(f"'size' tem de ser uma coluna quantitativa, recebi {size!r}")
    if spec["goal"] in ("quantity", "proportion") and not cats:
        p.append(f"o objetivo '{spec['goal']}' precisa de pelo menos 1 categoria")
    if spec["goal"] == "distribution" and len(cats) > 1:
        p.append("'distribution' suporta no máximo 1 categoria (o agrupamento)")
    if spec["year"] is not None:
        years = available_years()
        if spec["year"] not in years:
            p.append(f"ano sem dados: {spec['year']} (disponíveis: {years})")
    return p


def available_years() -> list[int]:
    """Anos realmente presentes nos dados (o Gapminder só tem de 5 em 5)."""
    return sorted(int(y) for y in pd.read_csv(CLEAN, usecols=["year"])["year"].unique())


# ---------------------------------------------------------------------------
# 2. Análise de volume e cardinalidade (sem LLM)
# ---------------------------------------------------------------------------
def analyze_data(spec: dict, df: pd.DataFrame | None = None) -> dict:
    """Mede o que decide a geometria: nº de linhas, cardinalidades, células, tamanho dos grupos."""
    df = pd.read_csv(CLEAN) if df is None else df
    if spec["year"] is not None:
        df = df[df.year == spec["year"]]
    cats, v = spec["categories"], spec["value"]
    if spec["goal"] == "relationship":
        return _analyze_relationship(spec, df)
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
    return stats


# ---------------------------------------------------------------------------
# 3. Seleção de geometria: regras determinísticas
# ---------------------------------------------------------------------------
def _decision(geometry, allowed, rule, reason):
    return {"geometry": geometry, "allowed": allowed, "rule": rule, "reason": reason, "source": "rules"}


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
        return _decision("scatter", ["scatter"], "R1", why)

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


# ---------------------------------------------------------------------------
# 4. Auditoria de geometria (AST): o código usa mesmo a geometria escolhida?
# ---------------------------------------------------------------------------
BAR_CALLS = {"bar", "barh", "barplot"}
REQUIRED = {  # lista de grupos: o código tem de chamar pelo menos 1 função de CADA grupo
    "scatter": [{"scatter", "scatterplot"}],
    "bar": [BAR_CALLS],
    "dotplot": [{"scatter", "stripplot", "pointplot", "hlines"}],
    "heatmap": [{"imshow", "pcolormesh", "pcolor", "matshow", "heatmap"}],
    "histogram_density": [{"hist", "histplot", "kdeplot", "distplot"}],
    "box_jitter": [{"boxplot"}, {"scatter", "stripplot", "swarmplot"}],
    "violin": [{"violinplot"}],
    "ridgeline": [{"fill_between", "kdeplot"}, {"gaussian_kde", "kdeplot"}],
    "treemap": [{"treemap_layout", "squarify", "Rectangle"}],
    "mosaic": [{"Rectangle", "mosaic"}],
}
FORBIDDEN = {g: BAR_CALLS for g in ("scatter", "dotplot", "heatmap", "treemap", "ridgeline", "violin", "box_jitter")}
ALWAYS_FORBIDDEN = {"pie": "gráfico circular (ângulos/áreas lêem-se mal; Wilke cap. 10)",
                    "bar3d": "gráficos 3D distorcem a perceção", "scatter3D": "gráficos 3D distorcem a perceção",
                    "plot_surface": "gráficos 3D distorcem a perceção"}


def _called_names(tree: ast.AST) -> dict[str, int]:
    """Nome da função chamada -> linha da primeira chamada."""
    out: dict[str, int] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name:
                out.setdefault(name, n.lineno)
    return out


def audit_geometry(code: str, geometry: str) -> AuditResult:
    """Rejeita código que não implementa a geometria escolhida (ou que usa uma proibida)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return AuditResult(False, [Finding("G0", "error", e.lineno or 0, f"Erro de sintaxe: {e.msg}",
                                           "Corrigir a sintaxe do código.")])
    calls, findings = _called_names(tree), []
    for group in REQUIRED[geometry]:
        if not group & calls.keys():
            findings.append(Finding("G1", "error", 0,
                                    f"A geometria escolhida é '{geometry}', mas o código não usa nenhuma de {sorted(group)}.",
                                    f"Implementar o gráfico como '{geometry}'."))
    for name in FORBIDDEN.get(geometry, set()) & calls.keys():
        findings.append(Finding("G2", "error", calls[name],
                                f"'{name}' (barras) não é a geometria escolhida ('{geometry}').",
                                f"Remover as barras e usar '{geometry}'."))
    for name, why in ALWAYS_FORBIDDEN.items():
        if name in calls:
            findings.append(Finding("G3", "error", calls[name], f"'{name}' é proibido: {why}.", "Usar uma geometria 2D adequada."))
    if any(isinstance(n, ast.Constant) and n.value == "3d" for n in ast.walk(tree)):
        findings.append(Finding("G3", "error", 0, "projection='3d' é proibido.", "Usar eixos 2D."))
    return AuditResult(not findings, findings)


def _merge(a: AuditResult, b: AuditResult) -> AuditResult:
    fs = a.findings + b.findings
    return AuditResult(not any(f.severity == "error" for f in fs), fs)


# ---------------------------------------------------------------------------
# 5. Prompts
# ---------------------------------------------------------------------------
GEOMETRY_GUIDE = {
    "scatter": "ax.scatter com x e y nas posições (x = spec.x, y = spec.value). Se MEDIÇÕES.x/y tiver suggest_log_scale=true, "
               "usar escala logarítmica nesse eixo (ax.set_xscale('log') / set_yscale('log')) com marcas legíveis, e dizê-lo no "
               "rótulo do eixo. Tamanho (se pedido): proporcional à ÁREA, s = 900 * pop / pop.max(), NUNCA ao raio. "
               "Cor (se pedida): variável categórica nominal -> df.continent.map(QUALITATIVE) com legenda manual; variável "
               "contínua ou ordenada (ex.: year, lifeExp) -> cmap=SEQUENTIAL ('viridis') com colorbar e unidade; divergente "
               "só com centro com significado (norm=diverging_norm(...)); sem arco-íris. Sobreposição: alpha≈0.7 e edgecolor "
               "branco. Forma redundante opcional (MARKERS por continente). Título e eixos com unidades.",
    "bar": "barras HORIZONTAIS (barh) ordenadas por valor, eixo do valor a começar em 0, rótulos de valor, "
           "uma cor por categoria (QUALITATIVE) só se a categoria for continente.",
    "dotplot": "dot plot ORDENADO por valor: uma linha por categoria (hlines finas a cinzento + scatter), nomes no eixo y "
               "com fonte pequena, figura alta (ex.: figsize=(7, 0.16*n+2)). NÃO usar barras.",
    "heatmap": "heatmap com imshow/pcolormesh, paleta SEQUENCIAL (viridis), colorbar com unidade, "
               "linhas/colunas ordenadas, valores anotados se couberem.",
    "histogram_density": "histograma com density=True e curva de densidade (scipy.stats.gaussian_kde) por cima; "
                         "marcar a mediana.",
    "box_jitter": "boxplot horizontal por grupo + pontos individuais com jitter (rng com seed fixa); indicar n por grupo.",
    "violin": "violinplot por grupo (showmedians=True), grupos ordenados pela mediana, indicar n por grupo.",
    "ridgeline": "ridgeline: uma densidade (gaussian_kde) por grupo, deslocada verticalmente com fill_between, "
                 "grupos ordenados; grupo ordenado (ex.: ano) -> paleta sequencial.",
    "treemap": "treemap com as funções JÁ EXISTENTES `from src.plots import treemap_layout, label_if_fits, contrast_color` (NÃO usar "
               "a biblioteca `squarify`, não está instalada). treemap_layout(sizes, x, y, w, h) recebe um dict {chave: valor} e "
               "devolve {chave: (x, y, largura, altura)}, com TUPLOS. label_if_fits(ax, texto, x, y, w, h, fontsize, color) "
               "mede o texto renderizado e SÓ o escreve se couber no retângulo (devolve True/False): USA-A para TODOS os "
               "rótulos de países, nunca uma regra própria de área/largura (falha com nomes longos). Fixa ax.set_xlim(0,100), "
               "ax.set_ylim(0,100) e ax.axis('off') ANTES de desenhar. Exemplo de 2 níveis:\n"
               "  top = treemap_layout(d.groupby('continent')['pop'].sum().to_dict(), 0, 0, 100, 100)\n"
               "  for cont, (cx, cy, cw, ch) in top.items():\n"
               "      sub = d[d.continent == cont].set_index('country')['pop'].to_dict()\n"
               "      for pais, (x, y, w, h) in treemap_layout(sub, cx, cy, cw, ch).items():\n"
               "          ax.add_patch(Rectangle((x, y), w, h, facecolor=QUALITATIVE[cont], edgecolor='white', linewidth=0.6))\n"
               "          label_if_fits(ax, pais, x, y, w, h, fontsize=7, color=contrast_color(QUALITATIVE[cont]))\n"
               "      ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, edgecolor='white', linewidth=3))  # contorno do continente\n"
               "      if cw > 15 and ch > 8:  # rótulo do continente só se o bloco for grande (Oceânia é estreita)\n"
               "          ax.text(cx + 0.8, cy + 0.8, cont.upper(), fontweight='bold', va='top')\n"
               "      else:  # continente pequeno: rótulo fora do bloco, para NENHUM continente ficar sem identificação\n"
               "          ax.annotate(cont.upper(), (cx + cw / 2, cy), xytext=(0, 6), textcoords='offset points', "
               "ha='center', va='bottom', fontweight='bold', annotation_clip=False)\n"
               "O título tem de indicar o que a área representa (ex.: '... (área ∝ população)'). "
               "cor do texto SEMPRE com contrast_color(cor_do_fundo) (preto/branco conforme o fundo; branco sobre amarelo é ilegível). "
               "Rótulos omitidos em blocos minúsculos são aceitáveis. "
               "área ∝ valor; legenda de continentes opcional (os rótulos de continente já identificam as cores).",
    "mosaic": "mosaic plot desenhado com Rectangle: largura da coluna ∝ total do 1.º fator, altura ∝ proporção do 2.º; "
              "fator ordenado -> paleta sequencial; mostrar contagens nas células grandes.",
}

SYSTEM_PROMPT = """És um programador especialista em visualização de dados com Python (matplotlib, pandas, scipy).
Geras UM script Python completo e executável que produz UMA figura estática do dataset Gapminder, usando
EXATAMENTE a geometria que te é indicada (já foi escolhida por análise de cardinalidade: não a mudes).

AMBIENTE (já definido antes do teu código - NÃO redefinir):
- matplotlib com backend 'Agg'; a variável OUTPUT_PATH é o caminho onde gravar.
- Gravar SEMPRE com plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=200). Nunca plt.show().
- Ler os dados com pd.read_csv("data/gapminder_clean.csv").
- De src.palettes podes importar QUALITATIVE (continente->cor), SEQUENTIAL ('viridis'), DIVERGING, diverging_norm.
  ATENÇÃO: QUALITATIVE é um DICIONÁRIO indexado pelo NOME do continente (QUALITATIVE["Africa"]), NÃO por posição
  inteira (QUALITATIVE[0] dá KeyError). Para colorir: df.continent.map(QUALITATIVE).
- matplotlib >= 3.9: em ax.boxplot/violinplot o argumento é tick_labels=..., NÃO labels=... (removido).

REGRAS (o código é AUDITADO e rejeitado se as violar):
- Geometria: a indicada; proibido gráfico circular (pie) e 3D.
- Cor (Wilke cap. 4): categórica nominal -> paleta qualitativa; contínua/ordenada -> sequencial (viridis);
  sem arco-íris (jet, rainbow, hsv...); evitar > 8 categorias em paleta qualitativa; se a cor não codifica nada, usar cinzento.
- Barras (se for a geometria): eixo do valor a começar em 0.
- Título, rótulos de eixos com unidades e legenda/colorbar sempre presentes; ordenar categorias por valor.
- Variável quantitativa com "suggest_log_scale": true e distribuição de posições -> considerar escala log.

RESPOSTA: apenas um bloco ```python ... ``` com o código completo, sem explicações."""

PARSE_PROMPT = """Converte o pedido numa especificação de gráfico para o dataset Gapminder.
Colunas: country, continent, year (categóricas/ordenada); lifeExp, pop, gdpPercap (quantitativas).
- goal: 'relationship' (relação entre DUAS variáveis quantitativas: scatter), 'quantity' (comparar valores por
  categoria), 'distribution' (forma da distribuição), 'proportion' (partes de um todo).
- value: UMA coluna quantitativa (em 'relationship' é o eixo y). categories: 0 a 2 colunas categóricas (a mais agregada
  primeiro); vazio em 'relationship'.
- Só em 'relationship': x = coluna quantitativa do eixo x; color = coluna mapeada em cor (opcional); size = coluna
  quantitativa mapeada em tamanho (opcional).
- year: o ano pedido; omitir se 'year' for uma das categorias ou a cor.
Pedido: {request}"""

SELECT_PROMPT = """Escolhe a geometria para este gráfico (Wilke, caps. 6-11).
Pedido: {request}
Medições: {stats}
Recomendação das regras: {rec} ({reason})
Geometrias permitidas: {allowed}
Escolhe UMA das permitidas e justifica em 1-2 frases com base na cardinalidade e no volume de dados."""


CRITIC_PROMPT = """És um crítico de visualização de dados (Wilke, "Fundamentals of Data Visualization"). Recebes a IMAGEM
de uma figura gerada por código. Aponta SÓ defeitos concretos e VISÍVEIS na imagem, como:
- texto sobreposto, cortado ou ilegível (rótulos, títulos, legendas, números);
- título, rótulos dos eixos (com unidades) ou legenda/colorbar em falta quando são necessários;
- marcas desenhadas em duplicado (ex.: o mesmo ponto como outlier E como ponto individual);
- elementos a sair da área da figura, áreas vazias excessivas, eixos sem sentido;
- cores confusas ou categorias indistinguíveis; geometria visivelmente diferente de «{geometry}».
Pedido do utilizador: {request}
Geometria pretendida: {geometry}

Regras: sê CONSERVADOR. 'error' só para o que dificulta de facto a leitura; o resto é 'warning'.
- Rótulos OMITIDOS de propósito em marcas minúsculas (ex.: países pequenos num treemap de 142) NÃO são defeito:
  só é defeito texto que se sobrepõe a outro, sai do seu bloco ou é cortado pelo limite da figura.
- Texto com pouco contraste face ao fundo (ex.: branco sobre amarelo) é 'error'.
Não critiques gosto pessoal nem inventes problemas: se a figura estiver boa, devolve a lista vazia.
Em cada problema diz onde está e como corrigir no matplotlib."""

MAX_IMAGE_SIDE = 1600  # px: reduz figuras muito grandes (menos tokens, mesma legibilidade)


def encode_figure(path: str, max_side: int = MAX_IMAGE_SIDE) -> str:
    """Lê o PNG, reduz-o se for grande e devolve-o em base64 (para enviar ao LLM com visão)."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_user_prompt(state: GeometryState) -> str:
    sp, dec = state["spec"], state["decision"]
    parts = [f"DICIONÁRIO DE DADOS:\n{_slim_profile(state['profile'])}",
             f"PEDIDO: {state['request']}",
             f"ESPECIFICAÇÃO: {json.dumps(sp, ensure_ascii=False)}",
             f"MEDIÇÕES: {json.dumps(state['stats'], ensure_ascii=False)}",
             f"GEOMETRIA OBRIGATÓRIA: {dec['geometry']}. Receita: {GEOMETRY_GUIDE[dec['geometry']]}"]
    if sp["year"] is not None:
        parts.append(f"Filtrar year == {sp['year']}.")
    parts.append("Se houver várias linhas por categoria, agregar: soma para contagens/populações, média para taxas.")
    if state.get("code") and (state.get("feedback") or state.get("error")):
        parts.append(f"O teu código anterior:\n```python\n{state['code']}\n```")
        if state.get("feedback"):
            parts.append("FOI REJEITADO (auditoria de código ou crítica visual da figura). Corrige estes problemas:\n"
                         + state["feedback"])
        if state.get("error"):
            parts.append("FALHOU NA EXECUÇÃO. Corrige este erro:\n" + state["error"])
        parts.append("Reescreve o script completo.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 6. Nós
# ---------------------------------------------------------------------------
def make_geometry_nodes(llm, selector_llm=None, judge_llm=None, critic_llm=None):
    """Cria os nós ligados aos LLMs dados (injeção: facilita testes com LLM falso).

    llm          : gera o código e (se não houver `spec`) interpreta o pedido.
    selector_llm : opcional; escolhe entre as geometrias permitidas e justifica.
    judge_llm    : opcional; juiz LLM da auditoria de cor.
    critic_llm   : opcional; modelo COM VISÃO que critica o PNG gerado (nó `critique`).
    """

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True)
    def _call_llm(messages):
        return llm.invoke(messages)

    # Retry com backoff nas falhas transitórias (rede, 429). Respostas mal formatadas (ValueError,
    # incl. erros de validação do pydantic) não se repetem: o mesmo prompt daria o mesmo erro.
    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=3, min=3, max=30), reraise=True,
           retry=retry_if_not_exception_type(ValueError))
    def _parse_llm(request):
        return llm.with_structured_output(ChartSpec).invoke(PARSE_PROMPT.format(request=request)).model_dump()

    def parse(state: GeometryState) -> dict:
        """NÓ PARSE: obtém e valida a especificação (do chamador ou do LLM)."""
        spec = state.get("spec")
        if not spec:
            try:
                spec = _parse_llm(state["request"])
            except Exception as e:
                return {"status": "failed", "error": f"Não consegui interpretar o pedido: {type(e).__name__}: {e}"}
        if state.get("year_override") is not None:  # --year do CLI manda sobre o que o LLM interpretou
            spec = {**spec, "year": state["year_override"]}
        spec = normalize_spec(spec)
        problems = validate_spec(spec, state["profile"])
        if problems:
            return {"spec": spec, "status": "failed", "error": "Especificação inválida: " + "; ".join(problems)}
        return {"spec": spec}

    def analyze(state: GeometryState) -> dict:
        """NÓ ANÁLISE: volume e cardinalidade medidos nos dados."""
        return {"stats": analyze_data(state["spec"])}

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

    def generate(state: GeometryState) -> dict:
        """NÓ GERADOR: escreve (ou reescreve) o código com a geometria escolhida."""
        n = state.get("iterations", 0) + 1
        try:
            resp = _call_llm([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=build_user_prompt(state))])
        except Exception as e:
            return {"iterations": n, "status": "failed", "error": f"Falha do LLM: {type(e).__name__}: {e}"}
        return {"code": extract_code(_content_to_text(resp.content)), "iterations": n,
                "feedback": "", "error": "", "status": "running"}

    def audit(state: GeometryState) -> dict:
        """NÓ AUDITOR: geometria (AST) + cor (auditor de cor)."""
        geo = audit_geometry(state["code"], state["decision"]["geometry"])
        result = _merge(geo, audit_color(state["code"], state["profile"], judge_llm))
        return {"audit": result.to_dict(), "feedback": "" if result.approved else result.feedback(),
                "history": [{"iteration": state["iterations"], "stage": "audit", "approved": result.approved,
                             "findings": result.to_dict()["findings"], "code": state["code"]}]}

    def execute(state: GeometryState) -> dict:
        """NÓ EXECUTOR: corre o código num subprocesso."""
        res = run_code(state["code"], name="geo")
        upd = {"error": res.error, "figure_path": res.figure_path,
               "history": [{"iteration": state["iterations"], "stage": "execute", "ok": res.ok,
                            "error": res.error, "script": res.script_path}]}
        if res.ok:
            upd["status"] = "success"
        return upd

    # Falhas transitórias (rede, 429) repetem-se; respostas mal formatadas (ValueError) não.
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=3, min=3, max=30), reraise=True,
           retry=retry_if_not_exception_type(ValueError))
    def _critic_llm(message):
        return critic_llm.with_structured_output(VisualVerdict).invoke([message])

    def critique(state: GeometryState) -> dict:
        """NÓ CRÍTICO VISUAL: o LLM vê a imagem gerada e aponta defeitos visíveis.

        Aprovado = sem problemas 'error' (calculado aqui, não confiado ao LLM). Se o crítico falhar
        (rede, quota, imagem ilegível) NÃO bloqueia o fluxo: a figura é aceite e a falha fica registada.
        """
        it = state["iterations"]
        try:
            prompt = CRITIC_PROMPT.format(geometry=state["decision"]["geometry"], request=state["request"])
            message = HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_figure(state["figure_path"])}}])
            issues = _critic_llm(message).issues
        except Exception as e:
            crit = {"approved": True, "issues": [], "note": f"Crítico visual indisponível ({type(e).__name__}): figura aceite sem crítica."}
            return {"critique": crit, "feedback": "",
                    "history": [{"iteration": it, "stage": "critique", "approved": True, "issues": [], "note": crit["note"]}]}
        found = [i.model_dump() for i in issues]
        approved = not any(i["severity"] == "error" for i in found)
        feedback = "" if approved else "\n".join(
            f"[VISUAL/{i['severity']}] {i['message']}" + (f" -> {i['suggestion']}" if i["suggestion"] else "")
            for i in found)
        return {"critique": {"approved": approved, "issues": found}, "feedback": feedback,
                "history": [{"iteration": it, "stage": "critique", "approved": approved, "issues": found}]}

    return {"parse": parse, "analyze": analyze, "select": select, "generate": generate,
            "audit": audit, "execute": execute, "critique": critique}


# ---------------------------------------------------------------------------
# 7. Grafo
# ---------------------------------------------------------------------------
def route_after_parse(state: GeometryState) -> str:
    return "end" if state.get("status") == "failed" else "analyze"


def route_after_generate(state: GeometryState) -> str:
    return "end" if state.get("status") == "failed" else "audit"


def route_after_execute_visual(state: GeometryState) -> str:
    """Com crítico visual: execução bem-sucedida segue para a crítica (em vez de terminar)."""
    return "critique" if state.get("status") == "success" else route_after_execute(state)


def route_after_critique(state: GeometryState) -> str:
    """Aprovada -> fim. Reprovada -> reescrever; no limite de iterações aceita-se a figura (com os
    problemas registados em `critique`), porque já existe uma figura válida e legível o suficiente."""
    if state["critique"]["approved"] or state["iterations"] >= state["max_iterations"]:
        return "end"
    return "generate"


def build_geometry_graph(llm, selector_llm=None, judge_llm=None, critic_llm=None):
    nodes = make_geometry_nodes(llm, selector_llm, judge_llm, critic_llm)
    g = StateGraph(GeometryState)
    for name in ("parse", "analyze", "select", "generate", "audit", "execute"):
        g.add_node(name, nodes[name])
    if critic_llm is not None:
        g.add_node("critique", nodes["critique"])
    g.add_node("give_up", give_up)

    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route_after_parse, {"analyze": "analyze", "end": END})
    g.add_edge("analyze", "select")
    g.add_edge("select", "generate")
    g.add_conditional_edges("generate", route_after_generate, {"audit": "audit", "end": END})
    g.add_conditional_edges("audit", route_after_audit,
                            {"execute": "execute", "generate": "generate", "give_up": "give_up"})
    if critic_llm is None:
        g.add_conditional_edges("execute", route_after_execute,
                                {"end": END, "generate": "generate", "give_up": "give_up"})
    else:
        g.add_conditional_edges("execute", route_after_execute_visual,
                                {"critique": "critique", "generate": "generate", "give_up": "give_up"})
        g.add_conditional_edges("critique", route_after_critique, {"end": END, "generate": "generate"})
    g.add_edge("give_up", END)
    return g.compile()


def run_geometry(request: str, spec: dict | None = None, llm=None, selector_llm=None, judge_llm=None,
                 critic_llm=None, max_iterations: int = DEFAULT_MAX_ITERATIONS, label: str = "geo",
                 year: int | None = None) -> dict:
    """Corre o grafo para um pedido, grava o log JSON e devolve o estado final.

    `year`, se dado, substitui o ano da especificação (interpretada pelo LLM ou fornecida).
    `critic_llm`, se dado, ativa o nó de crítica visual (modelo com visão).
    """
    llm = llm or get_llm()
    graph = build_geometry_graph(llm, selector_llm, judge_llm, critic_llm)
    init = {"request": request, "profile": load_profile(), "iterations": 0, "max_iterations": max_iterations,
            "history": [], "status": "running", "year_override": year}
    if spec:
        init["spec"] = spec
    final = graph.invoke(init, config={"recursion_limit": 6 * max_iterations + 15})
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    log.write_text(json.dumps({k: v for k, v in final.items() if k != "profile"},
                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    final["log_path"] = str(log)
    return final


def save_geometry_diagram(path=None) -> str:
    """Grava o diagrama do grafo em Mermaid (para o relatório). Não precisa de LLM."""
    path = path or (ROOT / "outputs" / "graph.mmd")

    class _Dummy:
        def invoke(self, *_a, **_k): raise RuntimeError
    graph = build_geometry_graph(_Dummy(), critic_llm=_Dummy())  # com o nó de crítica visual
    path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    return str(path)


def main(argv=None) -> None:
    """CLI: um pedido em linguagem natural -> figura (usado também por src.agents.pipeline)."""
    import argparse
    ap = argparse.ArgumentParser(description="Pipeline agêntico de visualização (Parte I)")
    ap.add_argument("request", nargs="*", help="pedido em linguagem natural")
    ap.add_argument("--year", type=int, default=None, help="ano a representar (default: o do pedido, ou 2007)")
    ap.add_argument("--no-critic", action="store_true", help="desativa a crítica visual (poupa chamadas à API)")
    args = ap.parse_args(argv)
    req = " ".join(args.request) or "Esperança de vida por país em 2007"
    llm = get_llm()
    out = run_geometry(req, llm=llm, selector_llm=llm, critic_llm=None if args.no_critic else llm, year=args.year)
    dec = out.get("decision", {})
    print("estado:", out["status"], "| iterações:", out["iterations"])
    crit = out.get("critique")
    if crit:
        print("crítica visual:", "aprovada" if crit["approved"] else "REPROVADA (aceite no limite)",
              f"| {len(crit['issues'])} problema(s)", crit.get("note", ""))
        for i in crit["issues"]:
            print(f"   [{i['severity']}] {i['message']}")
    print("geometria:", dec.get("geometry"), f"({dec.get('source')}, regra {dec.get('rule')}) -", dec.get("reason"))
    print("figura:", out.get("figure_path"))
    print("log:", out["log_path"])
    if out["status"] != "success":
        print("erro:", out.get("error"))


if __name__ == "__main__":
    main()
