"""PAPEL: INTÉRPRETE DO PEDIDO (nó `parse`).

Converte o pedido em linguagem natural (ex.: "esperança de vida por país em 2007") numa
ESPECIFICAÇÃO estruturada: {goal, value, categories, year, ...}. Depois valida-a: se o LLM
inventou uma coluna que não existe, o pipeline pára aqui com uma mensagem clara.

  Lê do estado    : request, profile (e year_override, spec se já vier dada)
  Escreve no estado: spec  (ou status="failed" + error se o pedido não faz sentido)
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from src.agents.state import GeometryState
from src.data_prep import CLEAN

DEFAULT_YEAR = 2007
GOALS = ("relationship", "quantity", "distribution", "proportion", "trend")
TREND_GROUPS = (None, "continent", "country")
SMOOTHINGS = (None, "none", "loess", "linear")
MAX_HIGHLIGHTS = 8  # países realçados num gráfico de linhas: acima disto deixa de se distinguir

class ChartSpec(BaseModel):
    """O que o utilizador quer mostrar, em forma estruturada."""
    goal: Literal["relationship", "quantity", "distribution", "proportion", "trend"] = Field(
        description="relationship=relação entre 2 variáveis quantitativas (scatter, com cor/tamanho opcionais); "
                    "quantity=comparar valores por categoria; distribution=forma da distribuição de uma "
                    "variável contínua; proportion=partes de um todo; trend=evolução de uma variável ao longo "
                    "dos anos (linhas)")
    value: str = Field(description="coluna quantitativa a representar (lifeExp, pop ou gdpPercap); "
                                   "em 'relationship' é a variável do eixo y")
    categories: list[str] = Field(default_factory=list,
                                  description="0 a 2 colunas categóricas (country, continent, year); vazio em 'relationship'")
    year: int | None = Field(default=None, description="ano a filtrar; omitir se 'year' é uma categoria")
    x: str | None = Field(default=None, description="só em 'relationship': coluna quantitativa do eixo x")
    color: str | None = Field(default=None, description="só em 'relationship': coluna mapeada em cor (opcional)")
    size: str | None = Field(default=None, description="só em 'relationship': coluna quantitativa mapeada em tamanho (opcional)")
    group: str | None = Field(default=None, description="só em 'trend': 'continent' ou 'country' (uma linha por grupo); "
                                                        "omitir para uma única linha global")
    countries: list[str] = Field(default_factory=list,
                                 description="só em 'trend': países a realçar (nomes como no dataset, em inglês); opcional")
    smoothing: str | None = Field(default=None, description="só em 'trend': 'loess' ou 'linear' se o utilizador pedir "
                                                            "uma linha de tendência suavizada; senão omitir")

def normalize_spec(spec: dict) -> dict:
    """Preenche defaults: sem categoria 'year' e sem ano dado -> ano de referência."""
    s = {"goal": spec.get("goal"), "value": spec.get("value"),
         "categories": list(spec.get("categories") or []), "year": spec.get("year")}
    if s["goal"] == "trend":  # a evolução usa TODOS os anos: nunca se filtra um ano
        countries = list(spec.get("countries") or [])
        group = spec.get("group") or (s["categories"][0] if s["categories"] else None) or ("country" if countries else None)
        s.update(group=group, countries=countries, smoothing=spec.get("smoothing"))
        s["categories"], s["year"] = [], None
        return s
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
    if spec["goal"] == "trend":
        if spec.get("group") not in TREND_GROUPS:
            p.append(f"'group' em 'trend' tem de ser 'continent', 'country' ou omitido, recebi {spec.get('group')!r}")
        known = set(pd.read_csv(CLEAN, usecols=["country"])["country"])
        p += [f"país desconhecido: {c!r}" for c in spec.get("countries", []) if c not in known]
        if len(spec.get("countries", [])) > MAX_HIGHLIGHTS:
            p.append(f"no máximo {MAX_HIGHLIGHTS} países realçados")
        if spec.get("countries") and spec.get("group") != "country":
            p.append("'countries' só faz sentido com group='country'")
        if spec.get("smoothing") not in SMOOTHINGS:
            p.append(f"'smoothing' tem de ser 'loess', 'linear' ou omitido, recebi {spec.get('smoothing')!r}")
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

PARSE_PROMPT = """Converte o pedido numa especificação de gráfico para o dataset Gapminder.
Colunas: country, continent, year (categóricas/ordenada); lifeExp, pop, gdpPercap (quantitativas).
- goal: 'relationship' (relação entre DUAS variáveis quantitativas: scatter), 'quantity' (comparar valores por
  categoria), 'distribution' (forma da distribuição), 'proportion' (partes de um todo), 'trend' (evolução ao
  longo dos anos: "evolução", "ao longo do tempo", "desde 1952", "tendência").
- Só em 'trend': group = 'continent' ou 'country' (uma linha por grupo; omitir para uma linha global);
  countries = países a realçar, com o nome em inglês como no dataset (ex.: 'China', 'India', 'Rwanda');
  smoothing = 'loess' ou 'linear' só se pedirem uma linha de tendência suavizada. Em 'trend' não há year.
- value: UMA coluna quantitativa (em 'relationship' é o eixo y). categories: 0 a 2 colunas categóricas (a mais agregada
  primeiro); vazio em 'relationship'.
- Só em 'relationship': x = coluna quantitativa do eixo x; color = coluna mapeada em cor (opcional); size = coluna
  quantitativa mapeada em tamanho (opcional).
- year: o ano pedido; omitir se 'year' for uma das categorias ou a cor.
Pedido: {request}"""

def make_parse_node(llm):
    """Cria o nó `parse` ligado ao LLM dado (injeção: facilita testes com LLM falso)."""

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

    return parse
