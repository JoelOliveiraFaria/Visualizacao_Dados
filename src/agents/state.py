"""Estado partilhado dos grafos LangGraph."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class GraphState(TypedDict, total=False):
    """Tudo o que os nós leem/escrevem. `total=False`: os campos vão sendo preenchidos."""
    request: str          # pedido em linguagem natural
    profile: dict         # dicionário de dados (natureza de cada variável)
    code: str             # último código gerado
    audit: dict           # último veredicto do auditor
    feedback: str         # violações do auditor a corrigir (vazio se aprovado)
    error: str            # traceback da última execução (vazio se ok)
    iterations: int       # nº de gerações já feitas
    max_iterations: int   # limite do ciclo (controlo de erros)
    figure_path: str | None
    status: str           # running | success | failed
    # `operator.add` faz o LangGraph ACUMULAR as listas em vez de as substituir:
    # fica o registo completo de todas as iterações (evidência para o relatório).
    history: Annotated[list, operator.add]


class GeometryState(GraphState, total=False):
    """Estado do pipeline completo (src.agents.pipeline): estende o do ciclo mínimo."""
    year_override: int | None  # ano forçado pelo chamador (ex.: --year); None = usar o da especificação
    spec: dict            # {goal, value, categories, year}: o que se quer mostrar
    stats: dict           # volume e cardinalidade medidos nos dados
    critique: dict        # último veredicto do crítico visual: {approved, issues[, note]}
    decision: dict       # geometria escolhida, alternativas permitidas, regra e justificação
