"""Pipeline agêntico ÚNICO (Parte I): do pedido em linguagem natural à figura.

Um só grafo LangGraph cobre os dois requisitos LangChain/LangGraph da Parte I. Os nós estão
implementados em `src.agents.geometry`; este módulo é o ponto de entrada e documenta que
requisito do enunciado cada nó satisfaz (para o relatório e para a defesa).

    parse -> analyze -> select -> generate -> audit -> execute -> critique -> END
                                     ^           |        |          |
                                     +-----------+--------+----------+   (feedback / traceback / crítica)

Executar:  python -m src.agents.pipeline "Esperança de vida por país em 2007" [--year 2002] [--no-critic]
"""
from src.agents.geometry import (build_geometry_graph as build_pipeline, main,
                                 run_geometry as run_pipeline, save_geometry_diagram)
from src.data_prep import ROOT

# Que requisito do enunciado (Parte I) cada nó do grafo satisfaz.
NODE_REQUIREMENTS = {
    "parse":    "Pipeline LangChain: saída estruturada (pydantic) converte o pedido numa especificação validada",
    "analyze":  "Requisito: analisa o volume e a cardinalidade das variáveis no dataset",
    "select":   "Requisito: seleciona de forma autónoma a geometria mais indicada (regras + LLM com guarda-corpos)",
    "generate": "Geração de código gráfico parametrizada (LLM), com reescrita guiada por feedback",
    "audit":    "Requisito: nó de auditoria que valida as escalas de cor (contínuo vs categórico); valida também a geometria",
    "execute":  "Execução isolada do código gerado; o traceback volta ao gerador (controlo de erros)",
    "critique": "Crítica visual: um LLM com visão avalia o PNG e devolve defeitos ao gerador",
    "give_up":  "Saída controlada ao atingir o limite de iterações (robustez do ciclo)",
}


def save_pipeline_diagram(path=None) -> str:
    """Grava o diagrama Mermaid do pipeline completo (com o nó de crítica) em outputs/graph.mmd."""
    return save_geometry_diagram(path or (ROOT / "outputs" / "graph.mmd"))


if __name__ == "__main__":
    main()
