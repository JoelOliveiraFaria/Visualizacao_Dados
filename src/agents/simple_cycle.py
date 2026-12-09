"""CICLO MÍNIMO (Parte I, Fase 1): gerar -> auditar a cor -> executar.

É a versão mais pequena do sistema agêntico e serve para perceber a ideia antes de ler o pipeline
completo (graph.py): um LLM escreve o código, um auditor valida as escalas de cor, o código corre, e
qualquer problema (violação ou traceback) volta ao gerador, que reescreve.

        START -> generate -> audit --(aprovado)--> execute --(ok)--> END
                    ^          |                      |
                    |          +--(reprovado)---------+--(erro de execução)
                    +----------------- feedback / traceback ---+

O ciclo termina em sucesso, ou em falha controlada ao atingir max_iterations (ou se o LLM falhar).
Reutiliza os nós gerador e executor do pipeline completo; só o prompt e o auditor (só cor) mudam.

Executar:  python -m src.agents.simple_cycle "o pedido do gráfico"
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

from langgraph.graph import END, START, StateGraph

from src.agents.color_auditor import audit_color
from src.agents.executor import make_execute_node
from src.agents.generator import _slim_profile, make_generate_node
from src.agents.graph import (DEFAULT_MAX_ITERATIONS, LOG_DIR, get_llm, give_up, route_after_audit,
                              route_after_execute, route_after_generate)
from src.agents.state import GraphState
from src.data_prep import load_profile

SIMPLE_SYSTEM_PROMPT = """És um programador especialista em visualização de dados com Python (matplotlib, seaborn, pandas).
Geras UM script Python completo, executável, que produz UMA figura estática a partir do dataset Gapminder.

AMBIENTE (já definido antes do teu código - NÃO redefinir):
- matplotlib já está com backend 'Agg'. A variável OUTPUT_PATH contém o caminho onde gravar a figura.
- Gravar SEMPRE com: plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=200). Nunca usar plt.show().
- Ler os dados com: df = pd.read_csv("data/gapminder_clean.csv")  (colunas no dicionário de dados abaixo).
- Podes importar de src.palettes: QUALITATIVE (dict continente->cor), MARKERS (dict continente->forma),
  SEQUENTIAL ('viridis'), DIVERGING ('RdBu'), diverging_norm(vmin, vmax, center).

REGRAS DE COR (Wilke, cap. 4) - o teu código será AUDITADO e rejeitado se as violar:
- variável categórica nominal -> paleta QUALITATIVA (usar .map(QUALITATIVE) ou palette qualitativa);
- variável contínua ou ordenada (ex.: year) -> paleta SEQUENCIAL (cmap='viridis');
- paleta DIVERGENTE só se houver centro com significado e DEVE definir o centro (norm=diverging_norm(...) ou TwoSlopeNorm);
- proibido arco-íris (jet, rainbow, hsv, nipy_spectral, gist_rainbow);
- evitar mais de 8 categorias em paleta qualitativa.

REGRAS DE ESCALA E MAPEAMENTO (Wilke, caps. 2-3):
- se uma variável quantitativa tiver "suggest_log_scale": true, usar escala logarítmica no eixo respetivo;
- tamanho de marcador proporcional à ÁREA (parâmetro s), nunca ao raio;
- título, rótulos dos eixos com unidades e legenda/colorbar sempre presentes;
- filtrar um único ano quando o pedido não disser o contrário (usar 2007).

RESPOSTA: apenas um bloco ```python ... ``` com o código completo, sem explicações."""

def build_simple_prompt(state: GraphState) -> str:
    """Monta o prompt do utilizador; em reescritas inclui o código anterior e o problema."""
    parts = [f"DICIONÁRIO DE DADOS:\n{_slim_profile(state['profile'])}",
             f"PEDIDO: {state['request']}"]
    if state.get("code") and (state.get("feedback") or state.get("error")):
        parts.append(f"O teu código anterior:\n```python\n{state['code']}\n```")
        if state.get("feedback"):
            parts.append("FOI REJEITADO PELO AUDITOR DE COR. Corrige estas violações:\n" + state["feedback"])
        if state.get("error"):
            parts.append("FALHOU NA EXECUÇÃO. Corrige este erro:\n" + state["error"])
        parts.append("Reescreve o script completo.")
    return "\n\n".join(parts)

def make_audit_node(judge_llm=None):
    def audit(state: GraphState) -> dict:
        """NÓ AUDITOR: valida as escalas de cor do código (estático + juiz LLM opcional)."""
        result = audit_color(state["code"], state["profile"], judge_llm)
        return {"audit": result.to_dict(),
                "feedback": "" if result.approved else result.feedback(),
                "history": [{"iteration": state["iterations"], "stage": "audit",
                             "approved": result.approved, "findings": result.to_dict()["findings"],
                             "code": state["code"]}]}

    return audit


def build_graph(llm, judge_llm=None):
    """Constrói e compila o grafo mínimo com o LLM dado."""
    g = StateGraph(GraphState)
    g.add_node("generate", make_generate_node(llm, SIMPLE_SYSTEM_PROMPT, build_simple_prompt))
    g.add_node("audit", make_audit_node(judge_llm))
    g.add_node("execute", make_execute_node("fig"))
    g.add_node("give_up", give_up)

    g.add_edge(START, "generate")
    g.add_conditional_edges("generate", route_after_generate, {"audit": "audit", "end": END})
    g.add_conditional_edges("audit", route_after_audit,
                            {"execute": "execute", "generate": "generate", "give_up": "give_up"})
    g.add_conditional_edges("execute", route_after_execute,
                            {"end": END, "generate": "generate", "give_up": "give_up"})
    g.add_edge("give_up", END)
    return g.compile()

def run_request(request: str, llm=None, judge_llm=None, max_iterations: int = DEFAULT_MAX_ITERATIONS,
                label: str = "run") -> dict:
    """Corre o grafo para um pedido, grava o log JSON e devolve o estado final."""
    llm = llm or get_llm()
    graph = build_graph(llm, judge_llm)
    final = graph.invoke({"request": request, "profile": load_profile(), "iterations": 0,
                          "max_iterations": max_iterations, "history": [], "status": "running"},
                         config={"recursion_limit": 6 * max_iterations + 10})
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"{label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    log.write_text(json.dumps({k: v for k, v in final.items() if k != "profile"},
                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    final["log_path"] = str(log)
    return final

if __name__ == "__main__":
    req = " ".join(sys.argv[1:]) or "Scatter de PIB per capita vs esperança de vida em 2007, cor por continente, tamanho por população."
    out = run_request(req)
    print("estado:", out["status"], "| iterações:", out["iterations"])
    print("figura:", out.get("figure_path"))
    print("log:", out["log_path"])
    if out["status"] != "success":
        print("erro:", out.get("error"))
