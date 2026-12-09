"""O GRAFO: liga os nós (um por papel) e decide, depois de cada um, qual é o próximo passo.

Este ficheiro NÃO tem lógica de visualização: só montagem e roteamento. Cada nó vive no seu ficheiro:

    parse     parser.py      interpreta o pedido numa especificação
    analyze   analyst.py     mede volume e cardinalidade
    select    selector.py    escolhe a geometria
    describe  describer.py   escreve título e legenda a partir das estatísticas (opcional; trend e relationship)
    generate  generator.py   escreve (ou reescreve) o código
    audit     auditor.py     valida geometria e cor (color_auditor.py, judge.py)
    execute   executor.py    corre o código num subprocesso
    critique  critic.py      um LLM com visão critica a imagem (opcional)

    START -> parse --(spec ok)--> analyze -> select -> [describe] -> generate -> audit --(ok)--> execute --(ok)--> critique --> END
               |                                          ^          |                |                |
               +--(spec inválida)--> END                  +----------+----------------+----------------+
                                                          (feedback / traceback / crítica; limite -> give_up)

O ciclo termina em sucesso, ou em falha controlada ao atingir `max_iterations` (nunca com uma exceção).
"""
from __future__ import annotations

import json
import os
from datetime import datetime

from langgraph.graph import END, START, StateGraph

from src.agents.analyst import make_analyze_node
from src.agents.auditor import make_audit_node
from src.agents.critic import make_critique_node
from src.agents.describer import make_describe_node
from src.agents.executor import make_execute_node
from src.agents.generator import make_generate_node
from src.agents.parser import make_parse_node
from src.agents.selector import make_select_node
from src.agents.state import GeometryState
from src.data_prep import ROOT, load_profile

LOG_DIR = ROOT / "outputs" / "logs"
DEFAULT_MAX_ITERATIONS = 4


# ---------------------------------------------------------------------------
# Roteamento: depois de cada nó, para onde vamos?
# ---------------------------------------------------------------------------
def route_after_parse(state: GeometryState) -> str:
    """Pedido inválido -> termina; senão segue para a análise."""
    return "end" if state.get("status") == "failed" else "analyze"


def route_after_generate(state: GeometryState) -> str:
    """Se o LLM falhou de vez, termina; senão segue para a auditoria."""
    return "end" if state.get("status") == "failed" else "audit"


def route_after_audit(state: GeometryState) -> str:
    """Aprovado -> executar. Reprovado -> reescrever (ou desistir no limite)."""
    if state["audit"]["approved"]:
        return "execute"
    return "give_up" if state["iterations"] >= state["max_iterations"] else "generate"


def route_after_execute(state: GeometryState) -> str:
    """Sucesso -> fim. Erro -> reescrever (ou desistir no limite). Usado sem crítico visual."""
    if state.get("status") == "success":
        return "end"
    return "give_up" if state["iterations"] >= state["max_iterations"] else "generate"


def route_after_execute_visual(state: GeometryState) -> str:
    """Com crítico visual: execução bem-sucedida segue para a crítica (em vez de terminar)."""
    return "critique" if state.get("status") == "success" else route_after_execute(state)


def route_after_critique(state: GeometryState) -> str:
    """Aprovada -> fim. Reprovada -> reescrever; no limite de iterações aceita-se a figura (com os
    problemas registados em `critique`), porque já existe uma figura válida e legível o suficiente."""
    if state["critique"]["approved"] or state["iterations"] >= state["max_iterations"]:
        return "end"
    return "generate"


def give_up(state: GeometryState) -> dict:
    """Saída controlada: marca falha e guarda a razão, sem lançar exceção."""
    reason = state.get("feedback") or state.get("error") or "limite de iterações atingido"
    return {"status": "failed", "error": f"Desistiu após {state['iterations']} iterações. Último problema: {reason}"}


# ---------------------------------------------------------------------------
# Montagem
# ---------------------------------------------------------------------------
def build_pipeline(llm, selector_llm=None, judge_llm=None, critic_llm=None, describer_llm=None):
    """Constrói e compila o pipeline completo.

    llm          : gera o código e (se não houver `spec`) interpreta o pedido.
    selector_llm : opcional; escolhe entre as geometrias permitidas e justifica.
    judge_llm    : opcional; juiz LLM da auditoria de cor.
    critic_llm   : opcional; modelo COM VISÃO que critica o PNG (ativa o nó `critique`).
    describer_llm: opcional; ativa o nó `describe` (cadeia de prompts que escreve o título e a legenda a partir
                   das estatísticas, só para 'trend' e 'relationship'). Sem ele o pipeline não impõe texto.
    """
    g = StateGraph(GeometryState)
    g.add_node("parse", make_parse_node(llm))
    g.add_node("analyze", make_analyze_node())
    g.add_node("select", make_select_node(selector_llm))
    if describer_llm is not None:
        g.add_node("describe", make_describe_node(describer_llm))
    g.add_node("generate", make_generate_node(llm))
    g.add_node("audit", make_audit_node(judge_llm))
    g.add_node("execute", make_execute_node("geo"))
    if critic_llm is not None:
        g.add_node("critique", make_critique_node(critic_llm))
    g.add_node("give_up", give_up)

    g.add_edge(START, "parse")
    g.add_conditional_edges("parse", route_after_parse, {"analyze": "analyze", "end": END})
    g.add_edge("analyze", "select")
    if describer_llm is None:
        g.add_edge("select", "generate")
    else:  # describe nunca falha (cai no template), por isso não precisa de roteamento condicional
        g.add_edge("select", "describe")
        g.add_edge("describe", "generate")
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


def get_llm(model: str | None = None):
    """Cria o LLM Gemini (chave em GOOGLE_API_KEY, lida do .env)."""
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    load_dotenv()
    return ChatGoogleGenerativeAI(model=model or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"), temperature=0.2,
                                  timeout=int(os.getenv("LLM_TIMEOUT", "60")), max_retries=1)


def run_pipeline(request: str, spec: dict | None = None, llm=None, selector_llm=None, judge_llm=None,
                 critic_llm=None, max_iterations: int = DEFAULT_MAX_ITERATIONS, label: str = "geo",
                 year: int | None = None, describer_llm=None) -> dict:
    """Corre o pipeline para um pedido, grava o log JSON e devolve o estado final.

    `spec`, se dada, dispensa o nó de interpretação do LLM.
    `year`, se dado, substitui o ano da especificação (interpretada pelo LLM ou fornecida).
    `critic_llm`, se dado, ativa o nó de crítica visual (modelo com visão).
    """
    llm = llm or get_llm()
    graph = build_pipeline(llm, selector_llm, judge_llm, critic_llm, describer_llm)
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


def save_pipeline_diagram(path=None) -> str:
    """Grava o diagrama do grafo em Mermaid (para o relatório). Não precisa de LLM."""
    path = path or (ROOT / "outputs" / "graph.mmd")

    class _Dummy:
        def invoke(self, *_a, **_k): raise RuntimeError
    graph = build_pipeline(_Dummy(), critic_llm=_Dummy(), describer_llm=_Dummy())  # com crítica visual e descritor
    path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    return str(path)
