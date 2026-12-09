"""PONTO DE ENTRADA do pipeline agêntico: do pedido em linguagem natural à figura.

É por aqui que se usa o sistema (linha de comandos ou Python). A lógica está nos ficheiros por papel
(ver src/agents/__init__.py para o mapa); este módulo só documenta que requisito do enunciado cada nó
satisfaz (para o relatório e para a defesa) e oferece o comando.

    parse -> analyze -> select -> generate -> audit -> execute -> critique -> END
                                     ^           |        |          |
                                     +-----------+--------+----------+   (feedback / traceback / crítica)

Executar:  python -m src.agents.pipeline "Esperança de vida por país em 2007" [--year 2002] [--no-critic]
"""
from src.agents.graph import build_pipeline, get_llm, run_pipeline, save_pipeline_diagram  # noqa: F401 (reexportados)

# Que requisito do enunciado cada nó do grafo satisfaz.
NODE_REQUIREMENTS = {
    "parse":    "Pipeline LangChain: saída estruturada (pydantic) converte o pedido numa especificação validada",
    "analyze":  "Requisito: analisa o volume e a cardinalidade das variáveis no dataset",
    "select":   "Requisito: seleciona de forma autónoma a geometria mais indicada (regras + LLM com guarda-corpos)",
    "describe": "Requisito (Parte II): prompt chaining LangChain extrai tendências e escreve título/legenda a partir dos "
                "coeficientes; validador determinístico rejeita números inventados e linguagem causal",
    "generate": "Geração de código gráfico parametrizada (LLM), com reescrita guiada por feedback",
    "audit":    "Requisito: nó de auditoria que valida as escalas de cor (contínuo vs categórico); valida também a geometria",
    "execute":  "Execução isolada do código gerado; o traceback volta ao gerador (controlo de erros)",
    "critique": "Crítica visual: um LLM com visão avalia o PNG e devolve defeitos ao gerador",
    "give_up":  "Saída controlada ao atingir o limite de iterações (robustez do ciclo)",
}


def main(argv=None) -> None:
    """CLI: um pedido em linguagem natural -> figura."""
    import argparse
    ap = argparse.ArgumentParser(description="Pipeline agêntico de visualização")
    ap.add_argument("request", nargs="*", help="pedido em linguagem natural")
    ap.add_argument("--year", type=int, default=None, help="ano a representar (default: o do pedido, ou 2007)")
    ap.add_argument("--no-critic", action="store_true", help="desativa a crítica visual (poupa chamadas à API)")
    args = ap.parse_args(argv)
    req = " ".join(args.request) or "Esperança de vida por país em 2007"
    llm = get_llm()
    out = run_pipeline(req, llm=llm, selector_llm=llm, critic_llm=None if args.no_critic else llm, year=args.year,
                       describer_llm=llm)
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
