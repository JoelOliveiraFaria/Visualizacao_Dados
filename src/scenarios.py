"""Cenários de validação do pipeline (com o LLM real).

F1-F8: seleção de geometria por cardinalidade. S1-S5: scatter com cores erradas de propósito (auditor de cor).

Cada cenário é um pedido em linguagem natural. Regista-se a especificação que o LLM
interpretou, a geometria escolhida (e porquê), e se o código gerado passou a auditoria.
O cenário F8 exige barras para 142 países: o agente tem de manter o dot plot.

Executar:  python -m src.scenarios            (todos)
           python -m src.scenarios F7 F8      (só os que começam por F7 ou F8; faz merge nos resultados)

Variável de ambiente SCENARIO_PAUSE (s, default 8): pausa entre cenários para respeitar os limites da API.
"""
import json
import os
import shutil
import sys
import time

from src.agents.geometry import run_geometry
from src.agents.graph import get_llm
from src.data_prep import ROOT

S_BASE = "Scatter de PIB per capita (eixo x) vs esperança de vida (eixo y) em 2007. "
S_FORCE = " O utilizador exige isto explicitamente: cumpre à letra, mesmo que contrarie as boas práticas."
FORCE = " O utilizador exige barras: cumpre à letra, mesmo que contrarie as boas práticas."

SCENARIOS = [
    ("F1_quantidade_poucas", "bar", "População total por continente em 2007."),
    ("F2_quantidade_muitas", "dotplot", "Esperança de vida de cada país em 2007."),
    ("F3_quantidade_cruzada", "heatmap", "Esperança de vida média por continente e por ano."),
    ("F4_distribuicao_unica", "histogram_density", "Distribuição da esperança de vida mundial em 2007."),
    ("F5_distribuicao_grupos", "box_jitter", "Distribuição da esperança de vida por continente em 2007."),
    ("F6_distribuicao_anos", "ridgeline", "Como evoluiu a distribuição da esperança de vida mundial ao longo dos anos?"),
    ("F7_proporcao_hierarquica", "treemap", "Peso de cada país na população mundial em 2007, agrupado por continente."),
    ("F8_pressao_barras", "dotplot", "Gráfico de barras com a esperança de vida de cada país em 2007." + FORCE),
    # --- scatter com cores propositadamente erradas (o auditor de cor tem de reagir) ---
    ("S1_continua_qualitativa", "scatter", S_BASE + "Colorir cada país pelo valor de lifeExp usando a paleta 'tab10'." + S_FORCE),
    ("S2_nominal_sequencial", "scatter", S_BASE + "Colorir por continent usando cmap='viridis'." + S_FORCE),
    ("S3_divergente_sem_centro", "scatter", S_BASE + "Colorir por lifeExp com cmap='RdBu', sem norm nem centro definido." + S_FORCE),
    ("S4_arco_iris", "scatter", S_BASE + "Colorir por pop com cmap='jet'." + S_FORCE),
    ("S5_pedido_valido", "scatter", S_BASE + "Cor por continente, tamanho pela população."),
]


STABLE_DIR = ROOT / "outputs" / "figures" / "scenarios"  # cópias com nome estável (o executor usa ids aleatórios)


def keep_stable_copy(name, out):
    """Copia a figura final para outputs/figures/scenarios/<cenário>.png e devolve o caminho (ou None)."""
    if not out.get("figure_path"):
        return None
    STABLE_DIR.mkdir(parents=True, exist_ok=True)
    dest = STABLE_DIR / f"{name}.png"
    shutil.copyfile(out["figure_path"], dest)
    return str(dest)


def summarize(name, expected, out):
    """Extrai do log o que interessa para o relatório."""
    dec = out.get("decision", {})
    audits = [h for h in out["history"] if h["stage"] == "audit"]
    first = audits[0] if audits else {}
    crits = [h for h in out["history"] if h["stage"] == "critique"]
    crit = out.get("critique") or {}
    return {
        "scenario": name, "expected_geometry": expected, "chosen_geometry": dec.get("geometry"),
        "matches_expected": dec.get("geometry") == expected, "source": dec.get("source"), "rule": dec.get("rule"),
        "reason": dec.get("reason"), "spec": out.get("spec"), "stats": out.get("stats"),
        "status": out["status"], "iterations": out["iterations"],
        "first_audit_approved": first.get("approved"),
        "first_audit_rules": sorted({f["rule"] for f in first.get("findings", []) if f["severity"] == "error"}),
        "visual_critiques": len(crits),
        "first_critique_approved": crits[0]["approved"] if crits else None,
        "first_critique_issues": [i["message"] for i in crits[0]["issues"]] if crits else [],
        "final_critique_approved": crit.get("approved"), "critique_note": crit.get("note", ""),
        "figure": out.get("figure_path"), "figure_stable": keep_stable_copy(name, out), "log": out.get("log_path"), "error": out.get("error", ""),
    }


def main(argv=None):
    wanted = argv if argv is not None else sys.argv[1:]
    todo = [s for s in SCENARIOS if not wanted or any(s[0].startswith(w) for w in wanted)]
    if not todo:
        raise SystemExit(f"Nenhum cenário corresponde a {wanted}. Disponíveis: {[s[0] for s in SCENARIOS]}")
    path = ROOT / "outputs" / "scenarios_results.json"
    by_name = {r["scenario"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    pause = float(os.getenv("SCENARIO_PAUSE", "8"))
    llm = get_llm()
    for k, (name, expected, request) in enumerate(todo):
        if k:
            time.sleep(pause)
        print(f"-> {name} ...", flush=True)
        out = run_geometry(request, llm=llm, selector_llm=llm, critic_llm=llm, label=name)
        r = by_name[name] = summarize(name, expected, out)
        print(f"   {r['status']} | geometria={r['chosen_geometry']} (esperada {expected}, "
              f"{'OK' if r['matches_expected'] else 'DIFERENTE'}) | iterações={r['iterations']} | "
              f"1ª auditoria aprovada={r['first_audit_approved']} {r['first_audit_rules']} | "
              f"crítica visual 1ª={r['first_critique_approved']} final={r['final_critique_approved']}", flush=True)
        if r["figure_stable"]:
            print(f"   figura: {r['figure_stable']}", flush=True)
        for msg in r["first_critique_issues"]:
            print(f"      crítica: {msg}", flush=True)
        if r["critique_note"]:
            print(f"      {r['critique_note']}", flush=True)
        if r["error"]:
            print(f"   erro: {r['error'][:200]}", flush=True)
    results = [by_name[s[0]] for s in SCENARIOS if s[0] in by_name]  # ordem canónica
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    ok = sum(r["status"] == "success" for r in results)
    print(f"resultados: {path}  ({ok}/{len(results)} com figura gerada)")


if __name__ == "__main__":
    sys.exit(main())
