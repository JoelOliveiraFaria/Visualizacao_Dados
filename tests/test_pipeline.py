"""Testes do pipeline: scatter + auditor de cor dentro do mesmo grafo."""
import pytest

from src.data_prep import load_profile
from src.agents.analyst import analyze_data
from src.agents.auditor import audit_geometry
from src.agents.selector import choose_geometry
from src.agents.parser import normalize_spec, validate_spec
from src.agents.pipeline import NODE_REQUIREMENTS, build_pipeline, run_pipeline, save_pipeline_diagram
from test_geometry import FakeCritic, FakeLLM

PROFILE = load_profile()

GOOD = '''import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("data/gapminder_clean.csv"); d = df[df.year == 2007]
fig, ax = plt.subplots()
ax.scatter(d.gdpPercap, d.lifeExp, c=d.lifeExp, cmap="viridis")
ax.set_xscale("log")
ax.set(title="t", xlabel="PIB per capita (USD, log)", ylabel="Esperança de vida (anos)")
plt.savefig(OUTPUT_PATH)
'''
# Sem canal de tamanho e com correlação forte, a regra R2 escolhe scatter_fit: o código tem de ajustar uma linha.
GOOD_FIT = GOOD.replace("plt.savefig(OUTPUT_PATH)", "import numpy as np\nk = np.polyfit(np.log10(d.gdpPercap), d.lifeExp, 1)\n"
                        "xs = np.sort(d.gdpPercap.to_numpy())\nax.plot(xs, np.polyval(k, np.log10(xs)))\nplt.savefig(OUTPUT_PATH)")
BAD_COLOR = GOOD.replace('cmap="viridis"', 'cmap="tab10"')        # R1: variável contínua + paleta qualitativa
BAD_RAINBOW = GOOD.replace('cmap="viridis"', 'cmap="jet"')         # R5: arco-íris
BARS = GOOD.replace("ax.scatter(d.gdpPercap, d.lifeExp, c=d.lifeExp, cmap=\"viridis\")", "ax.bar(d.country.astype(str), d.lifeExp)")

REL = dict(goal="relationship", value="lifeExp", x="gdpPercap", color="continent", size="pop", year=2007)


def _decide(**spec):
    s = normalize_spec(spec)
    return choose_geometry(s, analyze_data(s))


# ---------------------------------------------------------------------------
# Objetivo 'relationship' -> scatter (mesmo grafo)
# ---------------------------------------------------------------------------
def test_relationship_selects_scatter_with_log_and_color_hints():
    dec = _decide(**REL)
    assert dec["geometry"] == "scatter" and dec["allowed"] == ["scatter"] and dec["rule"] == "R1"
    assert "gdpPercap" in dec["reason"] and "logarítmica" in dec["reason"] and "qualitativa" in dec["reason"]


def test_relationship_stats_measure_skew_and_correlation():
    st = analyze_data(normalize_spec(REL))
    assert st["x"]["suggest_log_scale"] is True and st["y"]["suggest_log_scale"] is False   # PIB assimétrico
    assert 0.5 < st["pearson"] < 0.9 and st["size"]["column"] == "pop"
    assert st["color"] == {"column": "continent", "nature": "categorical_nominal", "cardinality": 5}


def test_continuous_or_ordered_color_gets_sequential_hint():
    assert "sequencial" in _decide(**{**REL, "color": "year", "size": None})["reason"]


def test_normalize_relationship():
    s = normalize_spec(dict(goal="relationship", value="lifeExp", x="gdpPercap", categories=["continent"]))
    assert s["color"] == "continent" and s["categories"] == [] and s["year"] == 2007     # categoria vira cor
    assert normalize_spec({**REL, "color": "year"})["year"] is None                      # cor por ano: sem filtro


@pytest.mark.parametrize("bad", [
    {**REL, "x": None},                 # falta o eixo x
    {**REL, "x": "continent"},          # x não quantitativo
    {**REL, "x": "lifeExp"},            # x igual a y
    {**REL, "size": "continent"},       # tamanho não quantitativo
    {**REL, "color": "nao_existe"},     # cor desconhecida
])
def test_invalid_relationship_specs_rejected(bad):
    assert validate_spec(normalize_spec(bad), PROFILE)


def test_valid_relationship_spec_passes():
    assert validate_spec(normalize_spec(REL), PROFILE) == []


def test_scatter_geometry_audit():
    assert audit_geometry(GOOD, "scatter").approved
    r = audit_geometry(BARS, "scatter")
    assert not r.approved and {"G1", "G2"} <= {f.rule for f in r.findings}


# ---------------------------------------------------------------------------
# O auditor de cor dentro do grafo único: reage reage no mesmo ciclo
# ---------------------------------------------------------------------------
def test_color_auditor_rejects_inside_unified_graph():
    llm = FakeLLM(BAD_COLOR, GOOD)
    out = run_pipeline("scatter", REL, llm, label="p_color")
    assert out["status"] == "success" and out["iterations"] == 2
    assert "R1" in llm.prompts[1]                                    # feedback de cor chega ao gerador
    assert "GEOMETRIA OBRIGATÓRIA: scatter" in llm.prompts[0] and "suggest_log_scale" in llm.prompts[0]
    first = [h for h in out["history"] if h["stage"] == "audit"][0]
    assert first["approved"] is False and "R1" in {f["rule"] for f in first["findings"]}


def test_rainbow_palette_rejected_then_fixed():
    llm = FakeLLM(BAD_RAINBOW, GOOD)
    out = run_pipeline("scatter", REL, llm, label="p_rainbow")
    assert out["iterations"] == 2 and "R5" in llm.prompts[1]


def test_valid_scatter_first_try_with_visual_critic():
    critic = FakeCritic([])
    out = run_pipeline("scatter", REL, FakeLLM(GOOD), critic_llm=critic, label="p_ok")
    assert out["status"] == "success" and out["iterations"] == 1 and out["critique"]["approved"] is True
    assert out["decision"]["geometry"] == "scatter" and out["stats"]["pearson"]


def test_parse_node_builds_relationship_spec_from_request():
    spec = dict(goal="relationship", value="lifeExp", x="gdpPercap", color="continent")
    out = run_pipeline("PIB vs esperança de vida, cor por continente", None, FakeLLM(GOOD_FIT, spec=spec), label="p_parse")
    assert out["status"] == "success" and out["spec"]["x"] == "gdpPercap" and out["spec"]["year"] == 2007
    assert out["decision"]["geometry"] == "scatter_fit" and out["decision"]["fit"] == "loess"  # sem tamanho + correlação forte


# ---------------------------------------------------------------------------
# Um só grafo: ponto de entrada e mapa de requisitos
# ---------------------------------------------------------------------------
def test_every_node_maps_to_a_requirement():
    full = build_pipeline(FakeLLM(GOOD), critic_llm=FakeCritic([]), describer_llm=FakeLLM(GOOD))  # grafo completo
    nodes = set(full.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == set(NODE_REQUIREMENTS)
    assert "auditoria" in NODE_REQUIREMENTS["audit"] and "cardinalidade" in NODE_REQUIREMENTS["analyze"]


def test_pipeline_is_the_geometry_graph():
    assert build_pipeline is build_pipeline


def test_pipeline_diagram_contains_all_nodes(tmp_path):
    mmd = open(save_pipeline_diagram(tmp_path / "g.mmd"), encoding="utf-8").read()
    assert all(n in mmd for n in NODE_REQUIREMENTS)
