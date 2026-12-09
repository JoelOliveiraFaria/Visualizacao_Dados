"""Testes da Fase D: objetivo 'trend', geometrias de linhas e scatter_fit, nó `describe` e texto imposto ao código."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.agents.analyst import analyze_data
from src.agents.auditor import audit_geometry, audit_text, REQUIRED
from src.agents.describer import ChartText, TrendFinding, TrendFindings, make_describe_node, template_text
from src.agents.generator import GEOMETRY_GUIDE, build_user_prompt
from src.agents.graph import build_pipeline, run_pipeline
from src.agents.parser import normalize_spec, validate_spec
from src.agents.selector import GEOMETRIES, choose_geometry
from src.agents.trends import pick_highlights, slim_trend_stats, trend_for_spec, trend_stats
from src.data_prep import CLEAN, load_profile
from test_describer import FakeLLM as FakeDescriber
from test_geometry import FakeLLM

PROFILE = load_profile()
DF = pd.read_csv(CLEAN)
TREND = {"goal": "trend", "value": "lifeExp", "group": "continent"}
BY_COUNTRY = {"goal": "trend", "value": "lifeExp", "group": "country"}


def _decide(spec, **stats_override):
    s = normalize_spec(spec)
    stats = {**analyze_data(s), **stats_override}
    return choose_geometry(s, stats)


# ---------------------------------------------------------------------------
# Especificação
# ---------------------------------------------------------------------------
def test_normalize_trend_never_filters_a_year_and_derives_group():
    s = normalize_spec({**TREND, "year": 2002, "categories": ["country"]})
    assert s["year"] is None and s["categories"] == [] and s["group"] == "continent"   # o group dado manda
    assert normalize_spec({"goal": "trend", "value": "pop", "categories": ["continent"]})["group"] == "continent"
    assert normalize_spec({"goal": "trend", "value": "pop", "countries": ["China"]})["group"] == "country"
    assert normalize_spec({"goal": "trend", "value": "pop"})["group"] is None


def test_valid_trend_specs_pass():
    for spec in (TREND, BY_COUNTRY, {"goal": "trend", "value": "pop"},
                 {**BY_COUNTRY, "countries": ["China", "India"], "smoothing": "loess"}):
        assert validate_spec(normalize_spec(spec), PROFILE) == [], spec


@pytest.mark.parametrize("bad", [
    {**TREND, "group": "year"},                                   # grupo inválido
    {**BY_COUNTRY, "countries": ["Atlantis"]},                    # país inexistente
    {**TREND, "countries": ["China"]},                            # 'countries' exige group='country'
    {**BY_COUNTRY, "countries": ["China"] * 9},                   # demasiados realces
    {**TREND, "smoothing": "magia"},                              # suavização desconhecida
    {"goal": "trend", "value": "continent", "group": None},       # valor não quantitativo
])
def test_invalid_trend_specs_rejected(bad):
    assert validate_spec(normalize_spec(bad), PROFILE)


# ---------------------------------------------------------------------------
# Análise: estatísticas compactas
# ---------------------------------------------------------------------------
def test_analyze_trend_by_continent():
    st = analyze_data(normalize_spec(TREND))
    assert st["n_series"] == 5 and st["categories"] == {"continent": 5} and st["n_years"] == 12
    assert st["trend"]["summary"] == {"n_series": 5, "n_up": 5, "n_down": 0} and len(st["trend"]["series"]) == 5
    assert st["x"] == {"column": "year", "min": 1952, "max": 2007}


def test_analyze_trend_with_142_countries_stays_compact():
    st = analyze_data(normalize_spec(BY_COUNTRY))
    assert st["n_series"] == 142 and set(st["trend"]["series"]) == set(st["highlights"]) and len(st["highlights"]) <= 5
    assert st["trend"]["summary"]["n_series"] == 142          # as contagens descrevem TODAS as séries
    assert len(json.dumps(st)) < 6000                         # cabe no prompt


def test_explicit_highlights_are_used():
    st = analyze_data(normalize_spec({**BY_COUNTRY, "countries": ["China", "India"]}))
    assert st["highlights"] == ["China", "India"]


def test_analyze_global_trend_is_one_series():
    st = analyze_data(normalize_spec({"goal": "trend", "value": "pop"}))
    assert st["n_series"] == 1 and st["categories"] == {}


def test_relationship_stats_include_association():
    st = analyze_data(normalize_spec(dict(goal="relationship", value="lifeExp", x="gdpPercap", year=2007)))
    assert st["association"]["n"] == 142 and st["association"]["pearson"] == st["pearson"]


def test_pick_highlights_and_slim():
    full = trend_for_spec(DF, normalize_spec(BY_COUNTRY))
    hl = pick_highlights(full)
    assert len(hl) == len(set(hl)) and "Rwanda" in hl            # Ruanda: a maior queda
    slim = slim_trend_stats(full, hl)
    assert set(slim["series"]) == set(hl) and slim["summary"] == full["summary"]
    assert pick_highlights(full, ["China", "Atlantis"]) == ["China"]
    assert trend_stats(DF, "lifeExp", "continent")["summary"]["n_series"] == 5


# ---------------------------------------------------------------------------
# Seleção de geometria
# ---------------------------------------------------------------------------
def test_few_series_get_line_with_direct_labels():
    dec = _decide(TREND)
    assert dec["geometry"] == "line" and dec["rule"] == "T2" and dec["log_y"] is False


def test_user_highlights_get_line_highlight():
    dec = _decide({**BY_COUNTRY, "countries": ["China", "India"]})
    assert dec["geometry"] == "line_highlight" and dec["allowed"] == ["line_highlight"] and dec["rule"] == "T1"


def test_many_series_rules_by_cardinality():
    mid = _decide(TREND, n_series=12)
    assert mid["geometry"] == "line_highlight" and mid["rule"] == "T3"
    many = _decide(BY_COUNTRY)
    assert many["geometry"] == "heatmap" and many["rule"] == "T4" and "line_highlight" in many["allowed"]


def test_exponential_growth_flags_log_y():
    stats = analyze_data(normalize_spec(TREND))
    stats["trend"] = {**stats["trend"], "suggest_log_scale": True}
    dec = choose_geometry(normalize_spec(TREND), stats)
    assert dec["log_y"] is True and "logarítmica" in dec["reason"]


def test_strong_correlation_without_size_gets_scatter_fit():
    dec = _decide(dict(goal="relationship", value="lifeExp", x="gdpPercap", color="continent", year=2007))
    assert dec["geometry"] == "scatter_fit" and dec["rule"] == "R2" and dec["fit"] == "loess" and dec["log_x"] is True
    assert dec["allowed"] == ["scatter_fit", "scatter"] and "sequencial" not in dec["reason"] and "qualitativa" in dec["reason"]


def test_bubble_chart_or_weak_correlation_keeps_plain_scatter():
    assert _decide(dict(goal="relationship", value="lifeExp", x="gdpPercap", size="pop", year=2007))["geometry"] == "scatter"
    weak = _decide(dict(goal="relationship", value="lifeExp", x="pop", year=2007))   # r = 0,07
    assert weak["geometry"] == "scatter" and weak["rule"] == "R1"


def test_every_geometry_has_recipe_and_audit_rules():
    assert set(GEOMETRIES) <= set(GEOMETRY_GUIDE) and set(GEOMETRIES) <= set(REQUIRED)


# ---------------------------------------------------------------------------
# Auditoria de geometria e de texto
# ---------------------------------------------------------------------------
LINES = 'import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.plot([1952, 2007], [40, 80])\n'


def test_line_geometry_audit():
    assert audit_geometry(LINES, "line").approved and audit_geometry(LINES, "line_highlight").approved
    r = audit_geometry(LINES + "ax.bar([1], [2])\n", "line")
    assert not r.approved and "G2" in {f.rule for f in r.findings}
    assert not audit_geometry("ax.scatter([1], [2])\n", "line").approved          # falta o plot


def test_scatter_fit_needs_a_fit():
    plain = "ax.scatter([1, 2], [1, 2])\n"
    assert not audit_geometry(plain, "scatter_fit").approved
    assert audit_geometry(plain + "import numpy as np\nk = np.polyfit([1, 2], [1, 2], 1)\n", "scatter_fit").approved
    assert audit_geometry(plain + "from src.agents.trends import smooth\nsmooth([1, 2], [1, 2], 'loess')\n", "scatter_fit").approved


TEXT = {"text": ChartText(title="Titulo validado: 27,5 anos", subtitle="Sub", caption="Cap",
                          annotations=[{"label": "Nota 1", "year": 1977}]).model_dump()}


def test_audit_text_requires_exact_literals():
    ok = 'ax.set_title("Titulo validado: 27,5 anos")\nfig.text(0, 0, "Cap")\nt = "Sub"\nax.annotate("Nota 1", (1977, 1))\n'
    assert audit_text(ok, TEXT).approved
    r = audit_text(ok.replace("Titulo validado: 27,5 anos", "Titulo reescrito"), TEXT)
    assert not r.approved and r.findings[0].rule == "T1" and "título" in r.findings[0].message
    assert not audit_text(ok.replace('"Cap"', 'f"Cap{1}"'), TEXT).approved             # f-string não conta como literal
    assert not audit_text(ok.replace('"Nota 1"', '"Nota 2"'), TEXT).approved           # também as anotações
    assert audit_text("def f(:\n", TEXT).approved                                       # erro de sintaxe: outro auditor trata


# ---------------------------------------------------------------------------
# Nó describe e prompt do gerador
# ---------------------------------------------------------------------------
def _state(spec):
    s = normalize_spec(spec)
    return {"spec": s, "stats": analyze_data(s), "iterations": 0}


def _text_for(spec):
    s = normalize_spec(spec)
    return template_text(trend_for_spec(DF, s))


FINDINGS = TrendFindings(findings=[TrendFinding(statement="Africa sobe", evidence_keys=["Africa.slope_per_decade"],
                                                strength="strong")])


def test_describe_node_trend_uses_llm_text_when_valid():
    good = _text_for(TREND)
    out = make_describe_node(FakeDescriber([good], findings=FINDINGS))(_state(TREND))
    assert out["chart_text"]["source"] == "llm" and out["chart_text"]["text"]["title"] == good.title
    assert out["history"][0]["stage"] == "describe" and out["history"][0]["attempts"] == 1


def test_describe_node_falls_back_to_template_when_llm_fails():
    out = make_describe_node(FakeDescriber([], error=ValueError("x")))(_state(TREND))
    assert out["chart_text"]["source"] == "template" and out["chart_text"]["text"]["title"]


def test_describe_node_relationship_and_skips_other_goals():
    rel = dict(goal="relationship", value="lifeExp", x="gdpPercap", color="continent", year=2007)
    out = make_describe_node(FakeDescriber([], error=ValueError("x")))(_state(rel))
    assert "2007" in out["chart_text"]["text"]["title"] and "duplicação" in out["chart_text"]["text"]["title"]
    quantity = {"goal": "quantity", "value": "lifeExp", "categories": ["country"], "year": 2007}
    assert make_describe_node(FakeDescriber([], error=ValueError("x")))(_state(quantity)) == {}


def test_describe_node_with_142_countries_sends_only_highlights_to_the_llm():
    llm = FakeDescriber([_text_for(BY_COUNTRY)], findings=FINDINGS)
    out = make_describe_node(llm)(_state(BY_COUNTRY))
    assert len(llm.write_prompts[0]) < 15000                       # 142 séries completas passariam muito disto
    assert out["chart_text"]["text"]["title"] and "142" not in llm.write_prompts[0].split("Achados")[0][:200]


def test_prompt_imposes_text_and_geometry_params():
    st = _state(TREND)
    st.update(request="x", profile=PROFILE, decision=choose_geometry(st["spec"], st["stats"]),
              chart_text={"text": TEXT["text"], "source": "llm"})
    p = build_user_prompt(st)
    assert "TEXTO OBRIGATÓRIO" in p and 'TITLE = "Titulo validado: 27,5 anos"' in p and "ANNOTATION_1" in p
    assert "PARÂMETROS DA GEOMETRIA" in p and '"log_y": false' in p
    st.pop("chart_text")
    assert "TEXTO OBRIGATÓRIO" not in build_user_prompt(st)


# ---------------------------------------------------------------------------
# Grafo completo (o executor corre o código de verdade)
# ---------------------------------------------------------------------------
def _line_code(t: ChartText, with_text=True):
    body = ('import pandas as pd, matplotlib.pyplot as plt\ndf = pd.read_csv("data/gapminder_clean.csv")\n'
            'm = df.groupby(["year", "continent"])["lifeExp"].median().unstack()\nfig, ax = plt.subplots()\n'
            "for c in m:\n    ax.plot(m.index, m[c])\n")
    if with_text:
        body += f"ax.set_title({t.title!r}, loc='left')\nax.text(0, 1, {t.subtitle!r})\nfig.text(0, 0, {t.caption!r})\n"
        body += "".join(f"ax.annotate({a.label!r}, ({a.year}, 50))\n" for a in t.annotations)
    return body + 'ax.set(xlabel="Ano", ylabel="Esperança de vida (anos)")\nplt.savefig(OUTPUT_PATH)\n'


def test_graph_has_describe_node_only_with_a_describer():
    assert "describe" not in set(build_pipeline(FakeLLM(LINES)).get_graph().nodes)
    assert "describe" in set(build_pipeline(FakeLLM(LINES), describer_llm=FakeDescriber([])).get_graph().nodes)


def test_end_to_end_trend_with_validated_text():
    t = _text_for(TREND)
    llm = FakeLLM(_line_code(t))
    out = run_pipeline("evolução da esperança de vida por continente", TREND, llm,
                       describer_llm=FakeDescriber([t], findings=FINDINGS), label="t_line")
    assert out["status"] == "success" and out["iterations"] == 1
    assert out["decision"]["geometry"] == "line" and out["chart_text"]["source"] == "llm"
    assert t.title in out["code"] and "TEXTO OBRIGATÓRIO" in llm.prompts[0] and t.title in llm.prompts[0]
    assert Path(out["figure_path"]).exists()


def test_end_to_end_generator_that_rewrites_the_title_is_rejected_then_fixed():
    t = _text_for(TREND)
    llm = FakeLLM(_line_code(t, with_text=False), _line_code(t))
    out = run_pipeline("x", TREND, llm, describer_llm=FakeDescriber([], error=ValueError("x")), label="t_line_fix")
    assert out["status"] == "success" and out["iterations"] == 2 and out["chart_text"]["source"] == "template"
    audits = [h for h in out["history"] if h.get("stage") == "audit"]
    assert not audits[0]["approved"] and "T1" in {f["rule"] for f in audits[0]["findings"]} and audits[1]["approved"]
    assert "[T1/error]" in llm.prompts[1]                           # o gerador foi informado do que falhou


def test_end_to_end_without_describer_imposes_no_text():
    t = _text_for(TREND)
    out = run_pipeline("x", TREND, FakeLLM(_line_code(t, with_text=False)), label="t_line_plain")
    assert out["status"] == "success" and "chart_text" not in out
