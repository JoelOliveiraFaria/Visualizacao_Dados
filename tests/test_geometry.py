"""Testes da especificação, seleção de geometria, auditoria e grafo com LLM falso: sem rede, sem custos."""
from types import SimpleNamespace

import pytest

from src.data_prep import load_profile
from src.agents.parser import ChartSpec, normalize_spec, validate_spec
from src.agents.selector import GeometryChoice, choose_geometry
from src.agents.analyst import analyze_data
from src.agents.auditor import audit_geometry
from src.agents.graph import build_pipeline, route_after_parse, run_pipeline

PROFILE = load_profile()

HEAD = '''import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("data/gapminder_clean.csv"); d = df[df.year == 2007].sort_values("lifeExp")
fig, ax = plt.subplots()
'''
TAIL = 'ax.set(title="t", xlabel="x")\nplt.savefig(OUTPUT_PATH)\n'
DOTPLOT = HEAD + 'ax.hlines(range(len(d)), d.lifeExp.min(), d.lifeExp, color="lightgray")\n' \
                 'ax.scatter(d.lifeExp, range(len(d)), color="gray")\n' + TAIL
BARS = HEAD + 'ax.barh(d.country.astype(str), d.lifeExp)\n' + TAIL
HEATMAP = HEAD + 'ax.imshow([[1, 2], [3, 4]], cmap="viridis")\n' + TAIL
HIST = HEAD + 'ax.hist(d.lifeExp, density=True)\n' + TAIL
BOX = HEAD + 'ax.boxplot(d.lifeExp)\nax.scatter([1] * len(d), d.lifeExp)\n' + TAIL
VIOLIN = HEAD + 'ax.violinplot(d.lifeExp)\n' + TAIL
RIDGE = HEAD + 'from scipy.stats import gaussian_kde\nax.fill_between([0, 1], [0, 1])\nk = gaussian_kde(d.lifeExp)\n' + TAIL
TREEMAP = HEAD + 'from matplotlib.patches import Rectangle\nax.add_patch(Rectangle((0, 0), 1, 1))\n' + TAIL
PIE = HEAD + 'ax.pie(d.pop)\n' + TAIL
BAD_RUNTIME = DOTPLOT.replace("d.lifeExp.min()", "d.nao_existe.min()")

SPEC_COUNTRY = {"goal": "quantity", "value": "lifeExp", "categories": ["country"], "year": 2007}


class FakeLLM:
    """Devolve código por ordem; regista prompts; suporta saída estruturada (ChartSpec)."""
    def __init__(self, *codes, spec=None):
        self.codes, self.prompts, self.spec = list(codes), [], spec

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        code = self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]
        return SimpleNamespace(content=f"```python\n{code}```")

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, _prompt):
                if outer.spec is None:
                    raise ValueError("sem spec")
                return schema(**outer.spec)
        return _S()


class FakeSelector:
    """Seletor LLM falso: devolve sempre a geometria dada (ou lança erro)."""
    def __init__(self, geometry=None, error=None):
        self.geometry, self.error = geometry, error

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, _prompt):
                if outer.error:
                    raise outer.error
                return GeometryChoice(geometry=outer.geometry, justification="porque sim")
        return _S()


def _stats(spec):
    return analyze_data(normalize_spec(spec))


def _geo(**spec):
    s = normalize_spec(spec)
    return choose_geometry(s, analyze_data(s))["geometry"]


# ---------------------------------------------------------------------------
# Seleção por cardinalidade: o requisito central: volume e cardinalidade
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec, expected", [
    # quantidades
    (dict(goal="quantity", value="pop", categories=["continent"]), "bar"),              # 5 categorias
    (dict(goal="quantity", value="lifeExp", categories=["country"]), "dotplot"),        # 142 categorias
    (dict(goal="quantity", value="lifeExp", categories=["continent", "year"]), "heatmap"),  # 5x12
    # distribuições
    (dict(goal="distribution", value="lifeExp"), "histogram_density"),
    (dict(goal="distribution", value="lifeExp", categories=["continent"]), "box_jitter"),  # Oceânia n=2
    (dict(goal="distribution", value="lifeExp", categories=["year"]), "ridgeline"),     # 12 grupos
    (dict(goal="distribution", value="lifeExp", categories=["country"]), "heatmap"),    # 142 grupos
    # proporções
    (dict(goal="proportion", value="pop", categories=["continent"]), "bar"),
    (dict(goal="proportion", value="pop", categories=["country"]), "treemap"),
    (dict(goal="proportion", value="pop", categories=["continent", "country"]), "treemap"),  # hierarquia
    (dict(goal="proportion", value="pop", categories=["continent", "year"]), "heatmap"),     # 60 células
])
def test_geometry_follows_cardinality(spec, expected):
    assert _geo(**spec) == expected


def test_same_question_changes_geometry_with_cardinality():
    """Mesma pergunta (quantidade por categoria): 5 categorias -> barras; 142 -> dot plot."""
    few = _geo(goal="quantity", value="lifeExp", categories=["continent"])
    many = _geo(goal="quantity", value="lifeExp", categories=["country"])
    assert (few, many) == ("bar", "dotplot")


def test_stats_measure_cardinality_and_nesting():
    st = _stats(dict(goal="proportion", value="pop", categories=["continent", "country"]))
    assert st["categories"] == {"continent": 5, "country": 142}
    assert st["n_cells"] == 710 and st["nested"] is True and st["n_rows"] == 142
    assert _stats(dict(goal="quantity", value="pop", categories=["continent", "year"]))["nested"] is False


def test_violin_when_groups_large_and_mosaic_when_crossed_small():
    """Casos sem dados reais equivalentes: regras testadas com medições sintéticas."""
    spec = normalize_spec(dict(goal="distribution", value="lifeExp", categories=["continent"]))
    st = {"categories": {"continent": 4}, "n_cells": 4, "nested": False, "min_n_per_group": 30}
    assert choose_geometry(spec, st)["geometry"] == "violin"
    spec = normalize_spec(dict(goal="proportion", value="pop", categories=["continent", "year"]))
    st = {"categories": {"continent": 4, "year": 3}, "n_cells": 12, "nested": False}
    assert choose_geometry(spec, st)["geometry"] == "mosaic"


def test_decision_has_allowed_alternatives_and_reason():
    s = normalize_spec(SPEC_COUNTRY)
    dec = choose_geometry(s, analyze_data(s))
    assert dec["geometry"] in dec["allowed"] and dec["rule"] == "Q2" and "142" in dec["reason"]


# ---------------------------------------------------------------------------
# Validação da especificação
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", [
    dict(goal="quantity", value="continent", categories=["country"]),        # value não quantitativo
    dict(goal="quantity", value="pop", categories=["lifeExp"]),              # categoria quantitativa
    dict(goal="quantity", value="pop", categories=[]),                       # quantidade sem categoria
    dict(goal="distribution", value="pop", categories=["continent", "year"]),  # 2 categorias
    dict(goal="quantity", value="pop", categories=["country"], year=1800),   # ano inválido
    dict(goal="mapa", value="pop", categories=["country"]),                  # goal desconhecido
])
def test_invalid_specs_are_rejected(spec):
    assert validate_spec(normalize_spec(spec), PROFILE)


def test_normalize_year_default_and_year_as_category():
    assert normalize_spec(dict(goal="quantity", value="pop", categories=["country"]))["year"] == 2007
    assert normalize_spec(dict(goal="quantity", value="pop", categories=["year"], year=1952))["year"] is None


# ---------------------------------------------------------------------------
# Auditoria de geometria (AST)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("geometry, code", [
    ("bar", BARS), ("dotplot", DOTPLOT), ("heatmap", HEATMAP), ("histogram_density", HIST),
    ("box_jitter", BOX), ("violin", VIOLIN), ("ridgeline", RIDGE), ("treemap", TREEMAP),
])
def test_audit_accepts_matching_geometry(geometry, code):
    assert audit_geometry(code, geometry).approved


def test_audit_rejects_bars_when_dotplot_chosen():
    r = audit_geometry(BARS, "dotplot")
    assert not r.approved
    rules = {f.rule for f in r.findings}
    assert {"G1", "G2"} <= rules          # falta o scatter E usou barras


def test_audit_rejects_pie_and_3d_and_syntax_errors():
    assert any(f.rule == "G3" for f in audit_geometry(PIE, "bar").findings)
    assert any(f.rule == "G3" for f in audit_geometry(BARS.replace("plt.subplots()", 'plt.subplots(subplot_kw={"projection": "3d"})'), "bar").findings)
    assert audit_geometry("def (:", "bar").findings[0].rule == "G0"


# ---------------------------------------------------------------------------
# O grafo completo
# ---------------------------------------------------------------------------
def test_graph_valid_first_try_records_decision():
    out = run_pipeline("esperança de vida por país", SPEC_COUNTRY, FakeLLM(DOTPLOT), label="g_ok")
    assert out["status"] == "success" and out["iterations"] == 1 and out["figure_path"]
    assert out["decision"]["geometry"] == "dotplot" and out["stats"]["categories"] == {"country": 142}


def test_prompt_contains_chosen_geometry():
    llm = FakeLLM(DOTPLOT)
    run_pipeline("x", SPEC_COUNTRY, llm, label="g_prompt")
    assert "GEOMETRIA OBRIGATÓRIA: dotplot" in llm.prompts[0] and "year == 2007" in llm.prompts[0]


def test_audit_forces_rewrite_when_code_ignores_geometry():
    """O LLM insiste em barras para 142 países: o auditor rejeita e o feedback chega ao gerador."""
    llm = FakeLLM(BARS, DOTPLOT)
    out = run_pipeline("x", SPEC_COUNTRY, llm, label="g_rewrite")
    assert out["status"] == "success" and out["iterations"] == 2
    assert "G2" in llm.prompts[1] and out["history"][1]["approved"] is False


def test_runtime_error_forces_rewrite():
    llm = FakeLLM(BAD_RUNTIME, DOTPLOT)
    out = run_pipeline("x", SPEC_COUNTRY, llm, label="g_run")
    assert out["status"] == "success" and out["iterations"] == 2 and "AttributeError" in llm.prompts[1]


def test_gives_up_at_limit():
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(BARS), max_iterations=2, label="g_giveup")
    assert out["status"] == "failed" and out["iterations"] == 2 and "Desistiu" in out["error"]


def test_invalid_spec_ends_before_generating():
    llm = FakeLLM(DOTPLOT)
    out = run_pipeline("x", dict(goal="quantity", value="continent", categories=["country"]), llm, label="g_inv")
    assert out["status"] == "failed" and "inválida" in out["error"] and llm.prompts == []


def test_parse_node_builds_spec_from_request():
    llm = FakeLLM(DOTPLOT, spec=dict(goal="quantity", value="lifeExp", categories=["country"]))
    out = run_pipeline("esperança de vida por país", None, llm, label="g_parse")
    assert out["status"] == "success" and out["spec"]["year"] == 2007


def test_parse_failure_ends_cleanly():
    out = run_pipeline("x", None, FakeLLM(DOTPLOT, spec=None), label="g_parsefail")
    assert out["status"] == "failed" and "interpretar" in out["error"]


def test_llm_failure_ends_cleanly(monkeypatch):
    class Boom:
        def invoke(self, _): raise ConnectionError("sem rede")
    import tenacity
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda s: None)
    out = run_pipeline("x", SPEC_COUNTRY, Boom(), label="g_boom")
    assert out["status"] == "failed" and "Falha do LLM" in out["error"]


# ---------------------------------------------------------------------------
# Seletor LLM com guarda-corpos
# ---------------------------------------------------------------------------
def test_selector_llm_may_choose_among_allowed():
    spec = dict(goal="quantity", value="pop", categories=["continent"])  # regras: bar; permitidas: bar, dotplot
    out = run_pipeline("x", spec, FakeLLM(DOTPLOT), selector_llm=FakeSelector("dotplot"), label="g_sel")
    assert out["decision"]["geometry"] == "dotplot" and out["decision"]["source"] == "llm"
    assert out["decision"]["reason"] == "porque sim"


def test_selector_llm_cannot_override_disallowed():
    """Com 142 categorias só o dot plot é permitido: 'bar' proposto pelo LLM é ignorado."""
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), selector_llm=FakeSelector("bar"), label="g_guard")
    assert out["decision"]["geometry"] == "dotplot" and out["decision"]["source"] == "rules"
    assert "não permitida" in out["decision"]["note"]


def test_selector_failure_falls_back_to_rules():
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), selector_llm=FakeSelector(error=TimeoutError("x")), label="g_selfail")
    assert out["status"] == "success" and out["decision"]["source"] == "rules" and "indisponível" in out["decision"]["note"]


# ---------------------------------------------------------------------------
# Estrutura
# ---------------------------------------------------------------------------
def test_routing_after_parse():
    assert route_after_parse({"status": "failed"}) == "end"
    assert route_after_parse({"status": "running"}) == "analyze"


def test_graph_compiles_with_nodes():
    names = set(build_pipeline(FakeLLM(DOTPLOT)).get_graph().nodes)
    assert {"parse", "analyze", "select", "generate", "audit", "execute", "give_up"} <= names


# ---------------------------------------------------------------------------
# Ano: só existem anos de 5 em 5; --year manda sobre o interpretado
# ---------------------------------------------------------------------------
def test_year_without_data_is_rejected_with_available_years():
    """2005 está no intervalo 1952-2007 mas não tem dados: erro claro, não NaN."""
    problems = validate_spec(normalize_spec({**SPEC_COUNTRY, "year": 2005}), PROFILE)
    assert problems and "2005" in problems[0] and "2007" in problems[0]


def test_invalid_year_ends_before_generating():
    llm = FakeLLM(DOTPLOT)
    out = run_pipeline("x", SPEC_COUNTRY, llm, year=2005, label="g_year")
    assert out["status"] == "failed" and "ano sem dados" in out["error"] and llm.prompts == []


def test_year_override_replaces_spec_year():
    llm = FakeLLM(DOTPLOT)
    out = run_pipeline("x", SPEC_COUNTRY, llm, year=2002, label="g_year2")
    assert out["status"] == "success" and out["spec"]["year"] == 2002 and "year == 2002" in llm.prompts[0]


# ---------------------------------------------------------------------------
# Helper do treemap (o LLM usa-o; a API tem de ser inequívoca)
# ---------------------------------------------------------------------------
def test_treemap_layout_areas_proportional_and_tiles_rectangle():
    import pandas as pd
    from src.plots import treemap_layout
    for sizes in ({"a": 6, "b": 3, "c": 1}, pd.Series({"a": 6, "b": 3, "c": 1})):  # dict ou Series
        r = treemap_layout(sizes, 0, 0, 100, 50)
        assert set(r) == {"a", "b", "c"} and all(len(v) == 4 for v in r.values())   # tuplos (x, y, w, h)
        areas = {k: w * h for k, (_, _, w, h) in r.items()}
        assert sum(areas.values()) == pytest.approx(5000)                           # preenche o retângulo
        assert areas["a"] / areas["c"] == pytest.approx(6)                          # área ∝ valor


def test_treemap_guide_shows_the_real_api():
    from src.agents.generator import GEOMETRY_GUIDE
    g = GEOMETRY_GUIDE["treemap"]
    assert "treemap_layout" in g and "TUPLOS" in g and "NÃO usar a biblioteca" in g


# ---------------------------------------------------------------------------
# Crítica visual: um LLM com visão olha para o PNG e devolve defeitos
# ---------------------------------------------------------------------------
from src.agents.critic import VisualIssue, VisualVerdict, encode_figure  # noqa: E402
from src.agents.graph import route_after_critique, route_after_execute_visual  # noqa: E402


class FakeCritic:
    """Crítico falso: devolve veredictos por ordem (o último repete-se); regista as mensagens que recebe."""
    def __init__(self, *verdicts, error=None):
        self.verdicts, self.messages, self.error = list(verdicts), [], error

    def with_structured_output(self, schema):
        assert schema is VisualVerdict
        outer = self

        class _S:
            def invoke(self, messages):
                outer.messages.append(messages[0])
                if outer.error:
                    raise outer.error
                v = outer.verdicts.pop(0) if len(outer.verdicts) > 1 else outer.verdicts[0]
                return VisualVerdict(issues=[VisualIssue(**i) for i in v])
        return _S()


OVERLAP = [{"severity": "error", "message": "rótulos de Syria e Sri Lanka sobrepostos", "suggestion": "reduzir a fonte"}]
MINOR = [{"severity": "warning", "message": "margem vazia em cima"}]


def test_encode_figure_downsizes_large_images(tmp_path):
    import base64, io
    from PIL import Image
    p = tmp_path / "big.png"
    Image.new("RGB", (1400, 4000), "white").save(p)
    im = Image.open(io.BytesIO(base64.b64decode(encode_figure(str(p)))))
    assert max(im.size) == 1600 and im.size[0] < im.size[1]        # reduzida, proporção mantida


def test_critic_approves_clean_figure_and_receives_the_image():
    critic = FakeCritic([])
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), critic_llm=critic, label="g_crit_ok")
    assert out["status"] == "success" and out["iterations"] == 1 and out["critique"]["approved"] is True
    parts = critic.messages[0].content                              # texto + imagem
    assert parts[0]["type"] == "text" and "dotplot" in parts[0]["text"]
    assert parts[1]["type"] == "image_url" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_visual_error_forces_rewrite_with_feedback():
    """O crítico vê sobreposição de rótulos: o feedback chega ao gerador, que reescreve."""
    llm = FakeLLM(DOTPLOT, DOTPLOT)
    out = run_pipeline("x", SPEC_COUNTRY, llm, critic_llm=FakeCritic(OVERLAP, []), label="g_crit_rw")
    assert out["status"] == "success" and out["iterations"] == 2 and out["critique"]["approved"] is True
    assert "[VISUAL/error]" in llm.prompts[1] and "Syria" in llm.prompts[1] and "reduzir a fonte" in llm.prompts[1]
    stages = [h["stage"] for h in out["history"]]
    assert stages.count("critique") == 2 and out["history"][-1]["approved"] is True


def test_warnings_alone_do_not_block():
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), critic_llm=FakeCritic(MINOR), label="g_crit_warn")
    assert out["iterations"] == 1 and out["critique"]["approved"] is True and len(out["critique"]["issues"]) == 1


def test_persistent_visual_errors_accept_figure_at_limit():
    """No limite de iterações a figura (válida) é aceite e os problemas ficam registados, sem falhar."""
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), critic_llm=FakeCritic(OVERLAP), max_iterations=2,
                       label="g_crit_lim")
    assert out["status"] == "success" and out["iterations"] == 2 and out["figure_path"]
    assert out["critique"]["approved"] is False and out["critique"]["issues"][0]["severity"] == "error"


def test_critic_failure_never_blocks_the_figure():
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), critic_llm=FakeCritic(error=ValueError("saída inválida")),
                       label="g_crit_fail")
    assert out["status"] == "success" and out["iterations"] == 1
    assert out["critique"]["approved"] is True and "indisponível" in out["critique"]["note"]


def test_critic_network_error_is_retried(monkeypatch):
    import tenacity
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda s: None)
    critic = FakeCritic(error=ConnectionError("sem rede"))
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), critic_llm=critic, label="g_crit_net")
    assert len(critic.messages) == 3 and out["status"] == "success" and "indisponível" in out["critique"]["note"]


def test_no_critic_means_no_critique_node():
    assert "critique" not in set(build_pipeline(FakeLLM(DOTPLOT)).get_graph().nodes)
    assert "critique" in set(build_pipeline(FakeLLM(DOTPLOT), critic_llm=FakeCritic([])).get_graph().nodes)
    out = run_pipeline("x", SPEC_COUNTRY, FakeLLM(DOTPLOT), label="g_nocrit")
    assert out["status"] == "success" and "critique" not in out


def test_routing_with_critic():
    assert route_after_execute_visual({"status": "success"}) == "critique"
    assert route_after_execute_visual({"status": "running", "iterations": 4, "max_iterations": 4}) == "give_up"
    assert route_after_execute_visual({"status": "running", "iterations": 1, "max_iterations": 4}) == "generate"
    bad = {"critique": {"approved": False}, "iterations": 1, "max_iterations": 3}
    assert route_after_critique(bad) == "generate" and route_after_critique({**bad, "iterations": 3}) == "end"
    assert route_after_critique({**bad, "critique": {"approved": True}}) == "end"


# ---------------------------------------------------------------------------
# label_if_fits: rótulos só quando cabem (corrige a sobreposição apanhada pelo crítico visual)
# ---------------------------------------------------------------------------
def _axes(w_in=6, h_in=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    return fig, ax


def test_label_if_fits_writes_when_it_fits_and_skips_when_not():
    from src.plots import label_if_fits
    fig, ax = _axes()
    assert label_if_fits(ax, "India", 0, 0, 50, 30) is True                      # cabe
    n = len(ax.texts)
    assert label_if_fits(ax, "Congo, Dem. Rep.", 60, 0, 6, 30) is False          # largo demais: nome longo
    assert label_if_fits(ax, "India", 60, 40, 50, 1) is False                    # baixo demais
    assert len(ax.texts) == n                                                    # o que não cabe não fica no gráfico


def test_label_if_fits_depends_on_figure_size():
    """Mesmo retângulo em dados: cabe numa figura grande, não numa pequena (mede píxeis reais)."""
    from src.plots import label_if_fits
    _, big = _axes(14, 8)
    _, small = _axes(2, 1.5)
    assert label_if_fits(big, "Philippines", 0, 0, 14, 10) is True
    assert label_if_fits(small, "Philippines", 0, 0, 14, 10) is False


def test_treemap_guide_requires_label_helper():
    from src.agents.generator import GEOMETRY_GUIDE
    g = GEOMETRY_GUIDE["treemap"]
    assert "label_if_fits" in g and "contorno do continente" in g


def test_contrast_color_and_prompt_rules():
    from src.agents.critic import CRITIC_PROMPT
    from src.agents.generator import GEOMETRY_GUIDE
    from src.palettes import QUALITATIVE
    from src.plots import contrast_color
    assert contrast_color(QUALITATIVE["Africa"]) == "black"      # amarelo/laranja: texto escuro
    assert contrast_color(QUALITATIVE["Europe"]) == "white"      # azul escuro: texto claro
    assert "contrast_color" in GEOMETRY_GUIDE["treemap"]
    assert "OMITIDOS de propósito" in CRITIC_PROMPT and "contraste" in CRITIC_PROMPT   # crítico não penaliza omissões
