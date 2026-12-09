"""Testes da cadeia de prompts (descriptor): validador, template e ciclo de reescrita. Sem rede."""
import numpy as np
import pandas as pd
import pytest
import tenacity

from src.agents.describer import (Annotation, ChartText, MAX_TITLE, TrendFinding, TrendFindings, check_text,
                                  describe_chart, extract_numbers, flatten_stats, template_text)
from src.agents.trends import association_stats, trend_stats

YEARS = list(range(1952, 2008, 5))


def _df(**series):
    """Uma série por argumento: nome -> lista de 12 valores de lifeExp."""
    return pd.concat([pd.DataFrame({"continent": k, "year": YEARS, "lifeExp": v}) for k, v in series.items()])


UP = [50 + 0.5 * (y - 1952) for y in YEARS]      # +5,0 por década, +27,5 no total
DOWN = [80 - 0.5 * (y - 1952) for y in YEARS]
STATS = trend_stats(_df(A=UP, B=DOWN), "lifeExp", "continent")

GOOD = ChartText(title="Esperança de vida: A subiu 27,5 anos entre 1952 e 2007",
                 subtitle="Declive por década: A +5,0 anos; B −5,0 anos",
                 caption="Fonte: Gapminder; mediana anual por continente (IC a 95 %).",
                 x_label="Ano", y_label="Esperança de vida (anos)")


def _with(**kw):
    return GOOD.model_copy(update=kw)


# ---------------------------------------------------------------------------
# Validador
# ---------------------------------------------------------------------------
def test_good_text_passes():
    assert check_text(GOOD, STATS) == []


def test_invented_number_is_rejected():
    errs = check_text(_with(title="Esperança de vida: A subiu 31,2 anos entre 1952 e 2007"), STATS)
    assert any("31,2" in e for e in errs)


def test_rounding_tolerance():
    assert check_text(_with(title="Esperança de vida: A subiu 27 anos entre 1952 e 2007"), STATS) == []  # 27,5 arredonda
    assert any("27,3" in e for e in check_text(_with(title="Esperança de vida: A subiu 27,3 anos"), STATS))


def test_constants_and_log_tokens_are_not_measurements():
    ok = _with(caption="Fonte: Gapminder; IC a 95 %, p < 0,05, escala log10.")
    assert check_text(ok, STATS) == []


def test_causal_language_is_rejected():
    errs = check_text(_with(title="Esperança de vida subiu 27,5 anos devido à riqueza"), STATS)
    assert any("causal" in e for e in errs)
    assert check_text(_with(caption="Fonte: Gapminder. Não implica causalidade."), STATS) == []  # 'causalidade' não conta


def test_direction_must_match_statistics():
    only_down = trend_stats(_df(B=DOWN), "lifeExp", "continent")
    errs = check_text(_with(title="Esperança de vida subiu 27,5 anos entre 1952 e 2007",
                            subtitle="Declive por década: B −5,0 anos"), only_down)
    assert any("subida" in e for e in errs)
    # 'queda' é aceite se a série cai
    assert not any("descida" in e for e in check_text(_with(title="Esperança de vida desceu 27,5 anos", subtitle="B −5,0 anos"), only_down))


def test_non_significant_trend_cannot_claim_direction():
    flat = trend_stats(_df(A=[60.0] * 12), "lifeExp", "continent")
    errs = check_text(ChartText(title="Esperança de vida aumentou entre 1952 e 2007", subtitle="", caption="",
                                y_label="anos"), flat)
    assert any("subida" in e for e in errs)


def test_unit_required():
    no_unit = _with(title="A subiu 27,5 entre 1952 e 2007", subtitle="Declive por década: A +5,0", y_label="Esperança de vida")
    assert any("unidade" in e for e in check_text(no_unit, STATS))
    assert not any("unidade" in e for e in check_text(_with(y_label="Esperança de vida (anos)"), STATS))


def test_title_length_limit():
    errs = check_text(_with(title="Esperança de vida " + "muito " * 20 + "anos"), STATS)
    assert any(f"máximo {MAX_TITLE}" in e for e in errs)


def test_annotation_year_range():
    ok = _with(annotations=[Annotation(label="Maior queda: A", year=1977)])
    bad = _with(annotations=[Annotation(label="Maior queda: A", year=1900)])
    assert not any("annotation" in e for e in check_text(ok, STATS))
    assert any("fora do intervalo" in e for e in check_text(bad, STATS))


def test_association_sign_checked():
    x = np.arange(1, 51)
    neg = association_stats(pd.DataFrame({"x": x, "y": -x + 100.0}), "x", "y")
    t = ChartText(title="Associação positiva entre x e y (r = −1,00)", subtitle="", caption="")
    assert any("positivo" in e for e in check_text(t, neg))
    assert check_text(ChartText(title="Associação negativa entre x e y (r = −1,00)", subtitle="", caption=""), neg) == []


def test_extract_numbers_handles_years_decimals_and_thousands():
    got = [(r, v, d) for r, v, d in extract_numbers("1952–2007: 3,5 e 1 000 (log10, R²)")]
    assert [(v, d) for _, v, d in got] == [(1952.0, 0), (2007.0, 0), (3.5, 1), (1000.0, 0)]


def test_flatten_stats_keys():
    flat = flatten_stats(STATS, {"year": 2007})
    assert flat["A.slope_per_decade"] == 5.0 and flat["summary.n_up"] == 1 and flat["summary.n_down"] == 1
    assert flat["context.year"] == 2007 and "A.max_drop.drop" not in flat  # A nunca cai


# ---------------------------------------------------------------------------
# Template (fallback): tem de passar sempre no validador
# ---------------------------------------------------------------------------
def _real(kind):
    from src.data_prep import CLEAN
    d = pd.read_csv(CLEAN)
    return {"lifeExp_continent": lambda: (trend_stats(d, "lifeExp", "continent"), {}),
            "pop_continent": lambda: (trend_stats(d, "pop", "continent", agg="sum"), {}),
            "gdp_global": lambda: (trend_stats(d, "gdpPercap", None), {}),
            "lifeExp_country": lambda: (trend_stats(d, "lifeExp", "country"), {}),
            "assoc_2007": lambda: (association_stats(d[d.year == 2007], "gdpPercap", "lifeExp"), {"year": 2007}),
            "assoc_pop": lambda: (association_stats(d[d.year == 2007], "pop", "lifeExp"), {"year": 2007}),
            }[kind]()


@pytest.mark.parametrize("kind", ["lifeExp_continent", "pop_continent", "gdp_global", "lifeExp_country",
                                  "assoc_2007", "assoc_pop"])
def test_template_always_passes_validator_on_real_data(kind):
    stats, ctx = _real(kind)
    assert check_text(template_text(stats, ctx), stats, ctx) == []
    out = describe_chart(stats, ctx, llm=None)
    assert out["source"] == "template" and out["note"] == ""


def test_template_non_significant_says_no_clear_trend():
    flat = trend_stats(_df(A=[60.0] * 12), "lifeExp", "continent")
    t = template_text(flat)
    assert "sem tendência clara" in t.title and check_text(t, flat) == []


def test_template_association_non_significant():
    rng = np.random.default_rng(1)
    s = association_stats(pd.DataFrame({"x": np.arange(1.0, 31.0), "y": rng.normal(size=30)}), "x", "y")
    assert s["significant"] is False
    t = template_text(s)
    assert "sem associação significativa" in t.title and check_text(t, s) == []


# ---------------------------------------------------------------------------
# Cadeia completa com LLM falso
# ---------------------------------------------------------------------------
FINDINGS = TrendFindings(findings=[
    TrendFinding(statement="A sobe 5 anos por década", evidence_keys=["A.slope_per_decade"], strength="strong"),
    TrendFinding(statement="Prova inventada", evidence_keys=["Z.inventada"], strength="strong")])


class FakeLLM:
    """with_structured_output(schema).invoke(x): devolve achados ou textos pré-definidos e regista os prompts."""

    def __init__(self, texts, findings=FINDINGS, error=None):
        self.texts, self.findings, self.error = list(texts), findings, error
        self.write_prompts, self.extract_calls, self.calls = [], 0, 0

    def with_structured_output(self, schema):
        outer = self

        class _S:
            def invoke(self, x):
                outer.calls += 1
                if outer.error:
                    raise outer.error
                if schema is TrendFindings:
                    outer.extract_calls += 1
                    return outer.findings
                outer.write_prompts.append(str(x))
                return outer.texts.pop(0) if len(outer.texts) > 1 else outer.texts[0]
        return _S()


def test_llm_text_accepted_first_try():
    llm = FakeLLM([GOOD])
    out = describe_chart(STATS, {}, llm)
    assert out["source"] == "llm" and len(out["attempts"]) == 1 and out["text"]["title"] == GOOD.title
    assert llm.extract_calls == 1


def test_unsupported_evidence_is_flagged_and_not_sent_to_writer():
    llm = FakeLLM([GOOD])
    out = describe_chart(STATS, {}, llm)
    assert [f["supported"] for f in out["findings"]] == [True, False]
    assert "inventada" not in llm.write_prompts[0] and "A.slope_per_decade" in llm.write_prompts[0]


def test_rejected_text_is_rewritten_with_feedback():
    bad = _with(title="Esperança de vida: A subiu 31,2 anos entre 1952 e 2007")
    llm = FakeLLM([bad, GOOD])
    out = describe_chart(STATS, {}, llm)
    assert out["source"] == "llm" and [bool(a["errors"]) for a in out["attempts"]] == [True, False]
    assert "REJEITADO" in llm.write_prompts[1] and "31,2" in llm.write_prompts[1]
    assert "REJEITADO" not in llm.write_prompts[0]
    assert llm.extract_calls == 1  # o Elo 1 não repete nas reescritas


def test_always_bad_falls_back_to_template():
    bad = _with(title="A riqueza causa 99,9 anos de vida")
    llm = FakeLLM([bad])
    out = describe_chart(STATS, {}, llm, max_rewrites=2)
    assert out["source"] == "template" and len(out["attempts"]) == 3 and "template" in out["note"]
    assert check_text(ChartText(**out["text"]), STATS) == []


def test_llm_value_error_falls_back_without_retry():
    llm = FakeLLM([GOOD], error=ValueError("saída inválida"))
    out = describe_chart(STATS, {}, llm)
    assert out["source"] == "template" and "ValueError" in out["note"] and llm.calls == 1


def test_transient_error_is_retried_then_template(monkeypatch):
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda s: None)
    llm = FakeLLM([GOOD], error=ConnectionError("rede"))
    out = describe_chart(STATS, {}, llm)
    assert out["source"] == "template" and "ConnectionError" in out["note"] and llm.calls == 3


def test_context_is_citable():
    stats, ctx = _real("assoc_2007")
    t = _with_assoc(stats, ctx)
    assert check_text(t, stats, ctx) == []
    assert any("2007" in e for e in check_text(t, stats, {}))  # sem contexto, o ano não é citável


def _with_assoc(stats, ctx):
    return ChartText(title=f"PIB e esperança de vida ({ctx['year']}): r = {stats['pearson']:.2f}".replace(".", ","),
                     subtitle="", caption="", y_label="Esperança de vida (anos)")
