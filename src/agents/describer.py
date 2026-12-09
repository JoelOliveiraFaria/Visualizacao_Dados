"""PAPEL: DESCRITOR (Parte II, Fase 1). Cadeia de prompts LangChain que escreve o texto da figura.

Os NÚMEROS vêm das estatísticas (trends.py); o TEXTO vem do LLM; um VALIDADOR determinístico garante
que o texto só cita números que existem nas estatísticas. Fluxo:

    estatísticas ─▶ [Elo 1] extrair achados ─▶ [Elo 2] redigir texto ─▶ [validador] ─┬─▶ texto aprovado (source="llm")
                      TrendFindings               ChartText                           │
                                                      ▲                               └─ erros ─▶ Elo 2 reescreve (máx. MAX_REWRITES)
                                                      └───────────── feedback ────────────┘
                                                                  esgotado / LLM em baixo ─▶ texto por template (source="template")

O texto por template é construído só a partir das estatísticas, passa no mesmo validador e garante que
a figura NUNCA fica sem título. Cada tentativa fica registada (evidência para o relatório).

Executar:  python -m src.agents.describer lifeExp --group continent            (tendência por continente)
           python -m src.agents.describer lifeExp --x gdpPercap --year 2007    (associação)   [--no-llm]
"""
from __future__ import annotations

import json
import re
from typing import Literal

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from src.agents.trends import MAX_PROMPT_SERIES, slim_trend_stats, trend_for_spec
from src.data_prep import CLEAN

# ---------------------------------------------------------------------------
# Limiares e vocabulário (constantes à vista: o relatório justifica cada um)
# ---------------------------------------------------------------------------
MAX_TITLE = 90        # caracteres: um título maior quebra em 2 linhas e deixa de se ler de relance
MAX_SUBTITLE = 170
MAX_CAPTION = 240
MAX_REWRITES = 2      # reescritas do Elo 2 depois da 1.ª tentativa (no total: 3 tentativas)
CONSTANT_NUMBERS = {95.0, 0.05, 0.01, 0.001}  # IC a 95 % e limiares de p: não afirmam nenhuma medição
P_KEYS = {"p", "kendall_p", "pearson_p", "spearman_p"}  # p-values: não são "números a citar"

LABELS = {"lifeExp": ("Esperança de vida", "anos"), "pop": ("População", "habitantes"),
          "gdpPercap": ("PIB per capita", "USD")}
UNITS = {"lifeExp": ("anos",), "pop": ("habitantes", "milhões", "milhares"), "gdpPercap": ("usd", "dólares", "$")}
GROUP_NAMES = {"continent": "continente", "country": "país"}
GROUP_PLURAL = {"continent": "continentes", "country": "países"}
AGG_NAMES = {"median": "mediana", "sum": "total", "mean": "média"}

# Linguagem causal: estas estatísticas descrevem associações e tendências, nunca causas.
CAUSAL = re.compile(r"\b(causa|causas|causou|causam|provoca|provocou|provocam|devido a|devido ao|devido à|"
                    r"leva a|levou a|resulta de|resultou de|por causa|graças a|faz com que)\b")
# Palavras que afirmam um sentido (subir / descer): têm de ser coerentes com o sinal das estatísticas.
POS_WORDS = re.compile(r"\b(aument\w*|subiu|subiram|subida|sobe|sobem|cresc\w*|positiv\w*)\b")
NEG_WORDS = re.compile(r"\b(diminu\w*|desceu|desceram|descida|desce|descem|caiu|caíram|cai|queda\w*|declín\w*|"
                       r"redu\w*|decresc\w*|negativ\w*)\b")
_NUM = re.compile(r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")


# ---------------------------------------------------------------------------
# Saídas estruturadas dos dois elos (pydantic)
# ---------------------------------------------------------------------------
class TrendFinding(BaseModel):
    """Um achado: uma frase e as estatísticas que a suportam."""
    statement: str = Field(description="frase curta, em português europeu")
    evidence_keys: list[str] = Field(description="chaves EXATAS das estatísticas que suportam a frase")
    strength: Literal["strong", "moderate", "weak", "none"] = Field(description="força da evidência")


class TrendFindings(BaseModel):
    """Saída do Elo 1."""
    findings: list[TrendFinding] = Field(default_factory=list)


class Annotation(BaseModel):
    """Nota sobre um ponto do gráfico (ex.: a maior queda). O valor em y é posto pelo código do gráfico."""
    label: str
    year: int | None = Field(default=None, description="ano a que a nota se refere (omitir se não for temporal)")


class ChartText(BaseModel):
    """Saída do Elo 2: todo o texto da figura."""
    title: str = Field(description=f"o achado principal, no máximo {MAX_TITLE} caracteres")
    subtitle: str = Field(description="os coeficientes (r, τ, declive) com unidades")
    caption: str = Field(description="fonte e método estatístico")
    annotations: list[Annotation] = Field(default_factory=list)
    x_label: str = ""
    y_label: str = Field(default="", description="rótulo do eixo y COM unidades")


# ---------------------------------------------------------------------------
# Estatísticas -> chaves planas (é por estas chaves que os achados citam as provas)
# ---------------------------------------------------------------------------
def flatten_stats(stats: dict, context: dict | None = None) -> dict:
    """Achata as estatísticas em {chave: valor}. Acrescenta contagens calculadas pelo código (summary.*)."""
    flat: dict = {}
    if "series" in stats:  # tendência temporal
        for name, s in stats["series"].items():
            for k, v in s.items():
                if k == "max_drop":
                    for kk, vv in (v or {}).items():
                        flat[f"{name}.max_drop.{kk}"] = vv
                else:
                    flat[f"{name}.{k}"] = v
        for k, v in _summary(stats).items():
            flat[f"summary.{k}"] = v
        flat["summary.suggest_log_scale"] = stats["suggest_log_scale"]
    else:  # associação
        flat.update(stats)
    for k, v in (context or {}).items():
        flat[f"context.{k}"] = v
    return flat


def _summary(stats: dict) -> dict:
    """Contagens sobre TODAS as séries (do `summary`, que sobrevive a cortar séries; ou calculadas aqui)."""
    if "summary" in stats:
        return stats["summary"]
    ser = list(stats["series"].values())
    return {"n_series": len(ser),
            "n_up": sum(1 for s in ser if s["direction"] == "up" and s["significant"]),
            "n_down": sum(1 for s in ser if s["direction"] == "down" and s["significant"])}


def _allowed_numbers(flat: dict) -> set:
    """Valores numéricos que o texto pode citar (em módulo). Populações grandes também em milhões."""
    out = set()
    for k, v in flat.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or k.split(".")[-1] in P_KEYS:
            continue
        out.add(abs(float(v)))
        if abs(v) >= 1e5:
            out.add(abs(float(v)) / 1e6)
    return out


# ---------------------------------------------------------------------------
# Validador determinístico
# ---------------------------------------------------------------------------
def extract_numbers(text: str) -> list[tuple[str, float, int]]:
    """Números escritos num texto: (texto original, valor, casas decimais). Ignora o sinal e 'log10'."""
    text = re.sub(r"log\d+", " ", text.lower())
    out = []
    for m in _NUM.finditer(text):
        raw = m.group(0)
        clean = raw.replace(" ", "").replace(" ", "")
        parts = re.split(r"[.,]", clean)
        out.append((raw, float(clean.replace(",", ".")), len(parts[1]) if len(parts) > 1 else 0))
    return out


def _supported(value: float, decimals: int, allowed: set) -> bool:
    """O número escrito corresponde a uma estatística, dentro do arredondamento?"""
    if any(abs(value - c) < 1e-9 for c in CONSTANT_NUMBERS):
        return True
    if decimals == 0:
        return any(abs(a - value) <= 0.5 for a in allowed)
    return any(abs(a - value) < 10 ** -decimals for a in allowed)


def _sign_errors(joined: str, stats: dict) -> list[str]:
    """Palavras de subida/descida têm de ter suporte no sinal (e na significância) das estatísticas."""
    errs = []
    pos, neg = POS_WORDS.search(joined), NEG_WORDS.search(joined)
    if "series" in stats:
        ser = stats["series"].values()
        up = any(s["direction"] == "up" and s["significant"] for s in ser)
        down = any((s["direction"] == "down" and s["significant"]) or s.get("max_drop") for s in ser)
        if pos and not up:
            errs.append(f"'{pos.group(0)}' afirma subida, mas nenhuma série tem tendência crescente significativa.")
        if neg and not down:
            errs.append(f"'{neg.group(0)}' afirma descida, mas nenhuma série desce nem tem quedas.")
    else:
        r, sig = stats["pearson"], stats["significant"]
        if pos and not (r > 0 and sig):
            errs.append(f"'{pos.group(0)}' afirma sentido positivo, mas r = {r} (significativo: {sig}).")
        if neg and not (r < 0 and sig):
            errs.append(f"'{neg.group(0)}' afirma sentido negativo, mas r = {r} (significativo: {sig}).")
    return errs


def check_text(text: ChartText, stats: dict, context: dict | None = None) -> list[str]:
    """Valida o texto contra as estatísticas. Devolve a lista de problemas (vazia = aprovado)."""
    errs: list[str] = []
    allowed = _allowed_numbers(flatten_stats(stats, context))
    parts = {"title": text.title, "subtitle": text.subtitle, "caption": text.caption,
             "x_label": text.x_label, "y_label": text.y_label,
             **{f"annotation {i + 1}": a.label for i, a in enumerate(text.annotations)}}
    if not text.title.strip():
        errs.append("title vazio.")
    for name, limit in (("title", MAX_TITLE), ("subtitle", MAX_SUBTITLE), ("caption", MAX_CAPTION)):
        if len(parts[name]) > limit:
            errs.append(f"{name} com {len(parts[name])} caracteres (máximo {limit}).")
    for name, s in parts.items():
        for raw, value, dec in extract_numbers(s):
            if not _supported(value, dec, allowed):
                errs.append(f"{name}: o número '{raw}' não existe nas estatísticas (só podes escrever números que "
                            "lá estão, arredondados).")
    joined = " ".join(parts.values()).lower()
    if (m := CAUSAL.search(joined)):
        errs.append(f"linguagem causal ('{m.group(0)}'): estas estatísticas mostram associação/tendência, não causa.")
    errs += _sign_errors(joined, stats)
    var = stats.get("value") or stats.get("y")
    if UNITS.get(var) and not any(u in joined for u in UNITS[var]):
        errs.append(f"falta a unidade de '{var}' ({' / '.join(UNITS[var])}).")
    for a in text.annotations:
        if a.year is None:
            continue
        if "series" not in stats:
            errs.append(f"annotation com ano ({a.year}) numa figura que não é uma série temporal.")
        else:
            lo = min(s["first_year"] for s in stats["series"].values())
            hi = max(s["last_year"] for s in stats["series"].values())
            if not lo <= a.year <= hi:
                errs.append(f"annotation com ano {a.year} fora do intervalo dos dados ({lo}-{hi}).")
    return errs


# ---------------------------------------------------------------------------
# Texto por template (fallback determinístico: só usa as estatísticas)
# ---------------------------------------------------------------------------
def _f(v: float, nd: int = 1, sign: bool = False) -> str:
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def _q(var: str, v: float, nd: int = 1, sign: bool = False) -> str:
    """Quantidade com unidade (população em milhões, para ler de relance)."""
    if var == "pop":
        return f"{v / 1e6:{'+' if sign else ''}.0f} milhões de habitantes".replace("-", "−")
    if var == "gdpPercap":
        return f"{_f(v, 0, sign)} USD"
    return f"{_f(v, nd, sign)} {LABELS.get(var, (var, 'anos'))[1]}"


def template_text(stats: dict, context: dict | None = None) -> ChartText:
    """Título, legenda e anotações construídos só a partir das estatísticas (passa em `check_text`)."""
    ctx = context or {}
    if "series" in stats:
        return _template_trend(stats, ctx)
    return _template_association(stats, ctx)


def _template_trend(stats: dict, ctx: dict) -> ChartText:
    var = stats["value"]
    label, unit = LABELS.get(var, (var, ""))
    ser = stats["series"]
    summ = _summary(stats)
    n, n_up, n_down = summ["n_series"], summ["n_up"], summ["n_down"]
    noun = GROUP_PLURAL.get(stats.get("group"), "séries")
    fy, ly = min(s["first_year"] for s in ser.values()), max(s["last_year"] for s in ser.values())
    if n == 1:
        s = next(iter(ser.values()))
        if s["significant"] and s["direction"] != "flat":
            verb = "subiu" if s["direction"] == "up" else "desceu"
            title = f"{label} {verb} {_q(var, abs(s['change']))} entre {fy} e {ly}"
        else:
            title = f"{label}: sem tendência clara entre {fy} e {ly}"
        subtitle = (f"Declive: {_q(var, s['slope_per_decade'], sign=True)} por década (IC 95 %: "
                    f"±{_q(var, s['slope_ci95_per_decade'])}); τ de Kendall = {_f(s['kendall_tau'], 2)}")
    else:
        if n_up:
            title = f"{label}: tendência crescente em {n_up} de {n} {noun}, {fy}–{ly}"
        elif n_down:
            title = f"{label}: tendência decrescente em {n_down} de {n} {noun}, {fy}–{ly}"
        else:
            title = f"{label}: sem tendência clara em nenhum dos {n} {noun}, {fy}–{ly}"
        best = max(ser, key=lambda k: ser[k]["slope_per_decade"])
        worst = min(ser, key=lambda k: ser[k]["slope_per_decade"])
        subtitle = f"Declive por década: {best} {_q(var, ser[best]['slope_per_decade'], sign=True)}"
        if worst != best:
            subtitle += f"; {worst} {_q(var, ser[worst]['slope_per_decade'], sign=True)}"
    group = GROUP_NAMES.get(stats.get("group"), stats.get("group"))
    # Com um país por série não há agregação: cada ponto é o valor observado.
    what = "Valor anual" if stats.get("group") == "country" else f"{AGG_NAMES.get(stats['agg'], stats['agg']).capitalize()} anual"
    caption = (f"Fonte: Gapminder. {what}" + (f" por {group}" if group else "")
               + "; declive por regressão linear (OLS), IC a 95 %. Tendência temporal, não causalidade.")
    drops = {k: s["max_drop"] for k, s in ser.items() if s.get("max_drop")}
    notes = []
    if drops:
        k = max(drops, key=lambda x: drops[x]["drop"])
        d = drops[k]
        notes.append(Annotation(label=f"Maior queda: {k}, {d['from_year']}→{d['to_year']} ({_q(var, d['drop'])})",
                                year=d["to_year"]))
    return ChartText(title=title, subtitle=subtitle, caption=caption, annotations=notes, x_label="Ano",
                     y_label=f"{label} ({unit})")


def _template_association(stats: dict, ctx: dict) -> ChartText:
    y, x = stats["y"], stats["x"]
    ly, uy = LABELS.get(y, (y, ""))
    lx, ux = LABELS.get(x, (x, ""))
    year = f" ({ctx['year']})" if ctx.get("year") is not None else ""
    r, sig = stats["pearson"], stats["significant"]
    log_x = "per_doubling" in stats
    if log_x and sig:
        title = f"Cada duplicação de {lx} associa-se a {_q(y, stats['per_doubling'], sign=True)}{year}"
    elif sig:
        title = f"{ly} e {lx}: associação {'positiva' if r > 0 else 'negativa'} (r = {_f(r, 2)}){year}"
    else:
        title = f"{ly} e {lx}: sem associação significativa (r = {_f(r, 2)}){year}"
    subtitle = f"r de Pearson = {_f(r, 2)}; ρ de Spearman = {_f(stats['spearman'], 2)}; n = {stats['n']}"
    if log_x:
        subtitle += f"; r com {lx} em log = {_f(stats['pearson_log_x'], 2)}"
    caption = "Fonte: Gapminder. Associação, não causalidade."
    if log_x:
        caption += f" Reta ajustada com {lx} em escala logarítmica."
    if stats["nonlinear"]:
        caption += " Relação não linear: ver a suavização LOESS."
    return ChartText(title=title, subtitle=subtitle, caption=caption,
                     x_label=f"{lx} ({ux}{', escala log' if log_x else ''})", y_label=f"{ly} ({uy})")


# ---------------------------------------------------------------------------
# A cadeia LangChain (LCEL)
# ---------------------------------------------------------------------------
EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """És um analista de dados rigoroso. Recebes estatísticas JÁ CALCULADAS (chave -> valor) sobre {kind}.
Extrai de 2 a 4 achados relevantes. Para cada achado:
- statement: uma frase curta, em português europeu;
- evidence_keys: as chaves EXATAS das estatísticas que o suportam (copia-as tal como estão);
- strength: strong, moderate, weak ou none.
Regras: usa só factos que as estatísticas suportam; NÃO calcules valores novos; correlação não é causalidade;
se significant for false (p > 0.05) o achado é 'sem tendência clara'."""),
    ("human", "Variável: {variable}\nEstatísticas (JSON): {stats_json}"),
])

WRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Escreves o texto de uma figura estatística a partir de achados e estatísticas já calculadas.
- title: o achado principal, no máximo {max_title} caracteres;
- subtitle: os coeficientes relevantes (r, τ, declive) com unidades;
- caption: a fonte (Gapminder) e o método estatístico;
- annotations (opcional): {{label, year}} para um ponto notável (ex.: a maior queda);
- x_label e y_label, o y com unidades.
REGRAS (um validador automático rejeita o texto se as violares):
- todo o número que escreveres TEM de existir nas estatísticas (arredondado); NÃO calcules números novos;
- sem linguagem causal (causa, provoca, devido a, leva a): descreves associações e tendências;
- afirma subida/descida só se as estatísticas o mostrarem e forem significativas;
- português europeu, vírgula decimal."""),
    ("human", "Variável: {variable}\nEstatísticas (JSON): {stats_json}\nAchados: {findings_json}\n{feedback}"),
])


def _structured(llm, schema):
    """Runnable que pede ao `llm` uma saída estruturada (aceita qualquer objeto com with_structured_output)."""
    return RunnableLambda(lambda x: llm.with_structured_output(schema).invoke(x))


def _tag_findings(raw: TrendFindings, valid_keys: set) -> list[dict]:
    """Marca cada achado como suportado (cita só chaves que existem) ou não: as provas inventadas caem."""
    return [{**f.model_dump(), "supported": bool(f.evidence_keys) and set(f.evidence_keys) <= valid_keys}
            for f in raw.findings]


def _supported_json(findings: list[dict]) -> str:
    keep = [{k: f[k] for k in ("statement", "evidence_keys", "strength")} for f in findings if f["supported"]]
    return json.dumps(keep, ensure_ascii=False)


def build_chain(llm):
    """Devolve (cadeia completa, só o Elo 2). A cadeia: achados -> filtrar provas -> redigir texto."""
    extract = EXTRACT_PROMPT | _structured(llm, TrendFindings)   # Elo 1
    write = WRITE_PROMPT | _structured(llm, ChartText)           # Elo 2
    chain = (RunnablePassthrough.assign(findings=lambda d: _tag_findings(extract.invoke(d), d["valid_keys"]))
             | RunnablePassthrough.assign(findings_json=lambda d: _supported_json(d["findings"]))
             | RunnablePassthrough.assign(text=write))
    return chain, write


# Falhas transitórias (rede, 429) repetem-se; respostas mal formatadas (ValueError) não.
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True,
       retry=retry_if_not_exception_type(ValueError))
def _invoke(runnable, payload):
    return runnable.invoke(payload)


def _feedback(text: ChartText, errors: list[str]) -> str:
    return ("O teu texto anterior foi REJEITADO pelo validador. Corrige estes problemas e devolve o texto completo:\n"
            + "\n".join(f"- {e}" for e in errors) + "\nTexto rejeitado: " + json.dumps(text.model_dump(), ensure_ascii=False))


def describe_chart(stats: dict, context: dict | None = None, llm=None, max_rewrites: int = MAX_REWRITES) -> dict:
    """Escreve título, legenda e anotações para as estatísticas dadas.

    stats   : saída de trend_stats(...) ou association_stats(...) (src.agents.trends).
    context : informação extra citável (ex.: {"year": 2007}); entra no prompt e no validador.
    llm     : modelo LangChain; None = só template.
    Devolve {"text": ChartText (dict), "source": "llm"|"template", "findings": [...], "attempts": [...], "note": str}.
    Nunca lança por falha do LLM: cai no template e regista o motivo em `note`.
    """
    ctx = dict(context or {})
    result = {"source": "template", "findings": [], "attempts": [], "note": ""}
    if llm is not None:
        try:
            flat = flatten_stats(stats, ctx)
            var = stats.get("value") or stats.get("y")
            label, unit = LABELS.get(var, (var, ""))
            payload = {"variable": f"{label} ({unit})", "kind": "uma série temporal" if "series" in stats
                       else "a associação entre duas variáveis", "max_title": MAX_TITLE, "feedback": "",
                       "stats_json": json.dumps({"stats": flat, "context": ctx}, ensure_ascii=False, default=str),
                       "valid_keys": set(flat)}
            chain, write = build_chain(llm)
            out = _invoke(chain, payload)
            result["findings"] = out["findings"]
            text = out["text"]
            for attempt in range(1, max_rewrites + 2):
                errors = check_text(text, stats, ctx)
                result["attempts"].append({"attempt": attempt, "errors": errors, "text": text.model_dump()})
                if not errors:
                    return {**result, "text": text.model_dump(), "source": "llm"}
                if attempt > max_rewrites:
                    break
                text = _invoke(write, {**out, "feedback": _feedback(text, errors)})
            result["note"] = f"Texto do LLM rejeitado em {len(result['attempts'])} tentativas: usado o template."
        except Exception as e:
            result["note"] = f"LLM indisponível ({type(e).__name__}): usado o template."
    text = template_text(stats, ctx)
    leftover = check_text(text, stats, ctx)
    if leftover:  # não devia acontecer (há testes): fica registado em vez de esconder
        result["note"] += f" AVISO: o template não passa no validador: {leftover}"
    return {**result, "text": text.model_dump()}


# ---------------------------------------------------------------------------
# Nó do grafo
# ---------------------------------------------------------------------------
def make_describe_node(llm=None):
    """Cria o nó `describe` (PAPEL: DESCRITOR). Corre para 'trend' e 'relationship'; nos outros objetivos não faz nada.

      Lê do estado    : spec, stats
      Escreve no estado: chart_text {text, source, findings, attempts, note}
    O texto validado é depois IMPOSTO ao gerador (prompt) e verificado no código (auditor.audit_text).
    """

    def describe(state) -> dict:
        spec, stats = state["spec"], state["stats"]
        if spec["goal"] == "trend":
            full = trend_for_spec(pd.read_csv(CLEAN), spec)
            use = slim_trend_stats(full, stats["highlights"]) if full["summary"]["n_series"] > MAX_PROMPT_SERIES else full
            ctx = {}
        elif spec["goal"] == "relationship":
            use, ctx = stats["association"], ({"year": spec["year"]} if spec["year"] is not None else {})
        else:
            return {}
        out = describe_chart(use, ctx, llm)
        return {"chart_text": out, "history": [{"iteration": state.get("iterations", 0), "stage": "describe",
                                                "source": out["source"], "attempts": len(out["attempts"]),
                                                "note": out["note"], "title": out["text"]["title"]}]}

    return describe


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    import argparse

    import pandas as pd

    from src.agents.trends import association_stats, trend_stats
    from src.data_prep import CLEAN

    ap = argparse.ArgumentParser(description="Descreve uma tendência ou associação (cadeia de prompts LangChain)")
    ap.add_argument("variable", help="lifeExp, pop ou gdpPercap (em --x é o eixo y)")
    ap.add_argument("--group", default=None, help="continent ou country (tendência por grupo)")
    ap.add_argument("--x", default=None, help="variável do eixo x: faz uma ASSOCIAÇÃO em vez de uma tendência")
    ap.add_argument("--year", type=int, default=2007, help="ano da associação (default 2007)")
    ap.add_argument("--no-llm", action="store_true", help="só o template (sem chamadas à API)")
    args = ap.parse_args(argv)

    df = pd.read_csv(CLEAN)
    if args.x:
        stats, ctx = association_stats(df[df.year == args.year], args.x, args.variable), {"year": args.year}
    else:
        agg = "sum" if args.variable == "pop" else "median"
        stats, ctx = trend_stats(df, args.variable, args.group, agg=agg), {}
    llm = None
    if not args.no_llm:
        from src.agents.graph import get_llm
        llm = get_llm()
    out = describe_chart(stats, ctx, llm)
    print("fonte do texto:", out["source"], "|", out["note"] or "sem notas")
    for f in out["findings"]:
        print(f"  achado {'OK ' if f['supported'] else 'SEM PROVA'} [{f['strength']}] {f['statement']}  <- {f['evidence_keys']}")
    for a in out["attempts"]:
        print(f"  tentativa {a['attempt']}: {'aprovada' if not a['errors'] else a['errors']}")
    t = out["text"]
    print("\nTÍTULO   :", t["title"], "\nSUBTÍTULO:", t["subtitle"], "\nLEGENDA  :", t["caption"])
    for a in t["annotations"]:
        print("NOTA     :", a["label"], f"(ano {a['year']})" if a["year"] else "")
    print("EIXOS    :", t["x_label"], "|", t["y_label"])


if __name__ == "__main__":
    main()
