"""PAPEL: AUDITOR (nó `audit`). Não usa LLM (a não ser o juiz opcional).

Inspeciona o CÓDIGO gerado, sem o executar, e reprova-o se:
  - GEOMETRIA: não implementa a geometria escolhida (ex.: barras quando se escolheu dot plot),
    ou usa algo proibido (gráfico circular, 3D);
  - COR: a escala de cor não corresponde à natureza dos dados (ver color_auditor.py).
Reprovado -> o feedback volta ao gerador, que reescreve.

  Lê do estado    : code, profile, decision
  Escreve no estado: audit, feedback
"""
from __future__ import annotations

import ast

from src.agents.color_auditor import audit_color
from src.agents.state import AuditResult, Finding, GeometryState

# ---------------------------------------------------------------------------
# Auditoria de geometria (AST): o código usa mesmo a geometria escolhida?
# ---------------------------------------------------------------------------

BAR_CALLS = {"bar", "barh", "barplot"}
REQUIRED = {  # lista de grupos: o código tem de chamar pelo menos 1 função de CADA grupo
    "scatter": [{"scatter", "scatterplot"}],
    "bar": [BAR_CALLS],
    "dotplot": [{"scatter", "stripplot", "pointplot", "hlines"}],
    "heatmap": [{"imshow", "pcolormesh", "pcolor", "matshow", "heatmap"}],
    "histogram_density": [{"hist", "histplot", "kdeplot", "distplot"}],
    "box_jitter": [{"boxplot"}, {"scatter", "stripplot", "swarmplot"}],
    "violin": [{"violinplot"}],
    "ridgeline": [{"fill_between", "kdeplot"}, {"gaussian_kde", "kdeplot"}],
    "treemap": [{"treemap_layout", "squarify", "Rectangle"}],
    "mosaic": [{"Rectangle", "mosaic"}],
}
FORBIDDEN = {g: BAR_CALLS for g in ("scatter", "dotplot", "heatmap", "treemap", "ridgeline", "violin", "box_jitter")}
ALWAYS_FORBIDDEN = {"pie": "gráfico circular (ângulos/áreas lêem-se mal; Wilke cap. 10)",
                    "bar3d": "gráficos 3D distorcem a perceção", "scatter3D": "gráficos 3D distorcem a perceção",
                    "plot_surface": "gráficos 3D distorcem a perceção"}


def _called_names(tree: ast.AST) -> dict[str, int]:
    """Nome da função chamada -> linha da primeira chamada."""
    out: dict[str, int] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name:
                out.setdefault(name, n.lineno)
    return out


def audit_geometry(code: str, geometry: str) -> AuditResult:
    """Rejeita código que não implementa a geometria escolhida (ou que usa uma proibida)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return AuditResult(False, [Finding("G0", "error", e.lineno or 0, f"Erro de sintaxe: {e.msg}",
                                           "Corrigir a sintaxe do código.")])
    calls, findings = _called_names(tree), []
    for group in REQUIRED[geometry]:
        if not group & calls.keys():
            findings.append(Finding("G1", "error", 0,
                                    f"A geometria escolhida é '{geometry}', mas o código não usa nenhuma de {sorted(group)}.",
                                    f"Implementar o gráfico como '{geometry}'."))
    for name in FORBIDDEN.get(geometry, set()) & calls.keys():
        findings.append(Finding("G2", "error", calls[name],
                                f"'{name}' (barras) não é a geometria escolhida ('{geometry}').",
                                f"Remover as barras e usar '{geometry}'."))
    for name, why in ALWAYS_FORBIDDEN.items():
        if name in calls:
            findings.append(Finding("G3", "error", calls[name], f"'{name}' é proibido: {why}.", "Usar uma geometria 2D adequada."))
    if any(isinstance(n, ast.Constant) and n.value == "3d" for n in ast.walk(tree)):
        findings.append(Finding("G3", "error", 0, "projection='3d' é proibido.", "Usar eixos 2D."))
    return AuditResult(not findings, findings)

def _merge(a: AuditResult, b: AuditResult) -> AuditResult:
    fs = a.findings + b.findings
    return AuditResult(not any(f.severity == "error" for f in fs), fs)

def make_audit_node(judge_llm=None):
    """Cria o nó `audit`. `judge_llm` é opcional (juiz LLM da cor, ver judge.py)."""

    def audit(state: GeometryState) -> dict:
        """NÓ AUDITOR: geometria (AST) + cor (auditor de cor)."""
        geo = audit_geometry(state["code"], state["decision"]["geometry"])
        result = _merge(geo, audit_color(state["code"], state["profile"], judge_llm))
        return {"audit": result.to_dict(), "feedback": "" if result.approved else result.feedback(),
                "history": [{"iteration": state["iterations"], "stage": "audit", "approved": result.approved,
                             "findings": result.to_dict()["findings"], "code": state["code"]}]}

    return audit
