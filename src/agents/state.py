"""Estado partilhado dos grafos LangGraph."""
from __future__ import annotations

import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, TypedDict


class GraphState(TypedDict, total=False):
    """Tudo o que os nós leem/escrevem. `total=False`: os campos vão sendo preenchidos."""
    request: str          # pedido em linguagem natural
    profile: dict         # dicionário de dados (natureza de cada variável)
    code: str             # último código gerado
    audit: dict           # último veredicto do auditor
    feedback: str         # violações do auditor a corrigir (vazio se aprovado)
    error: str            # traceback da última execução (vazio se ok)
    iterations: int       # nº de gerações já feitas
    max_iterations: int   # limite do ciclo (controlo de erros)
    figure_path: str | None
    status: str           # running | success | failed
    # `operator.add` faz o LangGraph ACUMULAR as listas em vez de as substituir:
    # fica o registo completo de todas as iterações (evidência para o relatório).
    history: Annotated[list, operator.add]


class GeometryState(GraphState, total=False):
    """Estado do pipeline completo (src.agents.pipeline): estende o do ciclo mínimo."""
    year_override: int | None  # ano forçado pelo chamador (ex.: --year); None = usar o da especificação
    spec: dict            # {goal, value, categories, year}: o que se quer mostrar
    stats: dict           # volume e cardinalidade medidos nos dados
    critique: dict        # último veredicto do crítico visual: {approved, issues[, note]}
    decision: dict       # geometria escolhida, alternativas permitidas, regra e justificação
    chart_text: dict     # texto validado da figura (nó describe): {text, source, findings, attempts, note}


# --- Resultado de uma auditoria (partilhado pelos auditores de cor e de geometria e pelo juiz) ---
@dataclass
class Finding:
    """Uma violação ou aviso encontrado no código."""
    rule: str            # ex.: "R1"
    severity: str        # "error" | "warning" | "info"
    line: int            # linha do código (0 se não aplicável)
    message: str         # o que está mal
    suggestion: str = "" # como corrigir (vai para o prompt do gerador)


@dataclass
class AuditResult:
    """Veredicto da auditoria."""
    approved: bool
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    def to_dict(self) -> dict:
        return {"approved": self.approved, "findings": [asdict(f) for f in self.findings]}

    def feedback(self) -> str:
        """Texto para devolver ao agente gerador, a pedir reescrita."""
        if not self.findings:
            return "Auditoria de cor aprovada."
        lines = []
        for f in self.findings:
            if f.severity == "info":
                continue
            lines.append(f"[{f.rule}/{f.severity}] linha {f.line}: {f.message}"
                         + (f" -> {f.suggestion}" if f.suggestion else ""))
        return "\n".join(lines)
