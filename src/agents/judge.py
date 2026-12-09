"""PAPEL: JUIZ LLM (camada opcional do auditor de cor).

As regras estáticas de color_auditor.py apanham os erros previsíveis; o juiz (um LLM) olha para o
código e aponta o que as regras não cobrem (ex.: cores pouco acessíveis a daltónicos).
Se o LLM falhar, o juiz devolve só um aviso `info` e NUNCA bloqueia o fluxo.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from src.agents.state import Finding


class JudgeFinding(BaseModel):
    severity: str = Field(description="'error' ou 'warning'")
    message: str
    suggestion: str = ""


class JudgeVerdict(BaseModel):
    """Resposta estruturada do juiz."""
    findings: list[JudgeFinding] = Field(default_factory=list)

JUDGE_PROMPT = """És um auditor de visualização de dados (Wilke, "Fundamentals of Data Visualization", cap. 4).
Avalia SÓ o uso de COR no código abaixo. Verifica se o tipo de escala de cor é adequado à natureza
de cada variável mapeada em cor:
- categórica nominal -> paleta qualitativa;
- contínua/ordenada  -> paleta sequencial perceptualmente uniforme;
- divergente apenas se existir um centro com significado, e esse centro tem de estar definido.
Aponta também cores não acessíveis a daltónicos ou arco-íris. Não repitas problemas triviais de estilo.
Devolve apenas problemas reais (lista vazia se estiver tudo bem).

Dicionário de dados (natureza de cada variável):
{profile}

Código:
```python
{code}
```"""

def llm_judge(code: str, profile: dict, llm) -> list[Finding]:
    """Pede ao LLM um veredicto estruturado. Falhas do LLM não bloqueiam o fluxo."""
    slim = {k: {"nature": v["nature"], "cardinality": v["cardinality"]} for k, v in profile.items()}
    prompt = JUDGE_PROMPT.format(profile=json.dumps(slim, ensure_ascii=False), code=code)
    try:
        verdict = llm.with_structured_output(JudgeVerdict).invoke(prompt)
    except Exception as e:  # rede, quota, formato... o grafo decide o que fazer
        return [Finding("LLM", "info", 0, f"Juiz LLM indisponível: {type(e).__name__}")]
    out = []
    for f in verdict.findings:
        sev = f.severity if f.severity in ("error", "warning") else "warning"
        out.append(Finding("LLM", sev, 0, f.message, f.suggestion))
    return out
