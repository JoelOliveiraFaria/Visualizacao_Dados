"""PAPEL: CRÍTICO VISUAL (nó `critique`).

Um LLM COM VISÃO olha para o PNG gerado e aponta defeitos visíveis (texto sobreposto, legenda em
falta, marcas duplicadas...). Com problemas graves ('error') volta ao gerador; no limite de iterações
a figura é aceite e os problemas ficam registados. Se o crítico falhar (rede, quota), NÃO bloqueia:
a figura é aceite e a falha fica registada.

  Lê do estado    : figure_path, decision, request, iterations
  Escreve no estado: critique {approved, issues}, feedback
"""
from __future__ import annotations

import base64
import io
from typing import Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from src.agents.state import GeometryState

class VisualIssue(BaseModel):
    """Um defeito visível na figura."""
    severity: Literal["error", "warning"] = Field(
        description="error = impede ou dificulta a leitura; warning = defeito menor/estético")
    message: str = Field(description="o que está mal, onde na figura (ex.: 'rótulos de Syria e Sri Lanka sobrepostos')")
    suggestion: str = Field(default="", description="como corrigir no código matplotlib")


class VisualVerdict(BaseModel):
    """Veredicto estruturado do crítico visual."""
    issues: list[VisualIssue] = Field(default_factory=list, description="lista vazia se a figura estiver boa")

CRITIC_PROMPT = """És um crítico de visualização de dados (Wilke, "Fundamentals of Data Visualization"). Recebes a IMAGEM
de uma figura gerada por código. Aponta SÓ defeitos concretos e VISÍVEIS na imagem, como:
- texto sobreposto, cortado ou ilegível (rótulos, títulos, legendas, números);
- título, rótulos dos eixos (com unidades) ou legenda/colorbar em falta quando são necessários;
- marcas desenhadas em duplicado (ex.: o mesmo ponto como outlier E como ponto individual);
- elementos a sair da área da figura, áreas vazias excessivas, eixos sem sentido;
- cores confusas ou categorias indistinguíveis; geometria visivelmente diferente de «{geometry}».
- em gráficos de linhas: rótulos diretos sobrepostos ou cortados, linhas indistinguíveis, tempo tratado como categorias
  (anos com espaçamento irregular), título/subtítulo/legenda cortados ou sobrepostos ao gráfico.
Pedido do utilizador: {request}
Geometria pretendida: {geometry}

Regras: sê CONSERVADOR. 'error' só para o que dificulta de facto a leitura; o resto é 'warning'.
- Rótulos OMITIDOS de propósito em marcas minúsculas (ex.: países pequenos num treemap de 142) NÃO são defeito:
  só é defeito texto que se sobrepõe a outro, sai do seu bloco ou é cortado pelo limite da figura.
- Texto com pouco contraste face ao fundo (ex.: branco sobre amarelo) é 'error'.
Não critiques gosto pessoal nem inventes problemas: se a figura estiver boa, devolve a lista vazia.
Em cada problema diz onde está e como corrigir no matplotlib."""

MAX_IMAGE_SIDE = 1600  # px: reduz figuras muito grandes (menos tokens, mesma legibilidade)


def encode_figure(path: str, max_side: int = MAX_IMAGE_SIDE) -> str:
    """Lê o PNG, reduz-o se for grande e devolve-o em base64 (para enviar ao LLM com visão)."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def make_critique_node(critic_llm):
    """Cria o nó `critique` com um modelo que aceite imagens."""

    # Falhas transitórias (rede, 429) repetem-se; respostas mal formatadas (ValueError) não.
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=3, min=3, max=30), reraise=True,
           retry=retry_if_not_exception_type(ValueError))
    def _critic_llm(message):
        return critic_llm.with_structured_output(VisualVerdict).invoke([message])

    def critique(state: GeometryState) -> dict:
        """NÓ CRÍTICO VISUAL: o LLM vê a imagem gerada e aponta defeitos visíveis.

        Aprovado = sem problemas 'error' (calculado aqui, não confiado ao LLM).
        """
        it = state["iterations"]
        try:
            prompt = CRITIC_PROMPT.format(geometry=state["decision"]["geometry"], request=state["request"])
            message = HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_figure(state["figure_path"])}}])
            issues = _critic_llm(message).issues
        except Exception as e:
            crit = {"approved": True, "issues": [], "note": f"Crítico visual indisponível ({type(e).__name__}): figura aceite sem crítica."}
            return {"critique": crit, "feedback": "",
                    "history": [{"iteration": it, "stage": "critique", "approved": True, "issues": [], "note": crit["note"]}]}
        found = [i.model_dump() for i in issues]
        approved = not any(i["severity"] == "error" for i in found)
        feedback = "" if approved else "\n".join(
            f"[VISUAL/{i['severity']}] {i['message']}" + (f" -> {i['suggestion']}" if i["suggestion"] else "")
            for i in found)
        return {"critique": {"approved": approved, "issues": found}, "feedback": feedback,
                "history": [{"iteration": it, "stage": "critique", "approved": approved, "issues": found}]}

    return critique
