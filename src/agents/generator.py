"""PAPEL: GERADOR DE CÓDIGO (nó `generate`).

Pede ao LLM um script matplotlib que implemente EXATAMENTE a geometria escolhida. Na primeira
volta recebe o pedido, a especificação e as medições; nas voltas seguintes recebe também o código
anterior e o que correu mal (violação do auditor, traceback ou crítica visual) e reescreve-o.

  Lê do estado    : profile, request, spec, stats, decision, e (se reescrita) code + feedback/error
  Escreve no estado: code, iterations (+1), feedback="" e error="" (já consumidos)

Contém também os prompts (SYSTEM_PROMPT, GEOMETRY_GUIDE = "receita" de cada geometria) e utilitários
para extrair o código da resposta.
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from src.agents.state import GeometryState

def _slim_profile(profile: dict) -> str:
    """Versão compacta do dicionário de dados para o prompt (poupa tokens)."""
    keys = ("nature", "description", "cardinality", "min", "max", "skew", "suggest_log_scale")
    return json.dumps({c: {k: v[k] for k in keys if k in v} for c, v in profile.items()},
                      ensure_ascii=False, indent=1)

def extract_code(text: str) -> str:
    """Extrai o bloco ```python``` da resposta (ou o texto todo se não houver bloco)."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()

def _content_to_text(content) -> str:
    """Alguns modelos devolvem `content` como lista de blocos; normaliza para str."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)

GEOMETRY_GUIDE = {
    "scatter": "ax.scatter com x e y nas posições (x = spec.x, y = spec.value). Se MEDIÇÕES.x/y tiver suggest_log_scale=true, "
               "usar escala logarítmica nesse eixo (ax.set_xscale('log') / set_yscale('log')) com marcas legíveis, e dizê-lo no "
               "rótulo do eixo. Tamanho (se pedido): proporcional à ÁREA, s = 900 * pop / pop.max(), NUNCA ao raio. "
               "Cor (se pedida): variável categórica nominal -> df.continent.map(QUALITATIVE) com legenda manual; variável "
               "contínua ou ordenada (ex.: year, lifeExp) -> cmap=SEQUENTIAL ('viridis') com colorbar e unidade; divergente "
               "só com centro com significado (norm=diverging_norm(...)); sem arco-íris. Sobreposição: alpha≈0.7 e edgecolor "
               "branco. Forma redundante opcional (MARKERS por continente). Título e eixos com unidades.",
    "bar": "barras HORIZONTAIS (barh) ordenadas por valor, eixo do valor a começar em 0, rótulos de valor, "
           "uma cor por categoria (QUALITATIVE) só se a categoria for continente.",
    "dotplot": "dot plot ORDENADO por valor: uma linha por categoria (hlines finas a cinzento + scatter), nomes no eixo y "
               "com fonte pequena, figura alta (ex.: figsize=(7, 0.16*n+2)). NÃO usar barras.",
    "heatmap": "heatmap com imshow/pcolormesh, paleta SEQUENCIAL (viridis), colorbar com unidade, "
               "linhas/colunas ordenadas, valores anotados se couberem.",
    "histogram_density": "histograma com density=True e curva de densidade (scipy.stats.gaussian_kde) por cima; "
                         "marcar a mediana.",
    "box_jitter": "boxplot horizontal por grupo + pontos individuais com jitter (rng com seed fixa); indicar n por grupo.",
    "violin": "violinplot por grupo (showmedians=True), grupos ordenados pela mediana, indicar n por grupo.",
    "ridgeline": "ridgeline: uma densidade (gaussian_kde) por grupo, deslocada verticalmente com fill_between, "
                 "grupos ordenados; grupo ordenado (ex.: ano) -> paleta sequencial.",
    "treemap": "treemap com as funções JÁ EXISTENTES `from src.plots import treemap_layout, label_if_fits, contrast_color` (NÃO usar "
               "a biblioteca `squarify`, não está instalada). treemap_layout(sizes, x, y, w, h) recebe um dict {chave: valor} e "
               "devolve {chave: (x, y, largura, altura)}, com TUPLOS. label_if_fits(ax, texto, x, y, w, h, fontsize, color) "
               "mede o texto renderizado e SÓ o escreve se couber no retângulo (devolve True/False): USA-A para TODOS os "
               "rótulos de países, nunca uma regra própria de área/largura (falha com nomes longos). Fixa ax.set_xlim(0,100), "
               "ax.set_ylim(0,100) e ax.axis('off') ANTES de desenhar. Exemplo de 2 níveis:\n"
               "  top = treemap_layout(d.groupby('continent')['pop'].sum().to_dict(), 0, 0, 100, 100)\n"
               "  for cont, (cx, cy, cw, ch) in top.items():\n"
               "      sub = d[d.continent == cont].set_index('country')['pop'].to_dict()\n"
               "      for pais, (x, y, w, h) in treemap_layout(sub, cx, cy, cw, ch).items():\n"
               "          ax.add_patch(Rectangle((x, y), w, h, facecolor=QUALITATIVE[cont], edgecolor='white', linewidth=0.6))\n"
               "          label_if_fits(ax, pais, x, y, w, h, fontsize=7, color=contrast_color(QUALITATIVE[cont]))\n"
               "      ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, edgecolor='white', linewidth=3))  # contorno do continente\n"
               "      if cw > 15 and ch > 8:  # rótulo do continente só se o bloco for grande (Oceânia é estreita)\n"
               "          ax.text(cx + 0.8, cy + 0.8, cont.upper(), fontweight='bold', va='top')\n"
               "      else:  # continente pequeno: rótulo fora do bloco, para NENHUM continente ficar sem identificação\n"
               "          ax.annotate(cont.upper(), (cx + cw / 2, cy), xytext=(0, 6), textcoords='offset points', "
               "ha='center', va='bottom', fontweight='bold', annotation_clip=False)\n"
               "O título tem de indicar o que a área representa (ex.: '... (área ∝ população)'). "
               "cor do texto SEMPRE com contrast_color(cor_do_fundo) (preto/branco conforme o fundo; branco sobre amarelo é ilegível). "
               "Rótulos omitidos em blocos minúsculos são aceitáveis. "
               "área ∝ valor; legenda de continentes opcional (os rótulos de continente já identificam as cores).",
    "mosaic": "mosaic plot desenhado com Rectangle: largura da coluna ∝ total do 1.º fator, altura ∝ proporção do 2.º; "
              "fator ordenado -> paleta sequencial; mostrar contagens nas células grandes.",
}

SYSTEM_PROMPT = """És um programador especialista em visualização de dados com Python (matplotlib, pandas, scipy).
Geras UM script Python completo e executável que produz UMA figura estática do dataset Gapminder, usando
EXATAMENTE a geometria que te é indicada (já foi escolhida por análise de cardinalidade: não a mudes).

AMBIENTE (já definido antes do teu código - NÃO redefinir):
- matplotlib com backend 'Agg'; a variável OUTPUT_PATH é o caminho onde gravar.
- Gravar SEMPRE com plt.savefig(OUTPUT_PATH, bbox_inches="tight", dpi=200). Nunca plt.show().
- Ler os dados com pd.read_csv("data/gapminder_clean.csv").
- De src.palettes podes importar QUALITATIVE (continente->cor), SEQUENTIAL ('viridis'), DIVERGING, diverging_norm.
  ATENÇÃO: QUALITATIVE é um DICIONÁRIO indexado pelo NOME do continente (QUALITATIVE["Africa"]), NÃO por posição
  inteira (QUALITATIVE[0] dá KeyError). Para colorir: df.continent.map(QUALITATIVE).
- matplotlib >= 3.9: em ax.boxplot/violinplot o argumento é tick_labels=..., NÃO labels=... (removido).

REGRAS (o código é AUDITADO e rejeitado se as violar):
- Geometria: a indicada; proibido gráfico circular (pie) e 3D.
- Cor (Wilke cap. 4): categórica nominal -> paleta qualitativa; contínua/ordenada -> sequencial (viridis);
  sem arco-íris (jet, rainbow, hsv...); evitar > 8 categorias em paleta qualitativa; se a cor não codifica nada, usar cinzento.
- Barras (se for a geometria): eixo do valor a começar em 0.
- Título, rótulos de eixos com unidades e legenda/colorbar sempre presentes; ordenar categorias por valor.
- Variável quantitativa com "suggest_log_scale": true e distribuição de posições -> considerar escala log.

RESPOSTA: apenas um bloco ```python ... ``` com o código completo, sem explicações."""

def build_user_prompt(state: GeometryState) -> str:
    sp, dec = state["spec"], state["decision"]
    parts = [f"DICIONÁRIO DE DADOS:\n{_slim_profile(state['profile'])}",
             f"PEDIDO: {state['request']}",
             f"ESPECIFICAÇÃO: {json.dumps(sp, ensure_ascii=False)}",
             f"MEDIÇÕES: {json.dumps(state['stats'], ensure_ascii=False)}",
             f"GEOMETRIA OBRIGATÓRIA: {dec['geometry']}. Receita: {GEOMETRY_GUIDE[dec['geometry']]}"]
    if sp["year"] is not None:
        parts.append(f"Filtrar year == {sp['year']}.")
    parts.append("Se houver várias linhas por categoria, agregar: soma para contagens/populações, média para taxas.")
    if state.get("code") and (state.get("feedback") or state.get("error")):
        parts.append(f"O teu código anterior:\n```python\n{state['code']}\n```")
        if state.get("feedback"):
            parts.append("FOI REJEITADO (auditoria de código ou crítica visual da figura). Corrige estes problemas:\n"
                         + state["feedback"])
        if state.get("error"):
            parts.append("FALHOU NA EXECUÇÃO. Corrige este erro:\n" + state["error"])
        parts.append("Reescreve o script completo.")
    return "\n\n".join(parts)

def make_generate_node(llm, system_prompt: str = SYSTEM_PROMPT, build_prompt=build_user_prompt):
    """Cria o nó `generate`. Os dois últimos argumentos permitem ao ciclo mínimo (simple_cycle.py)
    reutilizar o nó com outro prompt."""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20), reraise=True)
    def _call_llm(messages):
        # Retry com backoff exponencial: cobre falhas transitórias/rate limit da API.
        return llm.invoke(messages)

    def generate(state: GeometryState) -> dict:
        """NÓ GERADOR: escreve (ou reescreve) o código com a geometria escolhida."""
        n = state.get("iterations", 0) + 1
        try:
            resp = _call_llm([SystemMessage(content=system_prompt), HumanMessage(content=build_prompt(state))])
        except Exception as e:  # esgotadas as tentativas: sai do ciclo de forma controlada
            return {"iterations": n, "status": "failed", "error": f"Falha do LLM: {type(e).__name__}: {e}"}
        # Limpa o feedback anterior: já foi consumido por esta geração.
        return {"code": extract_code(_content_to_text(resp.content)), "iterations": n,
                "feedback": "", "error": "", "status": "running"}

    return generate
