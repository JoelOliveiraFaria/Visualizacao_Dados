# Visualização de Dados — Parte I (Mapeamento e Distribuições)

Projeto de avaliação de *Programação para Visualização de Dados* (MEI, IPCA/EST, 2026/2027), baseado em
*Fundamentals of Data Visualization* (C. O. Wilke). Dataset: **Gapminder** (142 países × 12 anos, 1952–2007).

O projeto tem duas partes que funcionam em conjunto:

1. **Figuras de referência**, escritas à mão e sem agentes (`src/plots.py`): mapeamento estético, escalas
   linear/log e paletas (F1–F6), e quantidades, distribuições e proporções (G1–G9).
2. **Pipeline agêntico** em LangGraph (`src/agents/`): converte um pedido em linguagem natural numa figura.
   Analisa o volume e a cardinalidade dos dados, **escolhe sozinho a geometria**, gera o código, **audita a cor e
   a geometria**, executa-o e **critica visualmente a imagem**, reescrevendo o código até a figura estar boa.

Todas as figuras são geradas por código; não há edição manual.

## Instalação

Requer **Python ≥ 3.12** (as versões de `requirements.txt` são fixas).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Para usar o Gemini (pipeline real e cenários), criar um ficheiro `.env` na raiz:

```
GOOGLE_API_KEY=a_tua_chave          # https://aistudio.google.com/apikey
# opcionais:
GEMINI_MODEL=gemini-3.1-flash-lite  # modelo (também usado pelo crítico visual: tem de aceitar imagens)
LLM_TIMEOUT=60                      # segundos por chamada
```

O `.env` está no `.gitignore`; **não o incluir na entrega**.

## Reproduzir tudo

```powershell
python run_all.py                  # dados -> 15 figuras -> diagrama -> testes   (offline, sem custos)
python run_all.py --year 2002      # outro ano (o Gapminder só tem anos de 5 em 5)
python run_all.py --llm            # + 13 cenários com o Gemini real (gasta quota)
python run_all.py --notebook       # + executa notebooks/Parte1.ipynb (pip install nbformat nbclient ipykernel)
```

Sem `--llm`, nada chama a API: os testes e o notebook usam um LLM simulado. As figuras de referência são
determinísticas. Os resultados com o LLM real **variam** entre execuções (o modelo não é determinístico);
ficam registados em `outputs/scenarios_results.json` e `outputs/logs/`.

## Usar o pipeline

```powershell
python -m src.agents.pipeline "Esperança de vida por país em 2007"
python -m src.agents.pipeline "PIB per capita vs esperança de vida, cor por continente" --year 2002
python -m src.agents.pipeline "..." --no-critic         # sem crítica visual (menos chamadas à API)
python -m src.scenarios                # os 13 cenários            python -m src.scenarios S1 F7   # só alguns
```

Em Python:

```python
from src.agents.pipeline import run_pipeline
from src.agents.graph import get_llm
llm = get_llm()
out = run_pipeline("Peso de cada país na população mundial, por continente",
                   llm=llm, selector_llm=llm, critic_llm=llm)
out["decision"]["geometry"], out["figure_path"], out["critique"]
```

## Como funciona o pipeline

```
START → parse → analyze → select → [describe] → generate → audit ──(aprovado)──→ execute ──(ok)──→ critique ──(aprovada)──→ END
                                      ↑          │                      │                  │
                                      └──────────┴──(reprovado / erro / crítica)──────────┘   (limite → give_up → END)
```

| Nó | O que faz | Requisito do enunciado |
|---|---|---|
| `parse` | O LLM converte o pedido numa especificação estruturada (pydantic) e valida-a | pipeline LangChain |
| `analyze` | Mede cardinalidades, nº de células, tamanho dos grupos, assimetria (sem LLM) | analisar volume e cardinalidade |
| `select` | Regras determinísticas escolhem a geometria; um LLM pode escolher entre as **permitidas** | selecionar a geometria de forma autónoma |
| `describe` | *(opcional, Parte II)* cadeia de prompts: estatísticas → achados → título/legenda; um validador rejeita números inventados e linguagem causal; o auditor exige o texto no código | prompt chaining que escreve legendas a partir dos coeficientes |
| `generate` | Escreve (ou reescreve) o código matplotlib com a geometria escolhida | geração parametrizada de código |
| `audit` | Auditoria estática (AST) da **cor** (contínuo vs categórico) e da **geometria** | nó de auditoria de cor |
| `execute` | Corre o código num subprocesso com *timeout*; o traceback volta ao gerador | controlo de erros |
| `critique` | Um LLM com visão avalia o PNG e devolve defeitos (sobreposição, contraste…) | crítica visual |
| `give_up` | Saída controlada no limite de iterações, sem exceções | robustez do ciclo |

**Regras de seleção** (constantes em `src/agents/selector.py`): até 12 categorias → barras; mais → dot plot;
duas categorias cruzadas muito grandes → heatmap; distribuições de poucos grupos → boxplot ou violin, de 7 a 25 →
ridgeline, acima → heatmap; proporções com muitas partes ou hierárquicas → treemap; duas categorias cruzadas
pequenas → mosaic; duas variáveis quantitativas → scatter (escala log se a assimetria for forte).
**Parte II:** com correlação relevante (|r| ou |ρ| ≥ 0,3, significativa) e sem canal de tamanho → `scatter_fit` (reta OLS, ou
LOESS se a relação for não linear); evolução no tempo (`trend`): até 8 séries → `line` com rótulos diretos; 9 a 25 ou países
realçados pelo utilizador → `line_highlight` (contexto a cinzento); mais de 25 → heatmap série × ano; escala log no eixo y se o
crescimento for exponencial.

**Controlo de erros:** limite de iterações, *timeout* na execução, *retry* com *backoff* (`tenacity`) nas falhas
da API, saída controlada, e o crítico visual nunca bloqueia uma figura válida (se falhar, a figura é aceite e
a falha fica registada). Cada iteração fica em `outputs/logs/*.json`.

## Estrutura

```
run_all.py                  reproduz tudo (dados → figuras → diagrama → testes)
data/                       gapminder.tsv (bruto), gapminder_clean.csv, variable_profile.json
src/
  data_prep.py              validação e limpeza; dicionário de variáveis (natureza de cada coluna)
  palettes.py               paletas: qualitativa (Okabe-Ito), sequencial (viridis), divergente (RdBu)
  plots.py                  figuras de referência F1–F6 e G1–G9   (python -m src.plots [--year])
  plots_trends.py           figuras de referência H1–H8 (Parte II)  (python -m src.plots_trends [--year])
  scenarios.py              13 cenários com o LLM real
  agents/                   um ficheiro por papel (ver o mapa em src/agents/__init__.py)
    pipeline.py             ponto de entrada (comando) + mapa nó → requisito do enunciado
    graph.py                o grafo: liga os nós e decide o próximo passo (só montagem e roteamento)
    state.py                o estado partilhado + tipos Finding/AuditResult
    parser.py               nó parse     — interpreta o pedido numa especificação validada
    analyst.py              nó analyze   — mede volume e cardinalidade (sem LLM)
    selector.py             nó select    — regras de geometria + LLM opcional (limiares à vista)
    generator.py            nó generate  — prompts e escrita/reescrita do código
    auditor.py              nó audit     — geometria (AST) + cor
      color_auditor.py        regras de cor (contínuo vs categórico, arco-íris…)
      judge.py                juiz LLM opcional da cor
    executor.py             nó execute   — corre o código num subprocesso com timeout
    critic.py               nó critique  — LLM com visão critica a imagem
    trends.py               estatística de tendências e associações (Parte II)
    describer.py            cadeia de prompts LangChain: estatísticas → achados → título/legenda, com validador
    simple_cycle.py         ciclo mínimo (gerar → auditar cor → executar), para aprender a ideia
notebooks/Parte1.ipynb      demonstração completa, com as saídas guardadas
tests/                      200 testes (LLM simulado)
outputs/                    figuras, scripts gerados, logs e resultados (ignorado pelo git)
```

Figuras `F1`–`F6`: mapeamento, escalas e paletas. `G1`–`G9`: barras, dot plot, heatmap, histograma, densidades,
boxplot, ridgeline, treemap, mosaic. Com `--year` diferente do por defeito, o nome ganha o sufixo `_AAAA`.

## Testes

```powershell
python -m pytest -q            # 200 testes, sem rede
```

Cobrem o auditor de cor (casos que têm de ser rejeitados e aceites), a seleção de geometria por cardinalidade,
a validação da especificação, a auditoria de geometria, o ciclo de reescrita, o limite de iterações, as falhas
do LLM e do crítico, e os guarda-corpos do seletor.

## Limitações

- A distribuição aceita no máximo 1 categoria de agrupamento.
- O mosaic só surge com duas categorias cruzadas pequenas, que o Gapminder não tem (testado com medições sintéticas).
- O crítico visual é um LLM: pode ter falsos positivos e custa uma chamada com imagem por iteração.
- Cada figura mostra um só ano (parâmetro `--year`), exceto G3 e G7.

## Bibliotecas

LangGraph e LangChain (`langgraph`, `langchain-core`, `langchain-google-genai`) para o fluxo agêntico; Google Gemini
como LLM; `pydantic` (saídas estruturadas); `tenacity` (retry); `matplotlib`, `pandas`, `numpy`, `scipy` (figuras e
densidades); `pillow` (redução da imagem para o crítico visual); `pytest`; `python-dotenv`.

Referência: C. O. Wilke, *Fundamentals of Data Visualization*, O'Reilly, 2019 — https://clauswilke.com/dataviz
