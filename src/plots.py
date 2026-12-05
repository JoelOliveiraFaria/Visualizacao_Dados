"""Figuras de referência da Parte I (escritas à mão, sem agentes): F1-F6 e G1-G9.

F1-F6: mapeamento estético, escalas linear/log e paletas (Wilke, caps. 2-5).
G1-G9: quantidades, distribuições e proporções (Wilke, caps. 6-11).

Servem de "padrão de qualidade": mais tarde o agente LangGraph tem de gerar
gráficos equivalentes e o auditor valida-os contra estas mesmas regras.
Todas as figuras são geradas por código (nenhuma edição manual).

Executar:  python -m src.plots [--year 2007]   (o Gapminder só tem anos de 5 em 5; G3 e G7 mostram todos os anos)
"""
import matplotlib
matplotlib.use("Agg")  # backend sem janela: só grava ficheiros (reprodutível)
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from src.data_prep import CLEAN, ROOT
from src.palettes import DIVERGING, MARKERS, QUALITATIVE, SEQUENTIAL, diverging_norm

OUT = ROOT / "outputs" / "figures"  # onde as figuras são gravadas
YEAR = 2007                          # ano de referência (o mais recente)

# Estilo global: remove contornos superior/direito (menos "tinta" inútil,
# Wilke cap. 19) e fixa resolução de gravação.
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


# ----------------------------------------------------------------------------
# Funções auxiliares (partilhadas por todas as figuras)
# ----------------------------------------------------------------------------
def _data() -> pd.DataFrame:
    """Carrega o CSV limpo produzido por data_prep.py."""
    return pd.read_csv(CLEAN)


def _size(pop, max_area=900):
    """Converte população em tamanho de marcador.

    O argumento `s` do scatter é a ÁREA do marcador. Ao torná-lo proporcional
    à população, a área (e não o raio) representa a quantidade, como
    recomenda Wilke. O maior país fica com `max_area`.
    """
    return max_area * pop / pop.max()


def _money_log(ax, ticks=(500, 1000, 2000, 5000, 10000, 20000, 50000)):
    """Põe o eixo x em escala logarítmica com rótulos legíveis (1 000, 5 000...)."""
    ax.set_xscale("log")
    ax.set_xticks(list(ticks))
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " ")))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())  # sem rótulos menores


def _name(base, year):
    """Nome do ficheiro; acrescenta o ano se não for o de referência (não sobrescreve)."""
    return f"{base}.png" if year == YEAR else f"{base}_{year}.png"


def _save(fig, name):
    """Grava a figura em outputs/figures/ e fecha-a (liberta memória)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _continent_legend(ax, markers=False):
    """Legenda manual de continentes (cor, e opcionalmente forma)."""
    h = [plt.Line2D([], [], ls="", marker=MARKERS[c] if markers else "o", color=col, label=c,
                    markersize=8, markeredgecolor="white") for c, col in QUALITATIVE.items()]
    ax.legend(handles=h, title="Continente", frameon=False, loc="lower right")


# ----------------------------------------------------------------------------
# F1 - F6
# ----------------------------------------------------------------------------
def f1_position_hue_size(d, year=YEAR):
    """F1: quatro variáveis num só gráfico.

    x = PIB (posição, log) | y = esperança de vida (posição)
    matiz = continente (qualitativa) | área = população (tamanho)
    Mostra o mapeamento estético de variáveis quantitativas e qualitativas.
    """
    d = d[d.year == year]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(d.gdpPercap, d.lifeExp, s=_size(d["pop"]), c=d.continent.map(QUALITATIVE),
               alpha=0.7, edgecolor="white", linewidth=0.5)  # alpha: lida com sobreposição
    _money_log(ax)
    ax.set(xlabel="PIB per capita (USD, escala log)", ylabel="Esperança de vida (anos)",
           title=f"Riqueza e esperança de vida, {year}")
    _continent_legend(ax)
    ax.text(0.01, 0.02, "Área do círculo ∝ população", transform=ax.transAxes, fontsize=8, color="gray")
    return _save(fig, _name("F1_scatter_hue_size", year))


def f2_linear_vs_log(d, year=YEAR):
    """F2: justificação da escala logarítmica.

    Em escala linear, a maioria dos países fica espremida junto ao eixo y
    (PIB tem assimetria 3.85). Em log, a relação torna-se aproximadamente
    linear e todos os países ficam visíveis. Compara os dois painéis.
    """
    d = d[d.year == year]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)  # mesmo eixo y
    for ax, scale in zip(axes, ("linear", "log")):
        ax.scatter(d.gdpPercap, d.lifeExp, s=30, c=d.continent.map(QUALITATIVE), alpha=0.8,
                   edgecolor="white", linewidth=0.4)
        if scale == "log":
            _money_log(ax, ticks=(500, 1000, 5000, 20000, 50000))  # poucos ticks: painel estreito
        ax.set(xlabel="PIB per capita (USD)", title=f"Escala {scale}")
    axes[0].set_ylabel("Esperança de vida (anos)")
    axes[0].annotate("Maioria dos países\ncomprimida", xy=(1500, 45), xytext=(15000, 45),
                     arrowprops=dict(arrowstyle="->", color="gray"), fontsize=8, color="gray")
    axes[1].text(0.03, 0.95, "Relação aproximadamente linear em log", transform=axes[1].transAxes,
                 fontsize=8, color="gray", va="top")
    _continent_legend(axes[1])
    fig.suptitle("Escala log lineariza a relação (PIB é assimétrico à direita)", y=1.02)
    return _save(fig, _name("F2_linear_vs_log", year))


def f3_shape_redundant(d, year=YEAR):
    """F3: forma + cor para o mesmo atributo (continente).

    Codificação redundante: se a cor falhar (daltonismo, impressão a P&B),
    a forma continua a distinguir os grupos.
    """
    d = d[d.year == year]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for c, g in d.groupby("continent", observed=True):  # um scatter por continente
        ax.scatter(g.gdpPercap, g.lifeExp, marker=MARKERS[c], s=55, color=QUALITATIVE[c],
                   edgecolor="white", linewidth=0.5, label=c)
    _money_log(ax)
    ax.set(xlabel="PIB per capita (USD, escala log)", ylabel="Esperança de vida (anos)",
           title=f"Continente codificado por forma e cor, {year}")
    ax.legend(title="Continente", frameon=False, loc="lower right")
    return _save(fig, _name("F3_shape_hue_redundant", year))


def f4_sequential(d, year=YEAR):
    """F4: escala de cor SEQUENCIAL para uma variável ordenada (ano).

    O ano é contínuo/ordenado, logo usa-se viridis (escuro->claro = antigo->
    recente) e uma barra de cor, em vez de uma paleta qualitativa.
    """
    d = d[d.continent == "Europe"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(d.gdpPercap, d.lifeExp, c=d.year, cmap=SEQUENTIAL, s=28, alpha=0.9)
    _money_log(ax)
    ax.set(xlabel="PIB per capita (USD, escala log)", ylabel="Esperança de vida (anos)",
           title="Europa: trajetória 1952-2007 (cor sequencial = ano)")
    fig.colorbar(sc, ax=ax, label="Ano")
    return _save(fig, _name("F4_sequential_year", year))


def f5_diverging(d, year=YEAR):
    """F5: escala de cor DIVERGENTE com centro com significado.

    Cor = esperança de vida menos a mediana mundial (2007). O branco fica
    exatamente na mediana (desvio 0): vermelho = abaixo, azul = acima.
    y = ganho de esperança de vida desde 1952 (linha preta em 0 = sem ganho).
    """
    d = d[d.year == year].copy()
    # Esperança de vida de cada país em 1952, para calcular o ganho.
    base = pd.read_csv(CLEAN).query("year == 1952").set_index("country").lifeExp
    d["gain"] = d.lifeExp - d.country.map(base)
    med = d.lifeExp.median()
    d["dev"] = d.lifeExp - med  # desvio à mediana (centro = 0)
    lim = np.abs(d.dev).max()   # limites simétricos: cores comparáveis dos dois lados
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(d.gdpPercap, d.gain, c=d.dev, cmap=DIVERGING, norm=diverging_norm(-lim, lim, 0),
                    s=40, edgecolor="gray", linewidth=0.3)
    ax.axhline(0, color="black", lw=0.6)
    _money_log(ax)
    ax.set(xlabel="PIB per capita (USD, escala log)", ylabel="Ganho de esperança de vida desde 1952 (anos)",
           title=f"Ganho desde 1952 (cor: desvio à mediana mundial de {med:.1f} anos, {year})")
    fig.colorbar(sc, ax=ax, label="Esperança de vida − mediana (anos)")
    return _save(fig, _name("F5_diverging_median", year))


def f6_qualitative_palette(d, year=YEAR):
    """F6: paleta QUALITATIVA aplicada a uma variável nominal.

    Uma cor por continente, sem sugerir ordem. As linhas horizontais são
    categorias; o pequeno deslocamento vertical (jitter, semente fixa para ser
    reprodutível) evita que os pontos se sobreponham.
    """
    d = d[d.year == year]
    rng = np.random.default_rng(0)  # semente fixa -> figura idêntica em cada execução
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (c, col) in enumerate(QUALITATIVE.items()):
        mask = d.continent == c
        ax.scatter(d[mask].lifeExp, np.full(mask.sum(), i) + rng.uniform(-0.15, 0.15, mask.sum()),
                   color=col, s=30, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(QUALITATIVE)), list(QUALITATIVE))
    ax.set(xlabel="Esperança de vida (anos)", title=f"Paleta qualitativa Okabe-Ito, {year}")
    return _save(fig, _name("F6_qualitative_palette", year))


# ----------------------------------------------------------------------------
# G1 - G9: quantidades, distribuições e proporções (Wilke, caps. 6-11)
# ----------------------------------------------------------------------------
CONT_ORDER = list(QUALITATIVE)
NEUTRAL = "#4D4D4D"  # cinzento: quando a cor não codifica nada, não se usa matiz


def _name(base, year):
    """Nome do ficheiro; acrescenta o ano se não for o de referência (não sobrescreve)."""
    return f"{base}.png" if year == YEAR else f"{base}_{year}.png"


def _fmt_millions(v, _=None):
    return f"{v / 1e6:,.0f}".replace(",", " ")


def contrast_color(bg):
    """'black' ou 'white', o que tiver mais contraste com a cor de fundo `bg` (usar no texto sobre blocos coloridos)."""
    return _text_color(bg)


def _text_color(bg):
    """Preto ou branco, conforme a luminância do fundo (legibilidade)."""
    r, g, b = to_rgb(bg)
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"


# ----------------------------------------------------------------------------
# Cap. 6 - Quantidades (dados categóricos)
# ----------------------------------------------------------------------------
def g1_bar(d, year=YEAR):
    """G1: barras horizontais, população por continente.

    Poucas categorias (5) -> barras convencionais. Eixo SEMPRE a começar em 0
    (comprimento = magnitude), ordenadas por valor, rótulos diretos.
    """
    s = d[d.year == year].groupby("continent")["pop"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(s.index, s.values, color=[QUALITATIVE[c] for c in s.index])
    ax.set_xlim(0, s.max() * 1.12)  # começa em zero
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {_fmt_millions(v)} M", va="center", fontsize=9)
    ax.set(xlabel="População (milhões)", title=f"População por continente, {year}")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(_fmt_millions))
    return _save(fig, _name("G1_bar_continents", year))


def g2_dotplot(d, year=YEAR):
    """G2: dot plot ordenado, esperança de vida por país (142 categorias).

    Com 142 categorias, barras seriam impraticáveis. O dot plot dispensa a base
    em zero (a posição, não o comprimento, codifica o valor) e deixa ordenar.
    """
    s = d[d.year == year].sort_values("lifeExp")
    fig, ax = plt.subplots(figsize=(7, 22))
    ax.hlines(range(len(s)), s.lifeExp.min() - 2, s.lifeExp, color="#DDDDDD", lw=0.6)
    ax.scatter(s.lifeExp, range(len(s)), c=s.continent.map(QUALITATIVE), s=22, zorder=3)
    ax.set_yticks(range(len(s)), s.country, fontsize=6)
    ax.set_ylim(-1, len(s))
    ax.set_xlim(s.lifeExp.min() - 2, s.lifeExp.max() + 2)
    ax.grid(axis="x", color="#EEEEEE")
    ax.set(xlabel="Esperança de vida (anos)", title=f"Esperança de vida por país, {year}")
    h = [plt.Line2D([], [], ls="", marker="o", color=c, label=k) for k, c in QUALITATIVE.items()]
    ax.legend(handles=h, title="Continente", frameon=False, loc="lower right")
    return _save(fig, _name("G2_dotplot_countries", year))


def g3_heatmap(d, year=None):
    """G3: heatmap continente x ano, esperança de vida média.

    Duas categóricas (5 x 12) + uma contínua -> heatmap. Variável contínua,
    logo paleta SEQUENCIAL; valores anotados para leitura exata.
    """
    m = d.pivot_table(index="continent", columns="year", values="lifeExp", aggfunc="mean")
    m = m.loc[m[m.columns.max()].sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(m.values, cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), m.index)
    mid = (m.values.min() + m.values.max()) / 2
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v < mid else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="Esperança de vida média (anos)")
    ax.set(title="Esperança de vida média por continente e ano", xlabel="Ano")
    return _save(fig, "G3_heatmap_continent_year.png")


# ----------------------------------------------------------------------------
# Cap. 7 - Distribuições univariadas
# ----------------------------------------------------------------------------
def g4_hist_density(d, year=YEAR):
    """G4: histograma + curva de densidade (KDE), esperança de vida mundial.

    O histograma depende do nº de classes; a KDE dá a forma suave. Mostram-se
    juntos com o histograma em densidade para a escala ser comparável.
    """
    x = d[d.year == year].lifeExp.values
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(x, bins=15, density=True, color="#BBBBBB", edgecolor="white")
    g = np.linspace(x.min() - 3, x.max() + 3, 300)
    ax.plot(g, gaussian_kde(x)(g), color=NEUTRAL, lw=2)
    ax.axvline(np.median(x), color=NEUTRAL, ls="--", lw=1)
    ax.text(np.median(x), ax.get_ylim()[1] * 0.97, f" mediana = {np.median(x):.1f}", fontsize=9, va="top")
    ax.set(xlabel="Esperança de vida (anos)", ylabel="Densidade",
           title=f"Distribuição da esperança de vida, {year} (n = {len(x)} países)")
    return _save(fig, _name("G4_hist_density", year))


def g5_density_by_continent(d, year=YEAR):
    """G5: densidades sobrepostas por continente.

    Só continentes com n >= 5 (a KDE com 2 pontos, a Oceânia, não é fiável).
    Áreas semitransparentes lidam com a sobreposição.
    """
    s = d[d.year == year]
    g = np.linspace(s.lifeExp.min() - 3, s.lifeExp.max() + 3, 300)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in CONT_ORDER:
        x = s[s.continent == c].lifeExp.values
        if len(x) < 5:
            continue
        y = gaussian_kde(x)(g)
        ax.fill_between(g, y, color=QUALITATIVE[c], alpha=0.35)
        ax.plot(g, y, color=QUALITATIVE[c], lw=2, label=f"{c} (n={len(x)})")
    ax.legend(title="Continente", frameon=False)
    ax.set(xlabel="Esperança de vida (anos)", ylabel="Densidade",
           title=f"Esperança de vida por continente, {year}")
    ax.text(0.01, 0.97, "Oceânia omitida: n = 2", transform=ax.transAxes, fontsize=8, color="gray", va="top")
    return _save(fig, _name("G5_density_by_continent", year))


# ----------------------------------------------------------------------------
# Cap. 9 - Distribuições multivariadas
# ----------------------------------------------------------------------------
def g6_box_jitter(d, year=YEAR):
    """G6: boxplot + pontos individuais por continente.

    O boxplot resume (mediana, quartis, outliers); os pontos mostram todos os
    países e o n real (a Oceânia tem só 2, o que o boxplot sozinho esconderia).
    """
    s = d[d.year == year]
    order = s.groupby("continent").lifeExp.median().sort_values().index
    rng = np.random.default_rng(0)  # jitter reprodutível
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, c in enumerate(order):
        x = s[s.continent == c].lifeExp.values
        ax.boxplot(x, positions=[i], widths=0.5, orientation="horizontal", showfliers=False,
                   medianprops=dict(color="black", lw=2), boxprops=dict(color=NEUTRAL),
                   whiskerprops=dict(color=NEUTRAL), capprops=dict(color=NEUTRAL))
        ax.scatter(x, i + rng.uniform(-0.18, 0.18, len(x)), s=14, color=QUALITATIVE[c],
                   alpha=0.8, zorder=3)
    ax.set_yticks(range(len(order)), [f"{c} (n={(s.continent == c).sum()})" for c in order])
    ax.set(xlabel="Esperança de vida (anos)", title=f"Esperança de vida por continente, {year}")
    return _save(fig, _name("G6_box_jitter", year))


def g7_ridgeline(d, year=None):
    """G7: ridgeline da esperança de vida mundial ao longo dos anos.

    12 distribuições (uma por ano) cabem sem sobreposição ilegível, ao contrário
    de 12 curvas de densidade sobrepostas. Ano é ordenado -> cor SEQUENCIAL.
    Mostra a deslocação para a direita e o fim da bimodalidade.
    """
    years = sorted(d.year.unique())
    g = np.linspace(d.lifeExp.min() - 4, d.lifeExp.max() + 10, 300)  # margem: a KDE chega a ~0
    cmap = plt.get_cmap(SEQUENTIAL)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    scale = 1.8 / max(gaussian_kde(d[d.year == y].lifeExp)(g).max() for y in years)
    for i, y in enumerate(years):
        dens = gaussian_kde(d[d.year == y].lifeExp)(g) * scale
        base = i * 0.6
        ax.fill_between(g, base, base + dens, color=cmap(i / (len(years) - 1)), alpha=0.9,
                        edgecolor="white", lw=1, zorder=len(years) - i)
        ax.text(g[0], base + 0.05, f"{y} ", ha="right", va="bottom", fontsize=9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set(xlabel="Esperança de vida (anos)", title="Distribuição da esperança de vida mundial, 1952–2007")
    return _save(fig, "G7_ridgeline_years.png")


# ----------------------------------------------------------------------------
# Cap. 11 - Proporções aninhadas
# ----------------------------------------------------------------------------
def _place(row, x, y, w, h, out):
    s = sum(a for _, a in row)
    if w >= h:                      # coluna à esquerda
        cw = s / h
        yy = y
        for k, a in row:
            out[k] = (x, yy, cw, a / cw)
            yy += a / cw
        return x + cw, y, w - cw, h
    rh = s / w                      # linha em cima
    xx = x
    for k, a in row:
        out[k] = (xx, y, a / rh, rh)
        xx += a / rh
    return x, y + rh, w, h - rh


def _worst(row, side):
    areas = [a for _, a in row]
    s = sum(areas)
    return max(max(side ** 2 * a / s ** 2, s ** 2 / (side ** 2 * a)) for a in areas)


def treemap_layout(sizes, x, y, w, h) -> dict:
    """Treemap 'squarified' (Bruls et al.): retângulos o mais quadrados possível.

    sizes : dict ou pandas.Series {chave: valor > 0}.
    Devolve {chave: (x, y, largura, altura)} dentro do retângulo (x, y, w, h); a área de cada
    retângulo é proporcional ao valor. Não confundir com a biblioteca `squarify` (outra API).

    Exemplo (2 níveis):
        top = treemap_layout(df.groupby("continent")["pop"].sum(), 0, 0, 100, 100)
        cx, cy, cw, ch = top["Asia"]
        inner = treemap_layout(dict_de_paises_da_asia, cx, cy, cw, ch)   # {pais: (x, y, w, h)}
    """
    sizes = dict(sizes.items())
    total = sum(sizes.values())
    items = sorted(((k, v * w * h / total) for k, v in sizes.items()), key=lambda t: -t[1])
    out, row, i = {}, [], 0
    while i < len(items):
        side = min(w, h)
        if not row or _worst(row + [items[i]], side) <= _worst(row, side):
            row.append(items[i])
            i += 1
        else:
            x, y, w, h = _place(row, x, y, w, h, out)
            row = []
    if row:
        _place(row, x, y, w, h, out)
    return out


squarify = treemap_layout  # nome antigo (compatibilidade)


def label_if_fits(ax, text, x, y, w, h, fontsize=7, color="black", margin=0.92, **kw) -> bool:
    """Escreve `text` centrado no retângulo (x, y, w, h), em coordenadas de dados, SÓ se couber.

    Mede o texto realmente renderizado (largura e altura em píxeis) e compara-o com o retângulo; se não
    couber, não escreve nada. Resolve a sobreposição de rótulos em treemaps/mosaics.
    Chamar DEPOIS de fixar ax.set_xlim/ax.set_ylim (e o tamanho da figura). Devolve True se escreveu.
    """
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=color, **kw)
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    (x0, y0), (x1, y1) = ax.transData.transform([(x, y), (x + w, y + h)])
    if bb.width <= abs(x1 - x0) * margin and bb.height <= abs(y1 - y0) * margin:
        return True
    t.remove()
    return False


def g8_treemap(d, year=YEAR):
    """G8: treemap continente -> país, área = população.

    Proporções aninhadas (parte-de-todo em dois níveis). A área codifica a
    população; a cor, o continente (qualitativa); só se rotulam os países grandes.
    """
    s = d[d.year == year]
    W, H = 100, 62
    cont = treemap_layout(s.groupby("continent")["pop"].sum().to_dict(), 0, 0, W, H)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, W)
    ax.set_ylim(H + 4, 0)
    ax.axis("off")  # limites fixados ANTES de rotular: label_if_fits mede o texto contra o retângulo real
    for c, (cx, cy, cw, ch) in cont.items():
        sub = s[s.continent == c].set_index("country")["pop"].to_dict()
        for ctry, (x, y, w, h) in treemap_layout(sub, cx, cy, cw, ch).items():
            ax.add_patch(Rectangle((x, y), w, h, facecolor=QUALITATIVE[c], edgecolor="white", lw=0.6))
            label_if_fits(ax, f"{ctry}\n{_fmt_millions(sub[ctry])} M", x, y, w, h, fontsize=7,
                          color=_text_color(QUALITATIVE[c]))
        ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, edgecolor="white", lw=3))
        if cw > 15 and ch > 8:
            ax.text(cx + 0.8, cy + 0.8, c.upper(), fontsize=10, fontweight="bold", va="top",
                    color=_text_color(QUALITATIVE[c]))
        else:  # continente pequeno: rótulo fora do retângulo, por baixo
            ax.text(cx + cw, cy + ch + 0.8, f"{c.upper()}: {_fmt_millions(s[s.continent == c]['pop'].sum())} M",
                    fontsize=9, fontweight="bold", ha="right", va="top", color=QUALITATIVE[c])
    ax.set_title(f"População mundial por continente e país, {year} (área ∝ população)")
    return _save(fig, _name("G8_treemap_population", year))


INCOME_BINS = [0, 2500, 10000, 25000, np.inf]
INCOME_LABELS = ["< 2 500", "2 500 – 10 000", "10 000 – 25 000", "> 25 000"]


def g9_mosaic(d, year=YEAR):
    """G9: mosaic plot continente x grupo de rendimento (nº de países).

    Largura da coluna = nº de países do continente; altura do bloco = proporção
    de cada grupo de rendimento. Rendimento é ORDENADO -> paleta sequencial.
    """
    s = d[d.year == year].copy()
    s["income"] = pd.cut(s.gdpPercap, INCOME_BINS, labels=INCOME_LABELS)
    ct = pd.crosstab(s.continent, s.income)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    cmap = plt.get_cmap(SEQUENTIAL)
    colors = [cmap(0.1 + 0.8 * i / (len(INCOME_LABELS) - 1)) for i in range(len(INCOME_LABELS))]
    gap = 0.008
    fig, ax = plt.subplots(figsize=(9, 5.5))
    tot = ct.values.sum()
    x = 0
    for c, row in ct.iterrows():
        w = row.sum() / tot
        y = 0
        for lab, col in zip(INCOME_LABELS, colors):
            n = row[lab]
            if n:
                h = n / row.sum()
                ax.add_patch(Rectangle((x + gap / 2, y + gap / 2), w - gap, h - gap, facecolor=col))
                if w > 0.07 and h > 0.07:
                    ax.text(x + w / 2, y + h / 2, str(n), ha="center", va="center", fontsize=9,
                            color=_text_color(col))
                y += h
        ax.text(x + w / 2, 1.02, f"{c}\n(n={row.sum()})", ha="center", va="bottom", fontsize=9)
        x += w
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=c) for c in colors[::-1]], labels=INCOME_LABELS[::-1],
              title="PIB per capita (USD)", frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title(f"Países por continente e nível de rendimento, {year}", pad=34)
    return _save(fig, _name("G9_mosaic_continent_income", year))


def main(year=YEAR):
    """Gera as 15 figuras (F1-F6 e G1-G9) a partir do CSV limpo."""
    d = _data()
    if year not in set(d.year):
        raise SystemExit(f"Ano inválido: {year}. Disponíveis: {[int(y) for y in sorted(d.year.unique())]}")
    for f in (f1_position_hue_size, f2_linear_vs_log, f3_shape_redundant, f4_sequential, f5_diverging,
              f6_qualitative_palette, g1_bar, g2_dotplot, g3_heatmap, g4_hist_density, g5_density_by_continent,
              g6_box_jitter, g7_ridgeline, g8_treemap, g9_mosaic):
        print(f.__name__, "->", f(d, year).name)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Figuras de referência da Parte I")
    ap.add_argument("--year", type=int, default=YEAR, help=f"ano a representar (default {YEAR})")
    main(ap.parse_args().year)
