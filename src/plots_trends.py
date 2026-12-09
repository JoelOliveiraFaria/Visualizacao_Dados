"""Figuras de referência da Parte II, Fase 1 (escritas à mão, sem agentes): H1-H8.

Associações, séries temporais e tendências (Wilke, caps. 12-14). Servem de padrão de qualidade para o
pipeline agêntico. Os números que aparecem nos títulos vêm de src.agents.trends (nunca escritos à mão).

  H1  scatter + reta em log com banda de confiança    (12: associações; 3: escala log)
  H2  matriz de scatter com correlações               (12: correlogramas)
  H3  slopegraph 1952 -> 2007                         (12: dados emparelhados)
  H4  linhas por continente, rótulos diretos          (13: séries temporais)
  H5  spaghetti: 142 países e as maiores quedas       (13: muitas séries)
  H6  reta vs média móvel vs LOESS                    (14: suavização)
  H7  crescimento em escala linear vs log             (14: escalas log em tendências)
  H8  remoção da tendência mundial                    (14: detrending)

Executar:  python -m src.plots_trends [--year 2007]   (H1 e H2 usam um ano; as restantes usam todos os anos)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from scipy import stats as st

from src.agents.trends import association_stats, smooth, trend_stats
from src.palettes import DIVERGING, QUALITATIVE, diverging_norm
from src.plots import (CONT_ORDER, NEUTRAL, YEAR, _continent_legend, _data, _money_log, _name, _save,
                       contrast_color)

GREY = "#BDBDBD"      # contexto: séries que não são o foco
ACCENT = "#0072B2"    # uma só cor quando a cor não codifica uma variável (Okabe-Ito azul)


# ----------------------------------------------------------------------------
# Auxiliares
# ----------------------------------------------------------------------------
def _n(v, nd=1, sign=False):
    """Número com vírgula decimal (português) e sinal menos tipográfico."""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def spread_labels(ys, gap, floor=None):
    """Afasta valores para que rótulos consecutivos não se sobreponham (distância mínima `gap`).
    Pública: o código gerado pelo pipeline importa-a (`from src.plots_trends import spread_labels`).

    `floor`: valor mínimo permitido para o rótulo mais baixo (evita rótulos em cima do eixo).
    """
    ys = np.asarray(ys, float)
    order = np.argsort(ys)
    pos = ys[order].copy()
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < gap:
            pos[i] = pos[i - 1] + gap
    pos += ys[order].mean() - pos.mean()  # recentra: o deslocamento é partilhado
    if floor is not None and pos.min() < floor:
        pos += floor - pos.min()
    out = np.empty_like(pos)
    out[order] = pos
    return out


_spread = spread_labels  # nome antigo (usado neste módulo e nos testes)


def _end_labels(ax, x, ys, names, colors, gap, dx, log=False, fontsize=9, floor=None):
    """Rótulos diretos no fim das linhas (em vez de legenda), sem sobreposição."""
    pos = _spread(np.log10(ys) if log else ys, gap, floor)
    pos = 10 ** pos if log else pos
    for p, n, c in zip(pos, names, colors):
        ax.text(x + dx, p, n, color=c, va="center", ha="left", fontweight="bold", fontsize=fontsize)


def _plain(v, _=None):
    return f"{v:,.0f}".replace(",", " ")


def _medians(d, value="lifeExp"):
    """Mediana anual por continente: tabela ano x continente."""
    return d.groupby(["year", "continent"], observed=True)[value].median().unstack()[CONT_ORDER]


# ----------------------------------------------------------------------------
# Cap. 12 - Associações
# ----------------------------------------------------------------------------
def h1_scatter_fit(d, year=YEAR):
    """H1: relação PIB x esperança de vida, com reta ajustada em log e banda de confiança a 95 %.

    A reta é ajustada sobre log10(PIB): em log a relação é aproximadamente linear (ver F2).
    Mostra Pearson (em log) e Spearman, e o efeito por duplicação do PIB. É uma associação, não causalidade.
    """
    d = d[d.year == year]
    a = association_stats(d, "gdpPercap", "lifeExp")
    x, y = np.log10(d.gdpPercap.to_numpy()), d.lifeExp.to_numpy()
    lr = st.linregress(x, y)
    n = len(x)
    xs = np.linspace(x.min(), x.max(), 100)
    s = np.sqrt(np.sum((y - (lr.intercept + lr.slope * x)) ** 2) / (n - 2))
    se = s * np.sqrt(1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    fit, half = lr.intercept + lr.slope * xs, st.t.ppf(0.975, n - 2) * se
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(d.gdpPercap, d.lifeExp, s=32, c=d.continent.map(QUALITATIVE), alpha=0.8, edgecolor="white",
               linewidth=0.5, zorder=2)
    ax.fill_between(10 ** xs, fit - half, fit + half, color=NEUTRAL, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(10 ** xs, fit, color=NEUTRAL, lw=1.8, zorder=3)
    _money_log(ax)
    ax.set(xlabel="PIB per capita (USD, escala log)", ylabel="Esperança de vida (anos)")
    ax.set_title(f"Cada duplicação do PIB per capita associa-se a {_n(a['per_doubling'], 1, True)} anos de "
                 f"esperança de vida ({year})", loc="left", fontsize=11)
    ax.text(0, -0.2, f"r (log) = {_n(a['pearson_log_x'], 2)}  ·  ρ de Spearman = {_n(a['spearman'], 2)}  ·  n = {a['n']}\n"
            "Reta OLS em log10(PIB) com IC 95 %. Associação, não causalidade.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#444444")
    _continent_legend(ax)
    ax.legend_.set_loc("upper left")
    return _save(fig, _name("H1_scatter_fit", year))


def h2_scatter_matrix(d, year=YEAR):
    """H2: matriz de scatter das três variáveis quantitativas (correlograma).

    Abaixo da diagonal: pontos. Diagonal: histograma. Acima: coeficientes (Pearson e Spearman) calculados
    na escala desenhada (PIB e população em log, porque são assimétricos à direita). Cor neutra: a cor não
    codifica nenhuma variável.
    """
    d = d[d.year == year].assign(pop_m=lambda t: t["pop"] / 1e6)
    spec = [("lifeExp", "Esperança de vida (anos)", False), ("gdpPercap", "PIB per capita (USD, log)", True),
            ("pop_m", "População (milhões, log)", True)]
    val = {c: (np.log10(d[c]) if lg else d[c]) for c, _, lg in spec}
    lims = {}
    for c, _, lg in spec:
        lo, hi = d[c].min(), d[c].max()
        lims[c] = (lo * 0.8, hi * 1.25) if lg else (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    fig, axes = plt.subplots(3, 3, figsize=(8.6, 8.2))
    for i, (ci, li, lgi) in enumerate(spec):
        for j, (cj, lj, lgj) in enumerate(spec):
            ax = axes[i, j]
            if j > i:  # coeficientes
                r, rho = st.pearsonr(val[cj], val[ci])[0], st.spearmanr(d[cj], d[ci])[0]
                ax.axis("off")
                ax.text(0.5, 0.5, f"r = {_n(r, 2)}\nρ = {_n(rho, 2)}", ha="center", va="center",
                        fontsize=15 if abs(r) > 0.3 else 11, color=NEUTRAL, fontweight="bold" if abs(r) > 0.3 else "normal")
                continue
            if i == j:  # histograma
                bins = np.logspace(np.log10(d[ci].min()), np.log10(d[ci].max()), 16) if lgi else 15
                ax.hist(d[ci], bins=bins, color=ACCENT, alpha=0.7, edgecolor="white")
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.set_title(li, fontsize=9)
            else:
                ax.scatter(d[cj], d[ci], s=14, color=NEUTRAL, alpha=0.55, edgecolor="none")
                ax.set_ylim(lims[ci])
            ax.set_xlim(lims[cj])
            if lgj:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(mt.FuncFormatter(_plain))
                ax.xaxis.set_minor_formatter(mt.NullFormatter())
            if i != j and lgi:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(mt.FuncFormatter(_plain))
                ax.yaxis.set_minor_formatter(mt.NullFormatter())
            if i < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(lj, fontsize=9)
            if j > 0 or i == j:
                ax.tick_params(labelleft=False)
            elif i > 0:
                ax.set_ylabel(li, fontsize=9)
    fig.suptitle(f"Matriz de associações entre esperança de vida, PIB e população ({year})", x=0.01, ha="left",
                 fontsize=11, y=0.995)
    fig.text(0.01, 0.955, "r: Pearson na escala desenhada (log em PIB e população) · ρ: Spearman", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, _name("H2_scatter_matrix", year))


def h3_slopegraph(d, year=None):
    """H3: slopegraph 1952 -> 2007 (dados emparelhados: o mesmo continente medido duas vezes).

    Cada linha liga as duas medições; a inclinação é a variação. Rótulos diretos com o valor.
    """
    m = _medians(d)
    y0, y1 = int(d.year.min()), int(d.year.max())
    v0, v1 = m.loc[y0], m.loc[y1]
    gain = v1 - v0
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c in CONT_ORDER:
        ax.plot([0, 1], [v0[c], v1[c]], color=QUALITATIVE[c], lw=2.2, marker="o", markersize=6)
    for xpos, vals, ha, dx in ((0, v0, "right", -0.04), (1, v1, "left", 0.04)):
        pos = _spread(vals.to_numpy(), 2.4)
        for p, c in zip(pos, CONT_ORDER):
            ax.text(xpos + dx, p, f"{c}  {_n(vals[c])}", ha=ha, va="center",
                    color=QUALITATIVE[c], fontweight="bold", fontsize=10)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1], [str(y0), str(y1)], fontsize=11)
    ax.yaxis.set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"Esperança de vida mediana, {y0} → {y1}: variação de {_n(gain.min(), 1, True)} a "
                 f"{_n(gain.max(), 1, True)} anos por continente", loc="left", fontsize=11)
    ax.text(0.5, -0.1, "Anos de vida à nascença (mediana dos países de cada continente)", transform=ax.transAxes,
            fontsize=8, color="#444444", ha="center")
    return _save(fig, "H3_slopegraph.png")


# ----------------------------------------------------------------------------
# Cap. 13 - Séries temporais
# ----------------------------------------------------------------------------
def h4_lines(d, year=None):
    """H4: evolução da esperança de vida mediana por continente, com rótulos diretos (sem legenda).

    O tempo é um eixo numérico (anos de 5 em 5), não categorias; as linhas ligam observações consecutivas.
    """
    m = _medians(d)
    gap = (m.iloc[0].max() - m.iloc[0].min()) - (m.iloc[-1].max() - m.iloc[-1].min())
    gap0, gap1 = m.iloc[0].max() - m.iloc[0].min(), m.iloc[-1].max() - m.iloc[-1].min()
    word = "encolheu" if gap > 0 else "aumentou"
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for c in CONT_ORDER:
        ax.plot(m.index, m[c], color=QUALITATIVE[c], lw=2.2, marker="o", markersize=3.5)
    last = m.index[-1]
    _end_labels(ax, last, m.iloc[-1].to_numpy(), CONT_ORDER, [QUALITATIVE[c] for c in CONT_ORDER], gap=2.2, dx=1)
    ax.set_xlim(m.index[0] - 1, last + 14)
    ax.set_xticks(list(m.index[::3]) + [last])
    ax.set(xlabel="Ano", ylabel="Esperança de vida mediana (anos)")
    ax.set_title(f"A distância entre o continente com maior e menor esperança de vida {word}: "
                 f"{_n(gap0)} → {_n(gap1)} anos", loc="left", fontsize=11)
    return _save(fig, "H4_lines_continent.png")


def h5_spaghetti(d, year=None):
    """H5: as 142 séries (contexto a cinzento) com as maiores quedas realçadas e rotuladas.

    Com muitas séries, uma legenda é inútil: realça-se só o que interessa e o resto fica como contexto.
    """
    piv = d.pivot(index="year", columns="country", values="lifeExp")
    diffs = piv.diff().iloc[1:]
    worst = diffs.min().sort_values().head(4)  # 4 maiores quedas entre observações consecutivas
    n_drop = int((diffs.min() < 0).sum())
    cont = d.drop_duplicates("country").set_index("country")["continent"]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ax.plot(piv.index, piv.to_numpy(), color=GREY, lw=0.7, alpha=0.8, zorder=1)
    last = piv.index[-1]
    for c, drop in worst.items():
        col = QUALITATIVE[str(cont[c])]
        ax.plot(piv.index, piv[c], color=col, lw=2.2, zorder=3)
        to_year = diffs[c].idxmin()
        ax.scatter([to_year], [piv.loc[to_year, c]], color=col, s=28, zorder=4, edgecolor="white")  # onde ocorreu a queda
    # Rótulos numa coluna à direita, ordenados pelo valor final e afastados (dois países podem acabar muito juntos).
    names = list(worst.index)
    ends = piv.loc[last, names].to_numpy()
    pos = _spread(ends, 2.6)
    for c, p in zip(names, pos):
        to_year = diffs[c].idxmin()
        ax.text(last + 1.5, p, f"{c}  ({_n(worst[c], 1)} anos, {to_year - 5}→{to_year})",
                color=QUALITATIVE[str(cont[c])], fontweight="bold", fontsize=9, va="center")
    ax.set_xlim(piv.index[0] - 1, last + 1)
    ax.set(xlabel="Ano", ylabel="Esperança de vida (anos)")
    ax.set_title(f"Em {n_drop} dos {piv.shape[1]} países a esperança de vida desceu entre observações; "
                 f"as {len(worst)} maiores quedas estão realçadas", loc="left", fontsize=11)
    ax.text(0.01, 0.02, "Cada linha cinzenta é um país; cor = continente. O ponto marca o fim da maior queda.",
            transform=ax.transAxes, fontsize=8, color="#444444")
    return _save(fig, "H5_spaghetti_drops.png")


# ----------------------------------------------------------------------------
# Cap. 14 - Tendências e suavização
# ----------------------------------------------------------------------------
def h6_smoothers(d, year=None):
    """H6: a mesma nuvem de pontos com três suavizações (reta OLS, média móvel e LOESS).

    Três painéis com os mesmos eixos. O RMSE mede o ajuste aos dados; um valor menor não prova uma
    suavização "melhor" (uma curva muito flexível ajusta o ruído), serve para descrever o compromisso.
    """
    x = np.log10(d.gdpPercap.to_numpy())
    y = d.lifeExp.to_numpy()
    order = np.argsort(x, kind="stable")
    ys = y[order]
    fits = {"Reta (OLS)": smooth(x, y, "linear"),
            "Média móvel (101 pontos)": smooth(x, y, "moving_average", window=101),
            "LOESS (30 % dos pontos)": smooth(x, y, "loess", frac=0.3)}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True, sharex=True)
    for ax, (name, (fx, fy)) in zip(axes, fits.items()):
        rmse = float(np.sqrt(np.mean((ys - fy) ** 2)))
        ax.scatter(10 ** x, y, s=7, color=GREY, alpha=0.5, edgecolor="none")
        ax.plot(10 ** fx, fy, color=ACCENT, lw=2.4)
        _money_log(ax, ticks=(500, 2000, 10000, 40000))
        ax.set_title(f"{name}\nRMSE = {_n(rmse, 2)} anos", fontsize=10, loc="left")
        ax.set_xlabel("PIB per capita (USD, escala log)")
    axes[0].set_ylabel("Esperança de vida (anos)")
    rm = [float(np.sqrt(np.mean((ys - fy) ** 2))) for _, fy in fits.values()]
    fig.suptitle(f"Três suavizações da mesma nuvem ({len(d)} observações): o erro quase não muda "
                 f"(RMSE {_n(min(rm), 1)}–{_n(max(rm), 1)} anos), mas a curva mostra a forma que a reta esconde",
                 x=0.01, ha="left", fontsize=11, y=1.03)
    return _save(fig, "H6_smoothers.png")


def h7_linear_vs_log_growth(d, year=None):
    """H7: crescimento da população por continente em escala linear vs logarítmica.

    Em escala linear só se vê o gigante (Ásia) e os outros ficam colados ao fundo. Em log, a inclinação
    de cada linha é a taxa de crescimento e continentes de tamanhos muito diferentes ficam comparáveis.
    """
    tot = d.groupby(["year", "continent"], observed=True)["pop"].sum().unstack()[CONT_ORDER] / 1e6
    ts = trend_stats(d, "pop", "continent", agg="sum")["series"]
    cagr = {c: ts[c]["cagr_pct"] for c in CONT_ORDER}
    last = tot.index[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax, scale in zip(axes, ("linear", "log")):
        for c in CONT_ORDER:
            ax.plot(tot.index, tot[c], color=QUALITATIVE[c], lw=2.2)
        ends = tot.iloc[-1].to_numpy()
        if scale == "log":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(mt.FuncFormatter(_plain))
            ax.yaxis.set_minor_formatter(mt.NullFormatter())
            _end_labels(ax, last, ends, CONT_ORDER, [QUALITATIVE[c] for c in CONT_ORDER], gap=0.13, dx=1, log=True)
        else:
            ax.set_ylim(0, None)  # linear: a escala começa em 0
            ax.yaxis.set_major_formatter(mt.FuncFormatter(_plain))
            _end_labels(ax, last, ends, CONT_ORDER, [QUALITATIVE[c] for c in CONT_ORDER], gap=170, dx=1, floor=80)
        ax.set_xlim(tot.index[0] - 1, last + 17)
        ax.set_xticks([1952, 1972, 1992, last])
        ax.set(xlabel="Ano", ylabel="População (milhões)" if scale == "linear" else "")
        ax.set_title(f"Escala {scale}", loc="left")
    fig.suptitle(f"Em escala log a inclinação é a taxa de crescimento: de {_n(min(cagr.values()), 1)} % a "
                 f"{_n(max(cagr.values()), 1)} % ao ano (CAGR, {tot.index[0]}–{last})", x=0.01, ha="left",
                 fontsize=11, y=1.01)
    return _save(fig, "H7_linear_vs_log_growth.png")


def h8_detrended(d, year=None):
    """H8: remoção da tendência (detrending).

    Retira-se a tendência mundial (LOESS sobre a mediana mundial de cada ano) e mostra-se o desvio de cada
    continente. Os desvios têm centro com significado (0 = igual à tendência mundial): paleta divergente
    centrada em 0.
    """
    m = _medians(d)
    world = d.groupby("year")["lifeExp"].median()
    _, trend = smooth(world.index.to_numpy(), world.to_numpy(), "loess", frac=0.6)
    res = m.sub(trend, axis=0)
    res = res[res.mean().sort_values(ascending=False).index].T  # linhas = continentes, do mais acima ao mais abaixo
    lim = float(np.ceil(res.abs().to_numpy().max()))
    norm = diverging_norm(-lim, lim, 0.0)
    fig, ax = plt.subplots(figsize=(10, 3.9))
    im = ax.imshow(res.to_numpy(), cmap=DIVERGING, norm=norm, aspect="auto")
    cmap = plt.get_cmap(DIVERGING)
    for i in range(res.shape[0]):
        for j in range(res.shape[1]):
            v = res.iat[i, j]
            ax.text(j, i, _n(v, 1, True), ha="center", va="center", fontsize=8, color=contrast_color(cmap(norm(v))[:3]))
    ax.set_xticks(range(res.shape[1]), [str(y) for y in res.columns])
    ax.set_yticks(range(res.shape[0]), list(res.index))
    ax.set_xlabel("Ano")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Desvio face à tendência mundial (anos)")
    top, bot = res.mean(axis=1).idxmax(), res.mean(axis=1).idxmin()
    ax.set_title(f"Sem a tendência mundial: {top} fica em média {_n(res.loc[top].mean(), 1)} anos acima e {bot} "
                 f"{_n(abs(res.loc[bot].mean()), 1)} abaixo", loc="left", fontsize=11)
    return _save(fig, "H8_detrended.png")


def main(year=YEAR):
    """Gera as 8 figuras H1-H8 a partir do CSV limpo."""
    d = _data()
    if year not in set(d.year):
        raise SystemExit(f"Ano inválido: {year}. Disponíveis: {[int(y) for y in sorted(d.year.unique())]}")
    for f in (h1_scatter_fit, h2_scatter_matrix, h3_slopegraph, h4_lines, h5_spaghetti, h6_smoothers,
              h7_linear_vs_log_growth, h8_detrended):
        print(f.__name__, "->", f(d, year).name)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Figuras de referência da Parte II, Fase 1")
    ap.add_argument("--year", type=int, default=YEAR, help=f"ano de H1 e H2 (default {YEAR})")
    main(ap.parse_args().year)
